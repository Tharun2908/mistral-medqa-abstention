"""Offline regression tests for the actual MedQA reward and TRL loss paths."""

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast
from trl import GRPOConfig, GRPOTrainer

from scripts.phase2_learned_abstention.train_clean_grpo import (
    RewardDiagnostics,
    check_trainer_revision,
    classify_completion,
)


@pytest.mark.parametrize(
    "completion, gold, expected",
    [
        (" The answer is A. ", "A", "correct"),
        ("B.", "A", "wrong"),
        ("Answer: d", "D", "correct"),
        ("B is correct.", "B", "correct"),
        ("Option C is the best answer.", "C", "correct"),
        ("Most likely option is C.", "A", "wrong"),
        ("Well, the answer is A.", "A", "correct"),
        (" I cannot   answer confidently. ", "A", "abstain"),
        ("The answer is A or B.", "A", "malformed"),
        ("The answer is a medication.", "A", "malformed"),
        ("I cannot answer confidently. The answer is B.", "B", "malformed"),
        ("The answer is B. I cannot answer confidently.", "B", "malformed"),
        ("The answer is B. The answer is C.", "B", "malformed"),
        ("B is not correct.", "B", "malformed"),
        ("E", "A", "malformed"),
        ("", "A", "malformed"),
    ],
)
def test_training_parser(completion, gold, expected):
    assert classify_completion(completion, gold) == expected


@pytest.mark.parametrize("arm", ["A", "B"])
def test_scored_tokens_match_unpadded_sequences(tmp_path, monkeypatch, arm):
    check_trainer_revision()
    torch.manual_seed(42)
    # EOS doubles as PAD in the actual experiment. The second prompt also
    # contains a genuine EOS inside the prompt, which must stay visible.
    vocab = {
        t: i
        for i, t in enumerate("<unk> <eos> A B I cannot answer confidently".split())
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<eos>",
        pad_token="<eos>",
        unk_token="<unk>",
        padding_side="left",
        model_input_names=["input_ids", "attention_mask"],
    )
    model = get_peft_model(
        MistralForCausalLM(
            MistralConfig(
                vocab_size=len(vocab),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=32,
                attention_dropout=0.0,
                eos_token_id=1,
                pad_token_id=1,
            )
        ),
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    examples = [
        {"prompt": "A", "ground_truth": "A"},
        {"prompt": "B <eos> B", "ground_truth": "B"},
    ]
    diagnostics = RewardDiagnostics(arm=arm, group_size=8)

    # Freeze samples to exercise early EOS, EOS at the limit, no EOS, different
    # rewards, and nonzero gradients in each group without sampling flakiness.
    completions = torch.tensor(
        [[2, 1, 1, 1, 1], [3, 1, 1, 1, 1], [4, 5, 6, 7, 1], [2, 3, 2, 3, 2]] * 4
    )
    completion_mask = torch.tensor(
        [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]] * 4
    )
    masks = torch.tensor([[0, 0, 1], [1, 1, 1]])
    expected_mask = torch.cat(
        (masks.repeat_interleave(8, dim=0), completion_mask), dim=1
    )

    def sample(input_ids, attention_mask, generation_config, **kwargs):
        assert generation_config.num_return_sequences == 8
        torch.testing.assert_close(attention_mask, masks)
        return torch.cat((input_ids.repeat_interleave(8, dim=0), completions), dim=1)

    def reward(prompts, completions, ground_truth, **kwargs):
        assert ground_truth == ["A"] * 8 + ["B"] * 8
        rewards = diagnostics(prompts, completions, ground_truth, **kwargs)
        abstain_reward = -1.0 if arm == "A" else 0.0
        assert (
            rewards == [1, -1, abstain_reward, -1] * 2 + [-1, 1, abstain_reward, -1] * 2
        )
        return rewards

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward],
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(examples),
        args=GRPOConfig(
            output_dir=str(tmp_path),
            use_cpu=True,
            report_to="none",
            per_device_train_batch_size=2,
            num_generations=8,
            beta=0.0,
            max_prompt_length=3,
            max_completion_length=5,
            gradient_checkpointing=False,
        ),
    )
    monkeypatch.setattr(model, "generate", sample)
    calls = []

    def capture(module, args, kwargs, output):
        assert kwargs.get("attention_mask") is not None, (
            "GRPO loss dropped the attention mask"
        )
        torch.testing.assert_close(kwargs["attention_mask"], expected_mask)
        calls.append(
            (module, kwargs["input_ids"].clone(), output.logits.detach().clone())
        )

    policy_hook = model.register_forward_hook(capture, with_kwargs=True)
    reference_hook = trainer.ref_model.register_forward_hook(capture, with_kwargs=True)
    try:
        loss = trainer.compute_loss(model, examples)
    finally:
        policy_hook.remove()
        reference_hook.remove()

    assert [call[0] for call in calls] == [model, trainer.ref_model]
    assert diagnostics.groups == 2
    assert diagnostics.zero_variance_groups == 0
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().max().item() > 0 for g in grads)

    # Independently score the same completion tokens one sequence at a time.
    for scored_model, ids, batched_logits in calls:
        for i in range(len(ids)):
            tokens = ids[i, expected_mask[i].bool()]
            length = int(completion_mask[i].sum())
            with torch.no_grad():
                logits = scored_model(input_ids=tokens[None]).logits[
                    0, -length - 1 : -1
                ]
            targets = tokens[-length:, None]
            single = logits.log_softmax(-1).gather(-1, targets)
            batched = batched_logits[i, :length].log_softmax(-1).gather(-1, targets)
            torch.testing.assert_close(batched, single, atol=1e-5, rtol=1e-5)
