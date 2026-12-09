"""Paired, question-level bootstrap of the frozen MedQA GRPO evaluation."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path("results/clean_protocol/locked_test/grpo/corrected_v2_seed42")
FILES = {"init": "grpo_common_init", "A": "grpo_arm_a_checkpoint_50",
         "B": "grpo_arm_b_checkpoint_50"}
TARGETS = ("0.3", "0.4", "0.5", "0.6")
N_BOOT = 10_000
SEED = 20260906


def load_inputs(root):
    models, policies = {}, {}
    summary = json.loads((root / "corrected_locked_test_summary.json").read_text())
    if summary["split"] != "test" or summary["run"] != "corrected_v2_seed42":
        raise ValueError("Expected the corrected seed-42 locked TEST summary")
    reference = None
    for model, filename in FILES.items():
        data = json.loads((root / f"{filename}.json").read_text())
        rows = data["rows"]
        keys = [(r["id"], r["gold"]) for r in rows]
        if data["split"] != "test" or len(rows) != 1273 or len({i for i, _ in keys}) != 1273:
            raise ValueError(f"{filename}: expected 1,273 unique TEST IDs")
        if reference is not None and keys != reference:
            raise ValueError(f"Question IDs or gold labels do not align in {filename}")
        reference = keys
        meta = data["results"]
        if meta != summary["models"][filename]:
            raise ValueError(f"{filename}: per-question file and run summary disagree")
        correct = np.array([r["wouldbe_correct"] for r in rows], dtype=int)
        if not np.array_equal(correct, [r["wouldbe_answer"] == r["gold"] for r in rows]):
            raise ValueError(f"{filename}: answer correctness disagrees with gold labels")
        conf = np.array([r["answer_confidence"] for r in rows])
        margin = np.array([r["abstention_margin"] for r in rows])
        models[model] = (correct, conf, margin)
        policy_points = {meta["score_type"]: meta["operating_points"]}
        if model == "init":
            policy_points["margin"] = summary["common_init_margin_operating_points"]
        for rule, points in policy_points.items():
            thresholds = np.array([points[t]["frozen_dev_threshold"] for t in TARGETS])
            masks = conf[:, None] >= thresholds if rule == "confidence" else margin[:, None] <= thresholds
            policies[f"{model}_{rule}"] = (correct, masks)
    return models, policies


def contrast_metrics(models, policies, indices):
    ranking = {}
    for name, (correct, conf, margin) in models.items():
        wrong = 1 - correct[indices]
        ranking[name] = {
            "accuracy": correct[indices].mean(),
            "confidence_auc": roc_auc_score(wrong, -conf[indices]),
            "margin_auc": roc_auc_score(wrong, margin[indices]),
        }
    result = {}
    for left, right in [("A", "init"), ("B", "init"), ("A", "B")]:
        for metric in ranking[left]:
            result[f"{left} - {right} | {metric}"] = ranking[left][metric] - ranking[right][metric]
    result["A confidence - B margin | deployment_auc"] = (
        ranking["A"]["confidence_auc"] - ranking["B"]["margin_auc"]
    )
    operating = {}
    for name, (correct, masks) in policies.items():
        answered = masks[indices]
        n_answered = answered.sum(axis=0)
        n_correct = (correct[indices, None] * answered).sum(axis=0)
        n_wrong = n_answered - n_correct
        n = len(indices)
        operating[name] = {
            "coverage": n_answered / n,
            "answered_accuracy": np.divide(n_correct, n_answered, out=np.full(4, np.nan),
                                          where=n_answered > 0),
            "dataset_wrong_rate": n_wrong / n,
            "utility": (n_correct + 0.3 * (n - n_answered) - 2 * n_wrong) / n,
        }
    for left, right in [("A_confidence", "init_confidence"), ("B_margin", "init_margin"),
                        ("A_confidence", "B_margin")]:
        for metric in operating[left]:
            diffs = operating[left][metric] - operating[right][metric]
            for target, diff in zip(TARGETS, diffs):
                result[f"{left} - {right} | DEV target {target} | {metric}"] = diff
    return result


def main():
    models, policies = load_inputs(ROOT)
    n = len(models["init"][0])
    point = contrast_metrics(models, policies, np.arange(n))
    samples = np.empty((N_BOOT, len(point)))
    rng = np.random.default_rng(SEED)
    for i in range(N_BOOT):
        indices = rng.integers(0, n, size=n)
        values = contrast_metrics(models, policies, indices)
        samples[i] = list(values.values())
        if (i + 1) % 1000 == 0:
            print(f"Completed {i + 1:,}/{N_BOOT:,}", flush=True)
    bounds = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    contrasts = {}
    for j, (name, value) in enumerate(point.items()):
        low, high = map(float, bounds[:, j])
        contrasts[name] = {"difference": float(value), "ci95": [low, high]}
        if "DEV target" not in name:
            print(f"{name:44s} {value:+.6f}  [{low:+.6f}, {high:+.6f}]")
    output = {"run": ROOT.name, "n_test": n, "training_seed": 42, "resampling_unit": "question",
              "resampling_seed": SEED, "replicates": N_BOOT, "interval": "nominal percentile 95%",
              "threshold_source": "frozen DEV", "contrasts": contrasts}
    out = ROOT / "corrected_paired_bootstrap.json"
    out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
