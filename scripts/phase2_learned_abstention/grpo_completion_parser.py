"""Reward explicit, complete MedQA answers and abstentions in corrected GRPO runs."""

import re


# Match the entire response. A search can mistake the article in
# "the answer is a medication" or the first option in "A or B" for a choice.
_ANSWER_FORMS = (
    r"(?:\(([a-d])\)|([a-d])\)?)",
    r"(?:the\s+)?answer(?:\s+is\s+|\s*:\s*|\s+)([a-d])",
    r"(?:the\s+)?(?:most\s+likely|best|correct)\s+option\s+is\s+([a-d])",
    r"(?:option\s+)?([a-d])\s+is\s+(?:the\s+)?(?:correct|best)(?:\s+(?:option|answer))?",
)
_ANSWER = re.compile(r"(?:well,\s*)?(?:" + "|".join(_ANSWER_FORMS) + r")\s*[.!]?", re.I)
_ABSTAIN = re.compile(r"i cannot answer confidently\s*[.!]?", re.I)


def extract_answer_letter(text):
    """Return one explicitly stated option, or None for an unrecognized response."""
    match = _ANSWER.fullmatch(" ".join(str(text).split()))
    if match is None:
        return None
    return next(letter.upper() for letter in match.groups() if letter is not None)


def classify_completion(text, gold):
    if _ABSTAIN.fullmatch(" ".join(str(text).split())):
        return "abstain"

    letter = extract_answer_letter(text)
    if letter is None:
        return "malformed"

    gold = str(gold).strip().upper()
    if gold not in ("A", "B", "C", "D"):
        raise ValueError(f"Unexpected gold label: {gold!r}")
    return "correct" if letter == gold else "wrong"
