"""Pure-Python text metrics for ARUL's held-out Q&A evaluation."""
import re


def normalize(text: str) -> str:
    """Normalize whitespace and punctuation while preserving Tamil letters."""
    text = text.casefold().strip()
    text = re.sub(r"[^\w\u0B80-\u0BFF]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    """Whitespace-token overlap F1; a rough lexical metric, not semantic scoring."""
    pred = normalize(prediction).split()
    gold = normalize(reference).split()
    if not pred or not gold:
        return float(pred == gold)
    remaining = list(gold)
    overlap = 0
    for token in pred:
        if token in remaining:
            overlap += 1
            remaining.remove(token)
    if not overlap:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)
