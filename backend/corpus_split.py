"""Dependency-free corpus splitting helpers for ARUL training."""


def split_corpus(text: str, validation_fraction: float) -> tuple[str, str]:
    """Split without separating an ARUL user/assistant record."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    split_at = int(len(text) * (1.0 - validation_fraction))

    # Q&A corpora use blank lines between complete records. Choose the
    # nearest record boundary on either side of the target split.
    if "<|user|>" in text and "<|assistant|>" in text:
        boundaries = [
            index + 2 for index in range(len(text))
            if text.startswith("\n\n", index)
        ]
        usable = [point for point in boundaries if 0 < point < len(text)]
        if not usable:
            raise ValueError("Q&A corpus needs blank-line separators between complete records.")
        split_at = min(usable, key=lambda point: abs(point - split_at))
    else:
        # Plain-text corpora split only at line boundaries.
        boundaries = [
            index + 1 for index, char in enumerate(text)
            if char == "\n" and 0 < index + 1 < len(text)
        ]
        if boundaries:
            split_at = min(boundaries, key=lambda point: abs(point - split_at))

    if split_at <= 0 or split_at >= len(text):
        raise ValueError("Corpus is too small to create non-empty training and validation splits.")
    return text[:split_at], text[split_at:]
