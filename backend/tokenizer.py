"""ARUL's original byte-level BPE tokenizer (standard-library only).

This is a small research tokenizer, not a pretrained or production tokenizer.
It starts from all 256 byte values, learns merges from the supplied UTF-8 text,
and can losslessly encode UTF-8 text containing characters not seen in training.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

FORMAT_VERSION = 1
BASE_VOCAB_SIZE = 256


class ARULTokenizer:
    def __init__(self, tokens: list[bytes], merges: list[tuple[int, int, int]]):
        if len(tokens) < BASE_VOCAB_SIZE:
            raise ValueError("Tokenizer vocabulary must contain all 256 byte tokens.")
        if tokens[:BASE_VOCAB_SIZE] != [bytes([i]) for i in range(BASE_VOCAB_SIZE)]:
            raise ValueError("Invalid base byte vocabulary.")
        self.tokens = tokens
        self.merges = merges
        self._merge_ranks = {(left, right): (rank, new_id)
                             for rank, (left, right, new_id) in enumerate(merges)}

    @classmethod
    def train(cls, text: str, vocab_size: int = 512,
              min_frequency: int = 2) -> "ARULTokenizer":
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {BASE_VOCAB_SIZE}.")
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1.")
        sequences = [list(item.encode("utf-8")) for item in text.splitlines(keepends=True)]
        if not sequences and text:
            sequences = [list(text.encode("utf-8"))]
        tokens = [bytes([i]) for i in range(BASE_VOCAB_SIZE)]
        merges: list[tuple[int, int, int]] = []

        while len(tokens) < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for seq in sequences:
                counts.update(zip(seq, seq[1:]))
            if not counts:
                break
            best_pair, frequency = min(
                counts.items(), key=lambda item: (-item[1], item[0])
            )
            if frequency < min_frequency:
                break
            left, right = best_pair
            new_id = len(tokens)
            tokens.append(tokens[left] + tokens[right])
            merges.append((left, right, new_id))

            for index, seq in enumerate(sequences):
                merged: list[int] = []
                cursor = 0
                while cursor < len(seq):
                    if (cursor + 1 < len(seq)
                            and seq[cursor] == left and seq[cursor + 1] == right):
                        merged.append(new_id)
                        cursor += 2
                    else:
                        merged.append(seq[cursor])
                        cursor += 1
                sequences[index] = merged
        return cls(tokens, merges)

    def encode(self, text: str) -> list[int]:
        sequence = list(text.encode("utf-8"))
        for left, right, new_id in self.merges:
            merged: list[int] = []
            cursor = 0
            while cursor < len(sequence):
                if (cursor + 1 < len(sequence)
                        and sequence[cursor] == left
                        and sequence[cursor + 1] == right):
                    merged.append(new_id)
                    cursor += 2
                else:
                    merged.append(sequence[cursor])
                    cursor += 1
            sequence = merged
        return sequence

    def decode(self, ids: Iterable[int]) -> str:
        try:
            raw = b"".join(self.tokens[token_id] for token_id in ids)
        except (IndexError, TypeError) as exc:
            raise ValueError("Token ID is outside this tokenizer vocabulary.") from exc
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Token IDs do not form valid UTF-8 text.") from exc

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "arul-byte-bpe",
            "format_version": FORMAT_VERSION,
            "tokens_hex": [token.hex() for token in self.tokens],
            "merges": [list(merge) for merge in self.merges],
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ARULTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "arul-byte-bpe":
            raise ValueError("Not an ARUL byte-BPE tokenizer file.")
        if payload.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported tokenizer format version.")
        tokens = [bytes.fromhex(item) for item in payload["tokens_hex"]]
        merges = [tuple(int(value) for value in item) for item in payload["merges"]]
        return cls(tokens, merges)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and use ARUL byte-level BPE.")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Learn merges from UTF-8 text.")
    train_parser.add_argument("--input", required=True)
    train_parser.add_argument("--output", required=True)
    train_parser.add_argument("--vocab-size", type=int, default=512)
    train_parser.add_argument("--min-frequency", type=int, default=2)
    encode_parser = commands.add_parser("encode", help="Encode UTF-8 text as token IDs.")
    encode_parser.add_argument("--tokenizer", required=True)
    encode_parser.add_argument("--input", required=True)
    decode_parser = commands.add_parser("decode", help="Decode a JSON list of token IDs.")
    decode_parser.add_argument("--tokenizer", required=True)
    decode_parser.add_argument("--input", required=True,
                               help="Text file containing a JSON array of token IDs.")
    args = parser.parse_args()

    if args.command == "train":
        text = Path(args.input).read_text(encoding="utf-8")
        tokenizer = ARULTokenizer.train(text, args.vocab_size, args.min_frequency)
        tokenizer.save(args.output)
        print(f"Saved {len(tokenizer.tokens)} tokens to {args.output}")
    elif args.command == "encode":
        tokenizer = ARULTokenizer.load(args.tokenizer)
        text = Path(args.input).read_text(encoding="utf-8")
        print(json.dumps(tokenizer.encode(text)))
    else:
        tokenizer = ARULTokenizer.load(args.tokenizer)
        ids = json.loads(Path(args.input).read_text(encoding="utf-8"))
        print(tokenizer.decode(ids), end="")


if __name__ == "__main__":
    main()
