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

FORMAT_VERSION = 2
BASE_VOCAB_SIZE = 256
DEFAULT_SPECIAL_TOKENS = ("<|user|>", "<|assistant|>")


class ARULTokenizer:
    def __init__(self, tokens: list[bytes], merges: list[tuple[int, int, int]],
                 special_tokens: list[str] | None = None):
        if len(tokens) < BASE_VOCAB_SIZE:
            raise ValueError("Tokenizer vocabulary must contain all 256 byte tokens.")
        if tokens[:BASE_VOCAB_SIZE] != [bytes([i]) for i in range(BASE_VOCAB_SIZE)]:
            raise ValueError("Invalid base byte vocabulary.")
        self.tokens = tokens
        self.merges = merges
        self.special_tokens = list(special_tokens or [])
        if len(set(self.special_tokens)) != len(self.special_tokens) or any(
                not isinstance(token, str) or not token for token in self.special_tokens):
            raise ValueError("Special tokens must be unique, non-empty strings.")
        self.special_token_ids = {
            token: len(self.tokens) + index
            for index, token in enumerate(self.special_tokens)
        }
        self.id_to_special_token = {
            token_id: token for token, token_id in self.special_token_ids.items()
        }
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
        return cls(tokens, merges, list(DEFAULT_SPECIAL_TOKENS))

    @property
    def vocab_size(self) -> int:
        return len(self.tokens) + len(self.special_tokens)

    def _encode_bytes(self, text: str) -> list[int]:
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

    def encode(self, text: str) -> list[int]:
        if not self.special_tokens:
            return self._encode_bytes(text)
        ids: list[int] = []
        cursor = 0
        while cursor < len(text):
            matches = [(text.find(token, cursor), token)
                       for token in self.special_tokens]
            matches = [(position, token) for position, token in matches if position >= 0]
            if not matches:
                ids.extend(self._encode_bytes(text[cursor:]))
                break
            position, token = min(matches, key=lambda item: (item[0], -len(item[1])))
            ids.extend(self._encode_bytes(text[cursor:position]))
            ids.append(self.special_token_ids[token])
            cursor = position + len(token)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        parts: list[str] = []
        byte_buffer = bytearray()

        def flush_bytes():
            if byte_buffer:
                try:
                    parts.append(bytes(byte_buffer).decode("utf-8"))
                except UnicodeDecodeError as exc:
                    raise ValueError("Token IDs do not form valid UTF-8 text.") from exc
                byte_buffer.clear()

        for token_id in ids:
            if not isinstance(token_id, int) or token_id < 0 or token_id >= self.vocab_size:
                raise ValueError("Token ID is outside this tokenizer vocabulary.")
            if token_id in self.id_to_special_token:
                flush_bytes()
                parts.append(self.id_to_special_token[token_id])
            else:
                byte_buffer.extend(self.tokens[token_id])
        flush_bytes()
        return "".join(parts)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "arul-byte-bpe",
            "format_version": FORMAT_VERSION,
            "tokens_hex": [token.hex() for token in self.tokens],
            "merges": [list(merge) for merge in self.merges],
            "special_tokens": self.special_tokens,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ARULTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "arul-byte-bpe":
            raise ValueError("Not an ARUL byte-BPE tokenizer file.")
        if payload.get("format_version") not in (1, FORMAT_VERSION):
            raise ValueError("Unsupported tokenizer format version.")
        tokens = [bytes.fromhex(item) for item in payload["tokens_hex"]]
        merges = [tuple(int(value) for value in item) for item in payload["merges"]]
        special_tokens = payload.get("special_tokens", [])
        return cls(tokens, merges, special_tokens)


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
        print(f"Saved {tokenizer.vocab_size} tokens to {args.output} "
              f"({len(tokenizer.special_tokens)} dedicated special tokens)")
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
