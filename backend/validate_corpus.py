#!/usr/bin/env python3
"""Validate ARUL AI's local training corpus and its provenance manifest.

This tool does not download data, upload data, or start training.
Run from the repository root:
  python backend/validate_corpus.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "data" / "tamil_corpus.txt"
DEFAULT_MANIFEST = ROOT / "data" / "manifest.json"


def load_manifest(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"Manifest not found: {path}")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Manifest must be valid UTF-8 JSON: {exc}")
    if not isinstance(data, dict):
        raise ValueError("Manifest root must be a JSON object.")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    try:
        manifest = load_manifest(args.manifest)
    except ValueError as exc:
        print(f"FAIL: {exc}")
        return 2

    if manifest.get("project") != "ARUL AI":
        errors.append('manifest "project" must be "ARUL AI".')
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        errors.append('manifest "sources" must contain at least one documented source.')
    else:
        for index, source in enumerate(sources, start=1):
            if not isinstance(source, dict):
                errors.append(f"source {index}: expected an object.")
                continue
            for field in ("name", "origin", "license_or_permission", "collected_on", "processing"):
                if not str(source.get(field, "")).strip():
                    errors.append(f"source {index}: missing {field}.")

    if not args.corpus.is_file():
        errors.append(f"Corpus file not found: {args.corpus}")
    else:
        try:
            raw = args.corpus.read_bytes()
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            errors.append(f"Corpus is not valid UTF-8: {exc}")
            content = ""
            raw = b""

        if content:
            if not content.strip():
                errors.append("Corpus is empty or contains only whitespace.")
            if "\x00" in content:
                errors.append("Corpus contains NUL bytes; expected plain text.")
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            unique_lines = set(lines)
            chars = len(content)
            tamil_chars = sum("\u0B80" <= ch <= "\u0BFF" for ch in content)
            print(f"Corpus bytes: {len(raw):,}")
            print(f"Characters: {chars:,}")
            print(f"Non-empty lines: {len(lines):,}")
            print(f"Unique non-empty lines: {len(unique_lines):,}")
            print(f"Tamil-block characters: {tamil_chars:,}")
            if len(lines) > len(unique_lines):
                warnings.append(f"{len(lines) - len(unique_lines)} duplicate non-empty line(s) found.")
            if tamil_chars == 0:
                warnings.append("No Tamil Unicode-block characters found; check that this is the intended corpus.")
            if len(content) < 1000:
                warnings.append("Corpus is very small; it is not enough to train a useful language model.")

    if errors:
        print("\nValidation: FAILED")
        for item in errors:
            print(f"- {item}")
        for item in warnings:
            print(f"WARNING: {item}")
        return 1

    print("\nValidation: PASSED (basic checks only)")
    print("This does not prove ownership, license validity, factual quality, or training suitability.")
    for item in warnings:
        print(f"WARNING: {item}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
