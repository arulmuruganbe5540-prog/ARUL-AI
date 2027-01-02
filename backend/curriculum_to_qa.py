#!/usr/bin/env python3
"""Convert ARUL's original Tamil curriculum Markdown into unapproved QA candidates.

The output is deliberately NOT training-ready: approval and privacy review are false.
A human owner/reviewer must verify accuracy and provenance before changing either flag.
"""
from __future__ import annotations
import argparse
import json
import re
from datetime import date
from pathlib import Path


def build_candidates(markdown: str, source_path: str, collected_on: str | None = None) -> list[dict]:
    day = collected_on or date.today().isoformat()
    sections = re.split(r"(?m)^##\s+", markdown)
    records: list[dict] = []
    for section in sections:
        lines = section.strip().splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        if not title or title.startswith("#"):
            continue
        body = "\n".join(lines[1:]).strip()
        paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for index, paragraph in enumerate(paragraphs, start=1):
            question = f"{title} பற்றி விளக்கவும்."
            text = f"கேள்வி: {question}\nபதில்: {paragraph}"
            records.append({
                "text": text,
                "source_name": "ARUL AI — original Tamil curriculum (draft)",
                "origin": source_path,
                "license": "ARUL-Project-Original",
                "license_evidence": "Original draft authored in the ARUL-AI repository; owner review and approval still required.",
                "collected_on": day,
                "approved_for_training": False,
                "privacy_reviewed": False,
                "review_status": "needs_owner_and_subject_review",
                "section": title,
                "paragraph_index": index,
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    markdown = args.input.read_text(encoding="utf-8")
    rows = build_candidates(markdown, str(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Created {len(rows)} unapproved QA candidates at {args.output}")


if __name__ == "__main__":
    main()
