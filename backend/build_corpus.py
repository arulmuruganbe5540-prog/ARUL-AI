#!/usr/bin/env python3
"""Build an ARUL AI corpus from text files explicitly supplied by the user.

No network access or automatic scraping is performed. The user must provide
accurate source and permission details before the files are combined.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, type=Path,
                        help="UTF-8 text file to include; repeat for multiple files.")
    parser.add_argument("--source-name", required=True,
                        help="Name of the original creator/source.")
    parser.add_argument("--origin", required=True,
                        help="Where the text came from; URL or local/original description.")
    parser.add_argument("--permission", required=True,
                        help="Exact license or permission allowing AI training.")
    parser.add_argument("--collected-on", required=True,
                        help="Collection date in YYYY-MM-DD format.")
    parser.add_argument("--processing", default="UTF-8 text concatenation; no paraphrasing.",
                        help="Describe transformations applied.")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "tamil_corpus.txt")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.json")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing existing output and manifest files.")
    args = parser.parse_args()

    try:
        date.fromisoformat(args.collected_on)
    except ValueError:
        parser.error("--collected-on must be a real date in YYYY-MM-DD format.")

    fields = (args.source_name, args.origin, args.permission, args.processing)
    if any(not value.strip() for value in fields):
        parser.error("Source, origin, permission, and processing details cannot be blank.")
    placeholders = ("replace with", "yyyy-mm-dd", "todo", "unknown", "not sure")
    if any(any(marker in value.lower() for marker in placeholders) for value in fields):
        parser.error("Replace example/unknown values with truthful source details.")

    output = args.output.resolve()
    manifest_path = args.manifest.resolve()
    if not args.overwrite and (output.exists() or manifest_path.exists()):
        parser.error("Output or manifest already exists. Use --overwrite only if replacement is intended.")

    chunks: list[str] = []
    total_chars = 0
    for source_path in args.input:
        path = source_path.expanduser().resolve()
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            parser.error(f"Input is not valid UTF-8 ({path}): {exc}")
        if "\x00" in text:
            parser.error(f"Input contains NUL bytes: {path}")
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not cleaned:
            parser.error(f"Input is empty or whitespace-only: {path}")
        chunks.append(cleaned)
        total_chars += len(cleaned)

    combined = "\n\n".join(chunks) + "\n"
    manifest = {
        "project": "ARUL AI",
        "purpose": "Record the lawful origin and handling of the local training corpus.",
        "sources": [{
            "name": args.source_name.strip(),
            "origin": args.origin.strip(),
            "license_or_permission": args.permission.strip(),
            "collected_on": args.collected_on,
            "processing": args.processing.strip(),
            "input_files": [str(path) for path in args.input],
        }],
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(combined, encoding="utf-8", newline="\n")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(f"Corpus created: {output}")
    print(f"Manifest created: {manifest_path}")
    print(f"Input files: {len(chunks)}")
    print(f"Characters: {total_chars:,}")
    print("Next: run python backend/validate_corpus.py")
    print("Reminder: the manifest records what you entered; it does not verify legal rights.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
