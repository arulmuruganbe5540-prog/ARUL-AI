#!/usr/bin/env python3
"""Prepare a rights-reviewed, privacy-screened ARUL text corpus from JSONL.

Fail-closed: each record needs explicit training approval, provenance, a recognized
license/permission basis, and a privacy review. This is a screening aid, not legal
advice or a guarantee that all personal data has been detected. Human review remains
mandatory before training.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

ALLOWED_LICENSES = {"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "Public-Domain", "Explicit-Permission"}
PATTERNS = [
    ("email", re.compile(r"(?i)\\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}\\b")),
    ("aadhaar_like", re.compile(r"(?<!\\d)(?:\\d[ -]?){12}(?!\\d)")),
    ("pan_like", re.compile(r"(?i)\\b[A-Z]{5}\\d{4}[A-Z]\\b")),
    ("indian_phone", re.compile(r"(?<!\\d)(?:\\+91[ -]?)?[6-9]\\d{9}(?!\\d)")),
]

def normalize_text(value: str) -> str:
    value = value.replace("\\ufeff", "").replace("\\r\\n", "\\n").replace("\\r", "\\n")
    value = "\\n".join(line.rstrip() for line in value.splitlines())
    value = re.sub(r"[\\t\\u00a0 ]+", " ", value)
    value = re.sub(r"\\n{3,}", "\\n\\n", value)
    return value.strip()

def screen_and_redact(text: str) -> tuple[str, Counter[str]]:
    counts: Counter[str] = Counter()
    for label, pattern in PATTERNS:
        text, count = pattern.subn(f"[REDACTED_{label.upper()}]", text)
        counts[label] += count
    return text, counts

def validate_record(item: Any, line_number: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"Line {line_number}: record must be a JSON object")
    required = ("text", "source_name", "origin", "license", "license_evidence", "collected_on")
    for field in required:
        if not isinstance(item.get(field), str) or not item[field].strip():
            raise ValueError(f"Line {line_number}: missing required field '{field}'")
    if item.get("approved_for_training") is not True:
        raise ValueError(f"Line {line_number}: approved_for_training must be true")
    if item.get("privacy_reviewed") is not True:
        raise ValueError(f"Line {line_number}: privacy_reviewed must be true")
    if item["license"] not in ALLOWED_LICENSES:
        raise ValueError(f"Line {line_number}: license '{item['license']}' is not on the approved allowlist")
    try:
        parsed = date.fromisoformat(item["collected_on"])
        if parsed.isoformat() != item["collected_on"]:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"Line {line_number}: collected_on must be YYYY-MM-DD") from exc
    if not item["origin"].startswith(("https://", "http://")):
        raise ValueError(f"Line {line_number}: origin must be an http(s) URL")
    if "Project Madurai" in item["source_name"] and item["license"] != "Explicit-Permission":
        raise ValueError(f"Line {line_number}: Project Madurai content requires record-specific permission review; do not assume free download means unrestricted model-training rights")
    return item

def prepare(input_path: Path, output_path: Path, manifest_path: Path) -> dict[str, Any]:
    try:
        lines = input_path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("Input must be UTF-8 JSONL") from exc
    output: list[str] = []
    seen: set[str] = set()
    source_rows: list[dict[str, Any]] = []
    redactions: Counter[str] = Counter()
    duplicate_count = 0
    rejected_short = 0
    for line_number, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            item = validate_record(json.loads(raw), line_number)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_number}: invalid JSON") from exc
        text = normalize_text(item["text"])
        text, found = screen_and_redact(text)
        redactions.update(found)
        if len(text) < 80:
            rejected_short += 1
            continue
        digest = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
        if digest in seen:
            duplicate_count += 1
            continue
        seen.add(digest)
        output.append(text)
        source_rows.append({
            "source_name": item["source_name"], "origin": item["origin"],
            "license": item["license"], "license_evidence": item["license_evidence"],
            "collected_on": item["collected_on"], "text_sha256": digest,
        })
    if not output:
        raise ValueError("No eligible text records remain after approval, privacy, and duplicate checks")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    corpus = "\\n\\n".join(output) + "\\n"
    output_path.write_text(corpus, encoding="utf-8")
    report = {
        "input_file": input_path.name, "output_file": output_path.name,
        "records_written": len(output), "duplicate_records_removed": duplicate_count,
        "short_records_removed": rejected_short, "redactions_by_type": dict(redactions),
        "corpus_characters": len(corpus),
        "corpus_sha256": hashlib.sha256(corpus.encode("utf-8")).hexdigest(),
        "sources": source_rows,
        "warning": "Automated pattern screening cannot guarantee removal of all personal data. Human review is mandatory.",
    }
    manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    return report

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare an approved ARUL training corpus")
    parser.add_argument("--input", required=True, help="Reviewed UTF-8 JSONL input")
    parser.add_argument("--output", required=True, help="Output UTF-8 corpus text")
    parser.add_argument("--manifest", required=True, help="Output JSON provenance manifest")
    args = parser.parse_args()
    report = prepare(Path(args.input), Path(args.output), Path(args.manifest))
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
