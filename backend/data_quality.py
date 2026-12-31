"""ARUL corpus quality report: local, read-only, no uploads or training."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "tamil_corpus.txt"
MANIFEST = ROOT / "data" / "manifest.json"

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[- ]?)?[6-9]\d{9}(?!\d)")
PLACEHOLDER_RE = re.compile(r"(?i)\b(?:lorem ipsum|todo|replace this|sample text|test data)\b")
URL_RE = re.compile(r"https?://\S+", re.I)


def inspect_corpus(corpus_path: Path = CORPUS, manifest_path: Path = MANIFEST) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    if not corpus_path.is_file():
        return {"status": "missing", "errors": [f"Corpus file not found: {corpus_path.name}"],
                "warnings": [], "can_train": False}
    raw = corpus_path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return {"status": "failed", "errors": ["Corpus is not valid UTF-8."],
                "warnings": [], "can_train": False}

    lines = [line.strip() for line in content.splitlines() if line.strip()]
    counts = Counter(lines)
    unique = list(counts)
    chars = len(content)
    tamil = sum("\u0B80" <= ch <= "\u0BFF" for ch in content)
    letters = sum(ch.isalpha() for ch in content)
    tamil_ratio = tamil / max(letters, 1)
    duplicate_lines = sum(n - 1 for n in counts.values() if n > 1)
    short_lines = sum(len(line) < 40 for line in lines)
    long_lines = sum(len(line) > 4000 for line in lines)
    placeholder_lines = sum(bool(PLACEHOLDER_RE.search(line)) for line in lines)
    email_matches = sum(len(EMAIL_RE.findall(line)) for line in lines)
    phone_matches = sum(len(PHONE_RE.findall(line)) for line in lines)
    url_lines = sum(bool(URL_RE.search(line)) for line in lines)
    repeated_lines = sum(bool(re.search(r"(.)\1{7,}", line)) for line in lines)

    if not content.strip():
        errors.append("Corpus is empty.")
    if "\x00" in content:
        errors.append("NUL characters found; expected plain text.")
    if chars < 1000:
        warnings.append("Corpus is very small; it is unlikely to train a useful language model.")
    if len(lines) < 100:
        warnings.append("Fewer than 100 non-empty lines; topic and style coverage may be weak.")
    if tamil_ratio < 0.5:
        warnings.append("Tamil letters are less than half of alphabetic characters; review language mix.")
    if duplicate_lines:
        warnings.append(f"{duplicate_lines} duplicate non-empty line(s) detected.")
    if short_lines:
        warnings.append(f"{short_lines} short line(s) under 40 characters; inspect fragments and headings.")
    if long_lines:
        warnings.append(f"{long_lines} very long line(s) over 4,000 characters; consider paragraph splitting.")
    if placeholder_lines:
        warnings.append(f"{placeholder_lines} line(s) contain common placeholder/test phrases.")
    if email_matches or phone_matches:
        warnings.append(f"Possible personal contact data detected ({email_matches} email-like, {phone_matches} phone-like matches); inspect and remove private data.")
    if repeated_lines:
        warnings.append(f"{repeated_lines} line(s) contain unusually repeated characters.")
    if url_lines:
        warnings.append(f"{url_lines} line(s) contain URLs; verify source rights and remove irrelevant link dumps.")

    manifest_ok = False
    manifest_issues = []
    if not manifest_path.is_file():
        manifest_issues.append("Manifest file is missing.")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            sources = manifest.get("sources") if isinstance(manifest, dict) else None
            if not isinstance(manifest, dict) or manifest.get("project") != "ARUL AI":
                manifest_issues.append('Manifest project must be "ARUL AI".')
            if not isinstance(sources, list) or not sources:
                manifest_issues.append("At least one source record is required.")
            else:
                required = ("name", "origin", "license_or_permission", "collected_on", "processing")
                for i, source in enumerate(sources, 1):
                    if not isinstance(source, dict):
                        manifest_issues.append(f"Source {i} must be an object.")
                        continue
                    for field in required:
                        if not str(source.get(field, "")).strip():
                            manifest_issues.append(f"Source {i} is missing {field}.")
            manifest_ok = not manifest_issues
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            manifest_issues.append("Manifest is not readable valid UTF-8 JSON.")
    if manifest_issues:
        warnings.extend("Manifest: " + item for item in manifest_issues)

    return {
        "status": "failed" if errors else ("review" if warnings else "passed"),
        "can_train": not errors and manifest_ok and chars >= 1000,
        "corpus": {
            "file": corpus_path.name, "bytes": len(raw), "characters": chars,
            "non_empty_lines": len(lines), "unique_lines": len(unique),
            "duplicate_lines": duplicate_lines, "tamil_letter_ratio": round(tamil_ratio, 4),
            "short_lines_under_40": short_lines, "long_lines_over_4000": long_lines,
            "placeholder_lines": placeholder_lines, "possible_email_matches": email_matches,
            "possible_phone_matches": phone_matches, "url_lines": url_lines,
            "repeated_character_lines": repeated_lines,
        },
        "manifest": {"present": manifest_path.is_file(), "valid_structure": manifest_ok,
                     "issues": manifest_issues},
        "errors": errors, "warnings": warnings,
        "limitations": [
            "Heuristic checks only; they do not prove copyright permission, factual accuracy, or training suitability.",
            "Possible contact-data counts are shown without revealing matched text.",
            "A passing report does not guarantee a useful model."
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect_corpus(args.corpus, args.manifest)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\\n", encoding="utf-8")
    return 0 if report["status"] != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
