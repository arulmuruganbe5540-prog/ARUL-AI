#!/usr/bin/env python3
"""Build a local ARUL instruction-style corpus from explicitly approved JSONL Q&A.

Input is one JSON object per line with question, answer, source_name, origin,
license_or_permission, and collected_on. Optional task_type=text|math|code and
language=ta|en add explicit skill/language prompts. Media tasks are rejected here.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path


def build_records(input_path: Path) -> tuple[str, list[dict], int]:
    sources: dict[tuple[str, str, str, str], dict] = {}
    rendered: list[str] = []
    seen: set[tuple[str, str]] = set()
    question_answers: dict[str, str] = {}
    duplicates = 0

    try:
        lines = input_path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("Input must be UTF-8 JSONL.") from exc

    for line_number, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_number}: invalid JSON ({exc.msg}).") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_number}: each record must be a JSON object.")

        required = ("question", "answer", "source_name", "origin",
                    "license_or_permission", "collected_on")
        values = {key: item.get(key) for key in required}
        if any(not isinstance(value, str) or not value.strip() for value in values.values()):
            raise ValueError(f"Line {line_number}: required text fields are missing or blank.")
        task_type = item.get("task_type", "text")
        language = item.get("language", "")
        if task_type not in {"text", "math", "code"}:
            raise ValueError(
                f"Line {line_number}: task_type must be text, math, or code; image/video need a native media trainer."
            )
        if language not in {"", "ta", "en"}:
            raise ValueError(f"Line {line_number}: language must be ta or en.")
        question, answer = values["question"].strip(), values["answer"].strip()
        # Role markers are structural tokens in the tokenizer. Allowing them
        # inside user content could forge extra turns and corrupt training.
        reserved_markers = ("<|user|>", "<|assistant|>")
        if any(marker in question or marker in answer for marker in reserved_markers):
            raise ValueError(
                f"Line {line_number}: question/answer must not contain reserved ARUL role markers."
            )
        if len(question) < 3 or len(answer) < 3:
            raise ValueError(f"Line {line_number}: question and answer must each contain at least 3 characters.")
        if any("\x00" in value for value in values.values()):
            raise ValueError(f"Line {line_number}: NUL characters are not allowed.")
        try:
            parsed_date = date.fromisoformat(values["collected_on"])
            if parsed_date.isoformat() != values["collected_on"]:
                raise ValueError("Date must use the exact YYYY-MM-DD format.")
        except ValueError as exc:
            raise ValueError(f"Line {line_number}: collected_on must be YYYY-MM-DD.") from exc
        forbidden_placeholders = ("replace with", "yyyy-mm-dd", "todo", "unknown", "not sure")
        for key, value in values.items():
            normalized = value.strip().lower()
            if (normalized.startswith("[") and normalized.endswith("]")) or any(
                marker in normalized for marker in forbidden_placeholders
            ):
                raise ValueError(
                    f"Line {line_number}: replace example/placeholder {key} with real content."
                )

        normalized_question = " ".join(question.casefold().split())
        skill_key = f"{task_type}:{language}:{normalized_question}"
        pair = (skill_key, answer)
        previous_answer = question_answers.get(skill_key)
        if previous_answer is not None and previous_answer != answer:
            raise ValueError(
                f"Line {line_number}: the same normalized question has different answers; "
                "review and resolve the conflicting Q&A records before training."
            )
        if pair in seen:
            duplicates += 1
            continue
        seen.add(pair)
        question_answers[skill_key] = answer
        source_key = (values["source_name"].strip(), values["origin"].strip(),
                      values["license_or_permission"].strip(), values["collected_on"])
        source = sources.setdefault(source_key, {
            "name": source_key[0], "origin": source_key[1],
            "license_or_permission": source_key[2], "collected_on": source_key[3],
            "processing": "JSONL question/answer formatted as ARUL user/assistant text.",
        })
        source.setdefault("records", 0)
        source["records"] += 1
        source.setdefault("task_counts", {})
        source["task_counts"][f"{task_type}:{language or 'unspecified'}"] = (
            source["task_counts"].get(f"{task_type}:{language or 'unspecified'}", 0) + 1
        )
        if task_type == "math":
            prefix = "கணிதப் பயிற்சி: " if language != "en" else "Math exercise: "
        elif task_type == "code":
            prefix = "Python coding task: " if language != "en" else "Python coding task: "
        elif language == "ta":
            prefix = "தமிழில் பதில் அளி: "
        elif language == "en":
            prefix = "Answer in English: "
        else:
            prefix = ""
        rendered_question = prefix + question
        rendered.append(f"<|user|>\n{rendered_question}\n<|assistant|>\n{answer}")

    if not rendered:
        raise ValueError("No usable Q&A records found.")
    return "\n\n".join(rendered) + "\n", list(sources.values()), duplicates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Approved UTF-8 JSONL Q&A file.")
    parser.add_argument("--output", type=Path, default=Path("data/tamil_qa_corpus.txt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/tamil_qa_manifest.json"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")
    if not args.overwrite and (args.output.exists() or args.manifest.exists()):
        parser.error("Output or manifest already exists; use --overwrite only when intended.")

    try:
        corpus, sources, duplicates = build_records(args.input)
    except ValueError as exc:
        parser.error(str(exc))

    manifest = {
        "project": "ARUL AI",
        "purpose": "Record provenance for instruction-style Q&A training data.",
        "format": "ARUL user/assistant text",
        "sources": sources,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(corpus, encoding="utf-8", newline="\n")
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(f"Q&A corpus created: {args.output}")
    print(f"Manifest created: {args.manifest}")
    print(f"Unique Q&A records: {sum(source['records'] for source in sources)}")
    print(f"Duplicate Q&A records skipped: {duplicates}")
    print("Reminder: this records the permission you entered; it does not verify legal rights or answer accuracy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
