"""Capability-specific, non-executing evaluation for ARUL text-model tasks.

Supported: text QA (lexical metrics), math (numeric tolerance), and Python code
(AST equivalence and syntax only; generated code is NEVER executed).
Image/video records are explicitly reported as unsupported until native models
and artifact-based evaluators exist.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

try:
    from .qa_metrics import normalize, token_f1
except ImportError:
    from qa_metrics import normalize, token_f1


TASK_TYPES = {"text", "math", "code", "image", "video"}
TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:,\d{3})*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def numeric_value(value: str) -> Decimal | None:
    """Extract one unambiguous numeric answer, supporting Tamil digits."""
    text = value.translate(TAMIL_DIGITS).replace(",", "")
    matches = NUMBER_RE.findall(text)
    if len(matches) != 1:
        return None
    try:
        number = Decimal(matches[0])
        return number if number.is_finite() else None
    except InvalidOperation:
        return None


def compare_math(prediction: str, expected: str, tolerance: str = "0") -> dict:
    pred_num, expected_num = numeric_value(prediction), numeric_value(expected)
    try:
        allowed = Decimal(tolerance)
        if not allowed.is_finite() or allowed < 0:
            raise InvalidOperation
    except InvalidOperation:
        raise ValueError("Math tolerance must be a finite non-negative decimal.")
    if pred_num is not None and expected_num is not None:
        difference = abs(pred_num - expected_num)
        return {
            "passed": difference <= allowed,
            "prediction_value": str(pred_num),
            "expected_value": str(expected_num),
            "absolute_error": str(difference),
            "tolerance": str(allowed),
            "metric": "numeric_absolute_tolerance",
        }
    passed = normalize(prediction) == normalize(expected)
    return {"passed": passed, "metric": "normalized_exact_text_fallback"}


def compare_python_code(prediction: str, expected: str) -> dict:
    """Compare parsed Python syntax trees without executing untrusted code."""
    try:
        pred_tree = ast.parse(prediction)
    except (SyntaxError, ValueError, TypeError) as exc:
        return {"passed": False, "syntax_valid": False, "reason": str(exc),
                "metric": "python_ast_equivalence"}
    try:
        expected_tree = ast.parse(expected)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError(f"Expected reference code is invalid Python: {exc}") from exc
    pred_ast = ast.dump(pred_tree, annotate_fields=True, include_attributes=False)
    expected_ast = ast.dump(expected_tree, annotate_fields=True, include_attributes=False)
    return {
        "passed": pred_ast == expected_ast,
        "syntax_valid": True,
        "metric": "python_ast_equivalence",
        "review_required": True,
        "note": "AST equivalence is not a functional unit test; generated code was not executed.",
    }


def evaluate_prediction(task_type: str, prediction: str, expected: str,
                        tolerance: str = "0") -> dict:
    if task_type == "math":
        return compare_math(prediction, expected, tolerance)
    if task_type == "code":
        return compare_python_code(prediction, expected)
    if task_type == "text":
        return {
            "passed": normalize(prediction) == normalize(expected),
            "token_f1": round(token_f1(prediction, expected), 4),
            "metric": "normalized_exact_match_and_token_f1",
        }
    if task_type in {"image", "video"}:
        return {
            "passed": None,
            "status": "unsupported",
            "metric": None,
            "reason": "ARUL has no native image/video generation checkpoint and artifact evaluator connected yet.",
        }
    raise ValueError(f"Unsupported task_type: {task_type}")


def read_task_records(path: Path, training_corpus: Path | None = None) -> list[dict]:
    records = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_number}: invalid JSON.") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_number}: expected an object.")
        task_type = item.get("task_type")
        language = item.get("language") or ""
        question, expected = item.get("question"), item.get("expected_answer")
        if task_type not in TASK_TYPES:
            raise ValueError(f"Line {line_number}: task_type must be one of {sorted(TASK_TYPES)}.")
        if language not in {"", "ta", "en"}:
            raise ValueError(f"Line {line_number}: language must be ta or en.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Line {line_number}: question is required.")
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError(f"Line {line_number}: expected_answer is required.")
        if any(marker in question or marker in expected for marker in ("<|user|>", "<|assistant|>")):
            raise ValueError(f"Line {line_number}: reserved ARUL role marker found.")
        key = (task_type, language, normalize(question))
        if key in seen:
            raise ValueError(f"Line {line_number}: duplicate task question.")
        seen.add(key)
        record = {"task_type": task_type, "language": language, "question": question.strip(),
                  "expected_answer": expected.strip()}
        if task_type == "math":
            record["tolerance"] = str(item.get("tolerance", "0"))
            # Validate tolerance at ingestion time.
            compare_math("0", "0", record["tolerance"])
        if task_type == "code":
            # Catch invalid gold data before running a benchmark.
            try:
                ast.parse(record["expected_answer"])
            except SyntaxError as exc:
                raise ValueError(f"Line {line_number}: expected_answer is not valid Python code.") from exc
        records.append(record)
    if not records:
        raise ValueError("No task records found.")
    if training_corpus is not None:
        training_text = training_corpus.read_text(encoding="utf-8-sig")
        training_questions = re.findall(
            r"<\|user\|>\s*(.*?)\s*<\|assistant\|>", training_text, flags=re.DOTALL
        )
        if training_questions:
            training_keys = [normalize(q) for q in training_questions]
            # Typed training prompts include a skill/language prefix; check
            # whether the raw benchmark question appears inside that prompt.
            overlap = [
                r["question"] for r in records
                if any(normalize(r["question"]) == key or normalize(r["question"]) in key
                       for key in training_keys)
            ]
        else:
            # For plain-text language-model corpora, compare normalized
            # questions against the complete normalized text. This is an
            # exact-substring check, not a semantic leakage proof.
            normalized_training = normalize(training_text)
            overlap = [r["question"] for r in records
                       if normalize(r["question"]) in normalized_training]
        if overlap:
            raise ValueError(f"Test leakage detected: {len(overlap)} question(s) overlap training.")
    return records


def main() -> None:
    import torch
    try:
        from .evaluate import load_checkpoint
        from .qa_evaluate import greedy_generate
        from .tokenizer import ARULTokenizer
        from .train_from_scratch import TinyARULTransformer
    except ImportError:
        from evaluate import load_checkpoint
        from qa_evaluate import greedy_generate
        from tokenizer import ARULTokenizer
        from train_from_scratch import TinyARULTransformer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--training-corpus", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--output", default="arul_capability_evaluation.json")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 512:
        raise SystemExit("--max-new-tokens must be between 1 and 512.")
    data_path, training_path, checkpoint_path = map(Path, (args.data, args.training_corpus, args.checkpoint))
    if not data_path.is_file() or not training_path.is_file() or not checkpoint_path.is_file():
        raise SystemExit("Test data, training corpus, or checkpoint was not found.")
    records = read_task_records(data_path, training_path)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable.")
    state = load_checkpoint(checkpoint_path, device)
    config = state.get("config")
    if not isinstance(config, dict):
        raise SystemExit("Checkpoint has no valid model configuration.")
    tokenizer_path = Path(args.tokenizer) if args.tokenizer else checkpoint_path.parent / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise SystemExit("Matching tokenizer was not found.")
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if state.get("tokenizer_sha256") != tokenizer_hash:
        raise SystemExit("Tokenizer fingerprint does not match checkpoint.")
    tokenizer = ARULTokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != int(config["vocab_size"]):
        raise SystemExit("Tokenizer vocabulary does not match checkpoint.")
    model = TinyARULTransformer(**config).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    results = []
    for index, record in enumerate(records, 1):
        if record["task_type"] in {"image", "video"}:
            prediction = ""
        else:
            prediction = greedy_generate(model, tokenizer, record["question"], args.max_new_tokens, device)
        score = evaluate_prediction(record["task_type"], prediction, record["expected_answer"],
                                    record.get("tolerance", "0"))
        results.append({"case": index, **record, "prediction": prediction, **score})
    summary = {}
    groups = defaultdict(list)
    for item in results:
        group_key = item["task_type"] + ("_" + item["language"] if item.get("language") else "")
        groups[group_key].append(item)
    for group_key, group in sorted(groups.items()):
        supported = [r for r in group if r.get("passed") is not None]
        summary[group_key] = {
            "cases": len(group),
            "supported_cases": len(supported),
            "pass_rate": round(sum(bool(r["passed"]) for r in supported) / len(supported), 4) if supported else None,
            "unsupported_cases": len(group) - len(supported),
        }
    report = {
        "project": "ARUL AI",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": state.get("step"),
        "test_file_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "tokenizer_sha256": tokenizer_hash,
        "device": device,
        "summary": summary,
        "results": results,
        "limitations": [
            "Math scoring uses numeric tolerance or normalized exact-text fallback; it does not verify reasoning.",
            "Python code is parsed and compared by AST only. Generated code is never executed; functional correctness needs a separate trusted sandbox.",
            "Image/video cases are explicitly unsupported until ARUL has native generation models and artifact evaluators.",
            "A development benchmark used for remediation is not an untouched final benchmark."
        ],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
