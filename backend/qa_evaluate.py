"""Evaluate ARUL instruction-following on a separate reviewed JSONL test set.

Each UTF-8 JSONL record has: question, expected_answer. This is a small,
transparent benchmark, not proof of factual accuracy or general intelligence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from .qa_metrics import normalize, token_f1


def greedy_generate(model, tokenizer, question: str, max_new_tokens: int, device: str) -> str:
    import torch

    prompt = "<|user|>\n" + question.strip() + "\n<|assistant|>\n"
    ids = tokenizer.encode(prompt)
    initial_length = len(ids)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            context = torch.tensor([ids[-model.seq_len:]], dtype=torch.long, device=device)
            next_id = int(torch.argmax(model(context)[0, -1, :]).item())
            ids.append(next_id)
            if next_id == tokenizer.special_token_ids["<|user|>"]:
                break
    # Generation may stop in the middle of a multi-byte UTF-8 character.
    # Drop only incomplete trailing token(s), rather than failing the report.
    generated = ""
    for end in range(len(ids), initial_length, -1):
        try:
            generated = tokenizer.decode(ids[initial_length:end])
            break
        except ValueError:
            continue
    return generated.split("<|user|>", 1)[0].strip()


def read_test_records(path: Path, training_corpus: Path | None = None) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("Test set must be UTF-8 JSONL.") from exc
    records = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_number}: invalid JSON.") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_number}: expected a JSON object.")
        question, answer = item.get("question"), item.get("expected_answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Line {line_number}: question is missing.")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Line {line_number}: expected_answer is missing.")
        question, answer = question.strip(), answer.strip()
        if any(marker in question or marker in answer
               for marker in ("<|user|>", "<|assistant|>")):
            raise ValueError(
                f"Line {line_number}: question/expected_answer must not contain reserved ARUL role markers."
            )
        records.append({"question": question, "expected_answer": answer})
    if not records:
        raise ValueError("No test questions found.")

    test_questions = [normalize(record["question"]) for record in records]
    if len(set(test_questions)) != len(test_questions):
        raise ValueError("Test set contains duplicate questions after normalization.")

    if training_corpus is not None:
        try:
            training_text = training_corpus.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Training corpus must be UTF-8 for leakage checks.") from exc
        # Q&A corpora are serialized as complete user/assistant turns. A plain
        # text corpus cannot be reliably compared with a Q&A test set, so fail
        # closed instead of reporting a misleading leakage-free score.
        training_questions = re.findall(
            r"<\|user\|>\s*(.*?)\s*<\|assistant\|>",
            training_text,
            flags=re.DOTALL,
        )
        if not training_questions:
            raise ValueError(
                "Training corpus has no ARUL Q&A records; cannot verify test-set separation."
            )
        training_keys = [normalize(question) for question in training_questions]
        # Skill/language training records may add a prefix to the prompt.
        # Detect the original benchmark question inside those tagged prompts.
        overlap = sorted({
            question for question in test_questions
            if any(question == key or question in key for key in training_keys)
        })
        if overlap:
            raise ValueError(
                f"Test set leakage detected: {len(overlap)} normalized question(s) also appear in training data."
            )
    return records


def main() -> None:
    import torch

    try:
        from .evaluate import load_checkpoint
        from .tokenizer import ARULTokenizer
        from .train_from_scratch import TinyARULTransformer
    except ImportError:
        from evaluate import load_checkpoint
        from tokenizer import ARULTokenizer
        from train_from_scratch import TinyARULTransformer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Separate held-out UTF-8 JSONL test set.")
    parser.add_argument("--training-corpus", default=None,
                        help="Optional ARUL Q&A training corpus; checks question overlap before scoring.")
    parser.add_argument("--checkpoint", default="models/arul-tiny-v2/best.pt")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", default="arul_qa_evaluation.json")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 512:
        raise SystemExit("--max-new-tokens must be between 1 and 512.")

    data_path, checkpoint_path = Path(args.data), Path(args.checkpoint)
    if not data_path.is_file() or not checkpoint_path.is_file():
        raise SystemExit("Test file or checkpoint was not found.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable.")

    state = load_checkpoint(checkpoint_path, device)
    config = state.get("config")
    if not isinstance(config, dict):
        raise SystemExit("Checkpoint has no valid ARUL model configuration.")
    tokenizer_path = Path(args.tokenizer) if args.tokenizer else checkpoint_path.parent / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise SystemExit("Matching tokenizer file was not found.")
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if state.get("tokenizer_sha256") != tokenizer_hash:
        raise SystemExit("Tokenizer fingerprint does not match checkpoint.")
    tokenizer = ARULTokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != int(config["vocab_size"]):
        raise SystemExit("Tokenizer vocabulary size does not match checkpoint.")

    model = TinyARULTransformer(**config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    training_corpus = Path(args.training_corpus) if args.training_corpus else None
    if training_corpus is not None and not training_corpus.is_file():
        raise SystemExit("Training corpus for leakage check was not found.")
    records = read_test_records(data_path, training_corpus)
    results = []
    for index, record in enumerate(records, 1):
        prediction = greedy_generate(model, tokenizer, record["question"], args.max_new_tokens, device)
        expected = record["expected_answer"]
        results.append({
            "case": index,
            "question": record["question"],
            "expected_answer": expected,
            "prediction": prediction,
            "exact_match": normalize(prediction) == normalize(expected),
            "token_f1": round(token_f1(prediction, expected), 4),
        })
    report = {
        "project": "ARUL AI",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": state.get("step"),
        "test_file_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "tokenizer_sha256": tokenizer_hash,
        "device": device,
        "cases": len(results),
        "exact_match_rate": round(sum(x["exact_match"] for x in results) / len(results), 4),
        "mean_token_f1": round(sum(x["token_f1"] for x in results) / len(results), 4),
        "decoding": "greedy deterministic",
        "limitations": [
            "Token F1 is a rough lexical-overlap measure; valid Tamil paraphrases may score poorly.",
            "Metrics do not establish factual correctness, safety, or general conversational ability.",
            "Keep this test set separate from all training and validation data."
        ],
        "results": results,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
