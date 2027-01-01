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

import torch

try:
    from .evaluate import load_checkpoint
    from .tokenizer import ARULTokenizer
    from .train_from_scratch import TinyARULTransformer
except ImportError:
    from evaluate import load_checkpoint
    from tokenizer import ARULTokenizer
    from train_from_scratch import TinyARULTransformer


def normalize(text: str) -> str:
    """Normalize whitespace and punctuation while preserving Tamil letters."""
    text = text.casefold().strip()
    text = re.sub(r"[^\w\u0B80-\u0BFF]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    pred = normalize(prediction).split()
    gold = normalize(reference).split()
    if not pred or not gold:
        return float(pred == gold)
    remaining = list(gold)
    overlap = 0
    for token in pred:
        if token in remaining:
            overlap += 1
            remaining.remove(token)
    if not overlap:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


@torch.inference_mode()
def greedy_generate(model, tokenizer, question: str, max_new_tokens: int, device: str) -> str:
    prompt = "<|user|>\n" + question.strip() + "\n<|assistant|>\n"
    ids = tokenizer.encode(prompt)
    initial_length = len(ids)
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


def read_test_records(path: Path) -> list[dict]:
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
        records.append({"question": question.strip(), "expected_answer": answer.strip()})
    if not records:
        raise ValueError("No test questions found.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Separate held-out UTF-8 JSONL test set.")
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
    records = read_test_records(data_path)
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
