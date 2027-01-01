"""Evaluate an ARUL checkpoint on a separate, never-trained-on test corpus.

The tokenizer must be the exact tokenizer paired with the checkpoint. This
reports next-token loss/perplexity only; it does not certify answer quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

try:
    from .generate import load_checkpoint
    from .tokenizer import ARULTokenizer
    from .train_from_scratch import TinyARULTransformer
except ImportError:
    from generate import load_checkpoint
    from tokenizer import ARULTokenizer
    from train_from_scratch import TinyARULTransformer


@torch.inference_mode()
def evaluate(model, ids: torch.Tensor, seq_len: int, batch_size: int,
             eval_batches: int, device: str, seed: int) -> dict:
    max_start = len(ids) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"Test corpus has {len(ids)} tokens; at least {seq_len + 2} are required."
        )
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    total_loss = 0.0
    total_tokens = 0
    model.eval()
    for _ in range(eval_batches):
        starts = torch.randint(0, max_start, (batch_size,), generator=rng)
        x = torch.stack([ids[i:i + seq_len] for i in starts]).to(device)
        y = torch.stack([ids[i + 1:i + seq_len + 1] for i in starts]).to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
        )
        total_loss += float(loss.item())
        total_tokens += int(y.numel())
    average_loss = total_loss / total_tokens
    return {
        "test_loss": average_loss,
        "test_perplexity": math.exp(min(average_loss, 20)),
        "evaluated_tokens": total_tokens,
        "eval_batches": eval_batches,
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate ARUL on a separate UTF-8 test file."
    )
    parser.add_argument("--data", required=True,
                        help="Separate test text; do not reuse training/validation text.")
    parser.add_argument("--checkpoint", default="models/arul-tiny-v2/best.pt")
    parser.add_argument("--tokenizer", default=None,
                        help="Defaults to tokenizer.json beside the checkpoint.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", default=None,
                        help="Optional JSON report path.")
    args = parser.parse_args()

    if args.batch_size < 1 or args.eval_batches < 1:
        raise SystemExit("--batch-size and --eval-batches must be positive.")
    data_path = Path(args.data)
    checkpoint_path = Path(args.checkpoint)
    if not data_path.is_file():
        raise SystemExit(f"Test corpus not found: {data_path}")
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no CUDA GPU is available.")

    tokenizer_path = Path(args.tokenizer) if args.tokenizer else checkpoint_path.parent / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise SystemExit(f"Tokenizer not found: {tokenizer_path}")

    state = load_checkpoint(checkpoint_path, device)
    config = state.get("config")
    if not isinstance(config, dict):
        raise SystemExit("Checkpoint has no valid model configuration.")
    expected_hash = state.get("tokenizer_sha256")
    actual_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if not expected_hash or expected_hash != actual_hash:
        raise SystemExit("Tokenizer fingerprint does not match checkpoint.")

    tokenizer = ARULTokenizer.load(tokenizer_path)
    # vocab_size includes the dedicated <|user|> and <|assistant|> IDs;
    # len(tokenizer.tokens) counts only the byte-BPE token table.
    if tokenizer.vocab_size != int(config["vocab_size"]):
        raise SystemExit("Tokenizer vocabulary size does not match checkpoint.")
    test_text = data_path.read_text(encoding="utf-8")
    if not test_text.strip():
        raise SystemExit("Test corpus is empty.")
    test_ids = torch.tensor(tokenizer.encode(test_text), dtype=torch.long)

    model = TinyARULTransformer(**config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    metrics = evaluate(
        model, test_ids, int(config["seq_len"]), args.batch_size,
        args.eval_batches, device, args.seed
    )
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": state.get("step"),
        "test_file": str(data_path),
        "test_file_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "tokenizer_sha256": actual_hash,
        "device": device,
        **metrics,
        "interpretation": (
            "Next-token metrics only. This does not measure factual accuracy, "
            "instruction following, safety, or conversational quality."
        ),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
