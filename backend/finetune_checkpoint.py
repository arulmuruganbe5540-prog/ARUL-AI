"""Continue training an existing ARUL checkpoint without changing its tokenizer.

The source checkpoint is read-only. Outputs go to a separate directory.
This supports legacy ARUL v17 checkpoints whose tokenizer has no role tokens.
Use reviewed UTF-8 text formatted as plain Tamil Q&A or explanatory prose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

try:
    from .tokenizer import ARULTokenizer
    from .train_from_scratch import TinyARULTransformer, batches, evaluation_batches
except ImportError:
    from tokenizer import ARULTokenizer
    from train_from_scratch import TinyARULTransformer, batches, evaluation_batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune an existing ARUL checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to the original latest.pt; never modified.")
    parser.add_argument("--tokenizer", required=True, help="Matching legacy tokenizer.json.")
    parser.add_argument("--data", required=True, help="Reviewed UTF-8 Tamil training corpus.")
    parser.add_argument("--out", default="models/arul-v17-finetuned", help="New output directory.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--eval-batches", type=int, default=10)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.save_every < 1:
        raise SystemExit("--steps, --batch-size, and --save-every must be positive.")
    if not 0 < args.learning_rate <= 1e-3:
        raise SystemExit("--learning-rate must be > 0 and <= 0.001 for conservative fine-tuning.")
    if not 0.05 <= args.validation_fraction <= 0.3:
        raise SystemExit("--validation-fraction must be between 0.05 and 0.3.")
    if not 1 <= args.eval_batches <= 100:
        raise SystemExit("--eval-batches must be between 1 and 100.")

    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = Path(args.tokenizer)
    data_path = Path(args.data)
    for path in (checkpoint_path, tokenizer_path, data_path):
        if not path.is_file():
            raise SystemExit(f"Required file not found: {path}")

    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise SystemExit("Checkpoint format is invalid: expected a model state dictionary.")
    config = state.get("config")
    required = {"vocab_size", "seq_len", "width", "heads", "layers", "dropout"}
    if not isinstance(config, dict) or not required.issubset(config):
        raise SystemExit("Checkpoint is missing the ARUL model configuration.")

    tokenizer = ARULTokenizer.load(tokenizer_path)
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if tokenizer.vocab_size != int(config["vocab_size"]):
        raise SystemExit(
            f"Tokenizer/model vocabulary mismatch: tokenizer={tokenizer.vocab_size}, "
            f"checkpoint={config['vocab_size']}. Do not retrain or replace this tokenizer."
        )
    expected_hash = state.get("tokenizer_sha256")
    if expected_hash and expected_hash != tokenizer_hash:
        raise SystemExit("Tokenizer fingerprint does not match the checkpoint.")

    try:
        text = data_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SystemExit("Training corpus must be UTF-8.") from exc
    if len(text.strip()) < 500:
        raise SystemExit("Training corpus is too small; provide at least 500 non-whitespace characters.")
    corpus_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    # Split at paragraph boundaries before tokenization to reduce train/validation leakage.
    paragraphs = [part.strip() for part in text.replace("\r\n", "\n").split("\n\n") if part.strip()]
    if len(paragraphs) < 5:
        raise SystemExit("Provide at least 5 separate paragraphs so validation can be held out.")
    validation_count = max(1, round(len(paragraphs) * args.validation_fraction))
    validation_text = "\n\n".join(paragraphs[-validation_count:])
    train_text = "\n\n".join(paragraphs[:-validation_count])
    train_ids = tokenizer.encode(train_text)
    validation_ids = tokenizer.encode(validation_text)
    seq_len = int(config["seq_len"])
    if len(train_ids) <= seq_len + 1 or len(validation_ids) <= seq_len + 1:
        raise SystemExit(
            f"Not enough tokens for context length {seq_len}: "
            f"train={len(train_ids)}, validation={len(validation_ids)}. "
            "Provide a larger corpus; the legacy tokenizer must remain unchanged."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyARULTransformer(**config).to(device)
    model.load_state_dict(state["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_tensor = torch.tensor(train_ids, dtype=torch.long)
    validation_tensor = torch.tensor(validation_ids, dtype=torch.long)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy the exact tokenizer into the new run directory; the source is never edited.
    output_tokenizer = out_dir / "tokenizer.json"
    if output_tokenizer.exists() and hashlib.sha256(output_tokenizer.read_bytes()).hexdigest() != tokenizer_hash:
        raise SystemExit("Output directory already contains a different tokenizer; choose a new --out path.")
    if not output_tokenizer.exists():
        shutil.copy2(tokenizer_path, output_tokenizer)

    start_step = int(state.get("step", 0))
    best_validation_loss = float("inf")
    history = []

    @torch.inference_mode()
    def evaluate() -> float:
        model.eval()
        windows = evaluation_batches(
            validation_tensor, args.batch_size, seq_len, device, args.eval_batches
        )
        weighted_loss = 0.0
        token_count = 0
        for x_val, y_val in windows:
            logits = model(x_val)
            loss_sum = F.cross_entropy(
                logits.reshape(-1, config["vocab_size"]), y_val.reshape(-1),
                reduction="sum"
            )
            weighted_loss += float(loss_sum.item())
            token_count += y_val.numel()
        model.train()
        return weighted_loss / max(token_count, 1)

    def save(step: int, val_loss: float) -> None:
        nonlocal best_validation_loss
        payload = {
            "step": step,
            "source_checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "config": config,
            "tokenizer_sha256": tokenizer_hash,
            "corpus_sha256": corpus_hash,
            "validation_loss": val_loss,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        temp = out_dir / "latest.pt.tmp"
        torch.save(payload, temp)
        os.replace(temp, out_dir / "latest.pt")
        snapshot = out_dir / f"step-{step:08d}.pt"
        shutil.copy2(out_dir / "latest.pt", snapshot)
        if val_loss < best_validation_loss:
            best_validation_loss = val_loss
            best_tmp = out_dir / "best.pt.tmp"
            shutil.copy2(out_dir / "latest.pt", best_tmp)
            os.replace(best_tmp, out_dir / "best.pt")
        metrics = {
            "source_checkpoint": str(checkpoint_path),
            "source_checkpoint_sha256": payload["source_checkpoint_sha256"],
            "step": step,
            "device": device,
            "config": config,
            "tokenizer_sha256": tokenizer_hash,
            "corpus_sha256": corpus_hash,
            "train_tokens": len(train_ids),
            "validation_tokens": len(validation_ids),
            "validation_loss": val_loss,
            "best_validation_loss": best_validation_loss,
            "learning_rate": args.learning_rate,
            "validation_fraction": args.validation_fraction,
            "history": history[-100:],
            "training_mode": "fine_tune_existing_checkpoint",
        }
        tmp_metrics = out_dir / "training.json.tmp"
        tmp_metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_metrics, out_dir / "training.json")
        print(f"saved step={step} validation_loss={val_loss:.4f} best={best_validation_loss:.4f}")

    model.train()
    initial_val = evaluate()
    print(
        f"ARUL fine-tuning | device={device} | source_step={start_step} | "
        f"train_tokens={len(train_ids)} | validation_tokens={len(validation_ids)} | "
        f"initial_validation_loss={initial_val:.4f}"
    )
    for offset in range(1, args.steps + 1):
        x, y = batches(train_tensor, args.batch_size, seq_len, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, config["vocab_size"]), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if offset % 10 == 0:
            history.append({"step": start_step + offset, "train_loss": float(loss.item())})
            print(f"step={start_step + offset} train_loss={loss.item():.4f} ppl={math.exp(min(loss.item(), 20)):.2f}")
        if offset % args.save_every == 0 or offset == args.steps:
            save(start_step + offset, evaluate())


if __name__ == "__main__":
    main()
