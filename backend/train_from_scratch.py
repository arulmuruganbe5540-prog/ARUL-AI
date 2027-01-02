"""Train a tiny ARUL language model from random initialization.

This is a research starter, not a capable assistant. It downloads no pretrained
weights and calls no external AI API. Provide a lawful UTF-8 corpus yourself.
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

try:  # Support both `python backend/train_from_scratch.py` and package imports.
    from .tokenizer import ARULTokenizer
    from .corpus_split import split_corpus
except ImportError:  # Direct script execution puts backend/ on sys.path.
    from tokenizer import ARULTokenizer
    from corpus_split import split_corpus


class TinyARULTransformer(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, width: int = 128,
                 heads: int = 4, layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(seq_len, width)
        block = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=4 * width,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu"
        )
        self.blocks = nn.TransformerEncoder(block, num_layers=layers)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size, bias=False)
        self.output.weight = self.token.weight
        # Stable small initialization for the tied token/output embedding and positions.
        nn.init.normal_(self.token.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position.weight, mean=0.0, std=0.02)
        self.seq_len = seq_len

    def forward(self, x):
        batch, length = x.shape
        positions = torch.arange(length, device=x.device).unsqueeze(0)
        h = self.token(x) + self.position(positions)
        causal_mask = torch.triu(
            torch.ones(length, length, device=x.device, dtype=torch.bool),
            diagonal=1
        )
        h = self.blocks(h, mask=causal_mask)
        return self.output(self.norm(h))


def batches(ids: torch.Tensor, batch_size: int, seq_len: int, device: str):
    max_start = len(ids) - seq_len - 1
    if max_start <= 0:
        raise ValueError("Corpus is too small. Add more rights-cleared Tamil text.")
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([ids[i:i + seq_len] for i in starts])
    y = torch.stack([ids[i + 1:i + seq_len + 1] for i in starts])
    return x.to(device), y.to(device)


def evaluation_batches(ids: torch.Tensor, batch_size: int, seq_len: int,
                      device: str, eval_batches: int):
    """Return deterministic, evenly spaced windows across held-out tokens."""
    max_start = len(ids) - seq_len - 1
    if max_start <= 0:
        raise ValueError("Validation corpus is too small for the configured sequence length.")
    total_windows = batch_size * eval_batches
    starts = torch.linspace(0, max_start, steps=total_windows).round().long().tolist()
    result = []
    for offset in range(0, total_windows, batch_size):
        selected = starts[offset:offset + batch_size]
        x = torch.stack([ids[i:i + seq_len] for i in selected])
        y = torch.stack([ids[i + 1:i + seq_len + 1] for i in selected])
        result.append((x.to(device), y.to(device)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/tamil_corpus.txt")
    parser.add_argument("--out", default="models/arul-tiny-v2")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=512)
    parser.add_argument("--tokenizer-min-frequency", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--eval-batches", type=int, default=10)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.seq_len < 2:
        raise SystemExit("--steps and --batch-size must be positive; --seq-len must be >= 2.")
    if args.width < 1 or args.heads < 1 or args.width % args.heads != 0 or args.layers < 1:
        raise SystemExit("--width and --layers must be positive, and --width must be divisible by --heads.")
    if not 0.0 <= args.dropout < 1.0:
        raise SystemExit("--dropout must be in the range [0.0, 1.0).")
    if args.save_every < 1:
        raise SystemExit("--save-every must be at least 1.")
    if not 0.05 <= args.validation_fraction <= 0.3:
        raise SystemExit("--validation-fraction must be between 0.05 and 0.3.")
    if not 1 <= args.eval_batches <= 100:
        raise SystemExit("--eval-batches must be between 1 and 100.")

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            f"Training corpus not found: {data_path}. "
            "Create a UTF-8 corpus from data you have rights to use."
        )
    text = data_path.read_text(encoding="utf-8")
    if not text:
        raise SystemExit("Training corpus is empty.")
    corpus_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

    # Split complete records before tokenizer fitting. For instruction data,
    # preserve each user/assistant pair wholly in one split.
    train_text, validation_text = split_corpus(text, args.validation_fraction)

    if not train_text.strip() or not validation_text.strip():
        raise SystemExit("Corpus is too small for a train/validation split; add more rights-cleared text.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out_dir / "tokenizer.json"
    tokenizer = ARULTokenizer.train(
        train_text,
        vocab_size=args.tokenizer_vocab_size,
        min_frequency=args.tokenizer_min_frequency,
    )
    tokenizer.save(tokenizer_path)
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    train_ids = tokenizer.encode(train_text)
    validation_ids = tokenizer.encode(validation_text)
    if len(train_ids) < args.seq_len + 2:
        raise SystemExit(
            f"Training split has only {len(train_ids)} tokens; need at least {args.seq_len + 2}. "
            "Use more rights-cleared training text or reduce --seq-len."
        )
    if len(validation_ids) < args.seq_len + 2:
        raise SystemExit(
            f"Validation split has only {len(validation_ids)} tokens; need at least {args.seq_len + 2}. "
            "Use a larger corpus or reduce --seq-len."
        )

    ids = torch.tensor(train_ids, dtype=torch.long)
    validation_ids = torch.tensor(validation_ids, dtype=torch.long)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"ARUL from-scratch training | device={device} | "
        f"tokenizer=byte-BPE+special | vocab={tokenizer.vocab_size} | "
        f"train_tokens={len(ids)} | validation_tokens={len(validation_ids)}"
    )

    config = {
        "vocab_size": tokenizer.vocab_size,
        "seq_len": args.seq_len,
        "width": args.width,
        "heads": args.heads,
        "layers": args.layers,
        "dropout": args.dropout,
    }
    model = TinyARULTransformer(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    checkpoint = out_dir / "latest.pt"
    start_step = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        if (state.get("config") == config
                and state.get("tokenizer_sha256") == tokenizer_hash
                and state.get("corpus_sha256") == corpus_sha256):
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_step = int(state.get("step", 0))
            print(f"Resuming from step {start_step}")
        else:
            print(
                "Existing checkpoint does not match this corpus, tokenizer, or config; "
                "starting fresh to avoid mixing incompatible training states."
            )

    @torch.inference_mode()
    def validation_loss(eval_batches: int = args.eval_batches) -> float:
        model.eval()
        values = []
        fixed_windows = evaluation_batches(
            validation_ids, args.batch_size, args.seq_len, device, eval_batches
        )
        for x_val, y_val in fixed_windows:
            logits_val = model(x_val)
            values.append(F.cross_entropy(
                logits_val.reshape(-1, config["vocab_size"]), y_val.reshape(-1)
            ).item())
        model.train()
        return sum(values) / len(values)

    best_path = out_dir / "best.pt"
    best_validation_loss = float("inf")
    if (out_dir / "training.json").is_file():
        try:
            previous_metrics = json.loads((out_dir / "training.json").read_text(encoding="utf-8"))
            if (best_path.is_file()
                    and previous_metrics.get("tokenizer_sha256") == tokenizer_hash
                    and previous_metrics.get("corpus_sha256") == corpus_sha256
                    and previous_metrics.get("config") == config):
                best_validation_loss = float(previous_metrics.get("best_validation_loss", "inf"))
        except (ValueError, TypeError, OSError):
            pass

    def atomic_copy(source: Path, destination: Path):
        temporary = destination.with_name(destination.name + ".tmp")
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)

    def save(step):
        nonlocal best_validation_loss
        val_loss = validation_loss()
        temporary_checkpoint = out_dir / "latest.pt.tmp"
        torch.save({
            "step": step,
            "config": config,
            "tokenizer_sha256": tokenizer_hash,
            "corpus_sha256": corpus_sha256,
            "tokenizer_file": str(tokenizer_path),
            "validation_loss": val_loss,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }, temporary_checkpoint)
        # Replace only after the complete checkpoint has been written.
        os.replace(temporary_checkpoint, checkpoint)
        # Preserve an immutable snapshot for each saved training step.
        atomic_copy(checkpoint, out_dir / f"step-{step:08d}.pt")
        if val_loss < best_validation_loss:
            best_validation_loss = val_loss
            atomic_copy(checkpoint, best_path)
        metrics = {
                "step": step,
                "device": device,
                "config": config,
                "tokenizer": str(tokenizer_path),
                "tokenizer_sha256": tokenizer_hash,
                "corpus_sha256": corpus_sha256,
                "validation_loss": val_loss,
                "validation_fraction": args.validation_fraction,
                "eval_batches": args.eval_batches,
                "validation_sampling": "fixed_evenly_spaced_windows",
                "best_validation_loss": best_validation_loss,
            }
        metrics_path = out_dir / "training.json"
        temporary_metrics_path = out_dir / "training.json.tmp"
        temporary_metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary_metrics_path.replace(metrics_path)
        print(f"Saved checkpoint at step {step}: {checkpoint} | validation_loss={val_loss:.4f}")

    model.train()
    for step in range(start_step + 1, start_step + args.steps + 1):
        x, y = batches(ids, args.batch_size, args.seq_len, device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, config["vocab_size"]), y.reshape(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 10 == 0:
            print(f"step={step} train_loss={loss.item():.4f} train_ppl={math.exp(min(loss.item(), 20)):.2f}")
        if step % args.save_every == 0:
            save(step)
    save(start_step + args.steps)


if __name__ == "__main__":
    main()
