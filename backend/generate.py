"""Generate text with an ARUL checkpoint trained from random initialization.

No external model or AI API is used. A useful response requires a trained
checkpoint and a sufficiently large, rights-cleared training corpus.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

try:  # Support package imports in tests and direct script execution.
    from .tokenizer import ARULTokenizer
    from .train_from_scratch import TinyARULTransformer
except ImportError:  # `python backend/generate.py` puts backend/ on sys.path.
    from tokenizer import ARULTokenizer
    from train_from_scratch import TinyARULTransformer


def load_checkpoint(path: Path, device: str):
    # Checkpoints are project-owned files. weights_only avoids unpickling
    # arbitrary Python objects on supported PyTorch versions.
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # Compatibility with older PyTorch releases.
        return torch.load(path, map_location=device)


def sample_next(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")
    logits = logits / temperature
    if top_k > 0:
        count = min(top_k, logits.numel())
        threshold = torch.topk(logits, count).values[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    probabilities = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probabilities, num_samples=1).item())


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, max_new_tokens: int,
             temperature: float, top_k: int, device: str) -> str:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("Prompt must contain at least one UTF-8 character.")
    context_size = model.seq_len
    for _ in range(max_new_tokens):
        context = torch.tensor([ids[-context_size:]], dtype=torch.long, device=device)
        logits = model(context)[0, -1, :]
        next_id = sample_next(logits, temperature, top_k)
        ids.append(next_id)
    return tokenizer.decode(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with an ARUL checkpoint.")
    parser.add_argument("--checkpoint", default="models/arul-tiny/latest.pt")
    parser.add_argument("--tokenizer", default=None,
                        help="Defaults to tokenizer.json beside the checkpoint.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40,
                        help="0 disables top-k filtering.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.temperature <= 0 or args.top_k < 0:
        raise SystemExit("--temperature must be > 0 and --top-k must be >= 0.")
    if args.max_new_tokens < 0:
        raise SystemExit("--max-new-tokens cannot be negative.")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(
            f"Checkpoint not found: {checkpoint_path}. Train ARUL first; "
            "no pretrained model is downloaded."
        )
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no CUDA GPU is available.")

    state = load_checkpoint(checkpoint_path, device)
    config = state.get("config")
    if not isinstance(config, dict) or "vocab_size" not in config or "seq_len" not in config:
        raise SystemExit("Checkpoint has no compatible ARUL model configuration.")

    tokenizer_path = Path(args.tokenizer) if args.tokenizer else checkpoint_path.parent / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise SystemExit(f"Tokenizer file not found: {tokenizer_path}")
    expected_hash = state.get("tokenizer_sha256")
    actual_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if not expected_hash or actual_hash != expected_hash:
        raise SystemExit("Tokenizer fingerprint does not match this checkpoint.")

    tokenizer = ARULTokenizer.load(tokenizer_path)
    if len(tokenizer.tokens) != int(config["vocab_size"]):
        raise SystemExit("Tokenizer vocabulary size does not match the checkpoint.")

    model = TinyARULTransformer(**config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    print(generate(
        model, tokenizer, args.prompt, args.max_new_tokens,
        args.temperature, args.top_k, device
    ))


if __name__ == "__main__":
    main()
