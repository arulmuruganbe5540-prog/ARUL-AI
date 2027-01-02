"""Original single-image-conditioned video frame research baseline.

Random initialization only. Learns a clip's later frames conditioned on its first
frame and normalized time. This is not text-to-video and cannot invent reliable
semantics or motion without suitable training data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_rgb(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        return torch.tensor(list(image.getdata()), dtype=torch.float32).view(size, size, 3).permute(2, 0, 1).contiguous().div(127.5).sub(1)


class StillVideoDataset(Dataset):
    """First frame + normalized timestamp -> later frame, split by clip."""
    def __init__(self, root: Path, size: int, split: str = "train", validation_fraction: float = .2):
        if not 0 < validation_fraction < .5:
            raise ValueError("validation_fraction must be between 0 and 0.5")
        clips = []
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            frames = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            if len(frames) >= 3:
                clips.append(frames)
        if not clips:
            raise ValueError("Need clip folders with at least three chronologically named image frames.")
        rng = random.Random(20270102)
        rng.shuffle(clips)
        selected = []
        if len(clips) >= 2:
            count = max(1, int(len(clips) * validation_fraction))
            count = min(count, len(clips) - 1)
            selected = clips[count:] if split == "train" else clips[:count]
        else:
            frames = clips[0]
            cut = max(2, min(len(frames) - 1, int(len(frames) * (1 - validation_fraction))))
            selected = [frames[:cut]] if split == "train" else [frames[0], *frames[cut:]]
            if split != "train":
                # Validation retains the true first frame as conditioning, but targets only held-out later frames.
                selected = [frames[0], *frames[cut:]]
        self.samples = []
        for frames in selected:
            source = frames[0]
            targets = frames[1:]
            denominator = max(len(frames) - 1, 1)
            for index, target in enumerate(targets, start=1):
                self.samples.append((source, target, index / denominator))
        if not self.samples:
            raise ValueError(f"No {split} still-conditioned video samples available.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        source, target, time_value = self.samples[index]
        return load_rgb(source, self.size), torch.tensor([time_value], dtype=torch.float32), load_rgb(target, self.size)


class StillImageVideoNet(nn.Module):
    """Small time-conditioned encoder-decoder, randomly initialized."""
    def __init__(self, base: int = 32):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(1, base), nn.GELU(), nn.Linear(base, base), nn.GELU())
        self.enc1 = nn.Sequential(nn.Conv2d(3 + base, base, 3, 1, 1), nn.GELU(), nn.Conv2d(base, base, 3, 1, 1), nn.GELU())
        self.down1 = nn.Sequential(nn.Conv2d(base, base * 2, 4, 2, 1), nn.GELU(), nn.Conv2d(base * 2, base * 2, 3, 1, 1), nn.GELU())
        self.down2 = nn.Sequential(nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.GELU(), nn.Conv2d(base * 4, base * 4, 3, 1, 1), nn.GELU())
        self.mid = nn.Sequential(nn.Conv2d(base * 4, base * 4, 3, 1, 1), nn.GELU())
        self.up1 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.dec1 = nn.Sequential(nn.Conv2d(base * 4, base * 2, 3, 1, 1), nn.GELU())
        self.up0 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.dec0 = nn.Sequential(nn.Conv2d(base * 2, base, 3, 1, 1), nn.GELU())
        self.out = nn.Sequential(nn.Conv2d(base + 3, base, 3, 1, 1), nn.GELU(), nn.Conv2d(base, 3, 3, 1, 1), nn.Tanh())

    def forward(self, source, time_value):
        embedding = self.time_mlp(time_value).unsqueeze(-1).unsqueeze(-1)
        embedding = embedding.expand(-1, -1, source.shape[-2], source.shape[-1])
        a = self.enc1(torch.cat([source, embedding], dim=1))
        b = self.down1(a)
        c = self.mid(self.down2(b))
        d = self.dec1(torch.cat([self.up1(c), b], dim=1))
        e = self.dec0(torch.cat([self.up0(d), a], dim=1))
        return self.out(torch.cat([e, source], dim=1))


def metrics(prediction, target):
    mae = F.l1_loss(prediction, target).item()
    mse = F.mse_loss(prediction, target).item()
    psnr = 99.0 if mse <= 1e-10 else 10 * math.log10(4 / mse)
    return {"mae": mae, "mse": mse, "psnr_db": psnr}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    totals = {"mae": 0.0, "mse": 0.0, "psnr_db": 0.0}
    count = 0
    for source, time_value, target in loader:
        prediction = model(source.to(device), time_value.to(device)).cpu()
        values = metrics(prediction, target)
        for key in totals:
            totals[key] += values[key] * len(source)
        count += len(source)
    model.train()
    return {key: round(value / max(count, 1), 6) for key, value in totals.items()} | {"samples": count}


def dataset_hash(root):
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        digest.update(path.relative_to(root).as_posix().encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def train(args):
    if args.size < 32 or args.size % 8:
        raise SystemExit("--size must be >=32 and divisible by 8")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    root, out = Path(args.data), Path(args.out)
    train_set = StillVideoDataset(root, args.size, "train")
    val_set = StillVideoDataset(root, args.size, "validation")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    config = {"task": "single_image_to_video", "size": args.size, "base_channels": args.base_channels,
              "batch_size": args.batch_size, "learning_rate": args.learning_rate}
    digest = dataset_hash(root)
    model = StillImageVideoNet(args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_mae, start_epoch = float("inf"), 0
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        if state.get("config") == config and state.get("dataset_sha256") == digest:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            best_mae = float(state.get("best_validation_mae", float("inf")))
            start_epoch = int(state.get("epoch", 0))
            print(f"Resuming at epoch {start_epoch}")
        else:
            (out / "best.pt").unlink(missing_ok=True)
    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        model.train()
        losses = []
        for source, time_value, target in train_loader:
            source, time_value, target = source.to(device), time_value.to(device), target.to(device)
            prediction = model(source, time_value)
            loss = F.l1_loss(prediction, target) + .25 * F.mse_loss(prediction, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
        result = evaluate(model, val_loader, device)
        result["train_loss"] = round(sum(losses) / max(len(losses), 1), 6)
        improved = result["mae"] < best_mae
        if improved:
            best_mae = result["mae"]
        state = {"epoch": epoch, "config": config, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "validation": result,
                 "best_validation_mae": best_mae, "dataset_sha256": digest,
                 "architecture": "arul_original_scratch", "pretrained_weights": False}
        for name in (["latest.pt", "best.pt"] if improved else ["latest.pt"]):
            temporary = out / (name + ".tmp")
            torch.save(state, temporary)
            os.replace(temporary, out / name)
        report = {"epoch": epoch, "task": config["task"], "config": config,
                  "dataset_sha256": digest, "evaluation_split": "held_out",
                  "metrics": result, "weights_origin": "random_initialization",
                  "pretrained_weights": False, "metrics_scope": "pixel-level only"}
        (out / f"evaluation_epoch_{epoch:04d}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"epoch": epoch, "device": device, **result}))
    print(f"Completed single-image-to-video research baseline: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
