"""Original ARUL media research baselines trained from random initialization.

Image mode learns paired input->target image translation.
Video mode learns next-frame prediction from short frame sequences.
These are research baselines, not general text-to-image or text-to-video systems.
No pretrained weights, external AI API, or remote model downloads are used.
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


def image_tensor(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        values = torch.tensor(list(image.getdata()), dtype=torch.float32)
        return values.view(size, size, 3).permute(2, 0, 1).contiguous().div_(127.5).sub_(1.0)


class PairedImageDataset(Dataset):
    """Pairs files with identical relative names under input/ and target/."""
    def __init__(self, root: Path, size: int, split: str = "train", validation_fraction: float = 0.1):
        self.root = root
        self.size = size
        inputs = root / "input"
        targets = root / "target"
        if not inputs.is_dir() or not targets.is_dir():
            raise ValueError("Image dataset must contain input/ and target/ directories.")
        input_files = {p.relative_to(inputs).as_posix(): p for p in inputs.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}
        target_files = {p.relative_to(targets).as_posix(): p for p in targets.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}
        if set(input_files) != set(target_files):
            missing_targets = sorted(set(input_files) - set(target_files))[:3]
            missing_inputs = sorted(set(target_files) - set(input_files))[:3]
            raise ValueError(f"Unpaired image filenames. Missing targets={missing_targets}; missing inputs={missing_inputs}")
        pairs = sorted((input_files[name], target_files[name]) for name in input_files)
        if len(pairs) < 2:
            raise ValueError("At least two paired images are required for train/validation split.")
        # Stable split: never use validation pairs for gradient updates.
        rng = random.Random(20270102)
        rng.shuffle(pairs)
        validation_count = max(1, int(len(pairs) * validation_fraction))
        validation_count = min(validation_count, len(pairs) - 1)
        self.pairs = pairs[validation_count:] if split == "train" else pairs[:validation_count]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        source, target = self.pairs[index]
        return image_tensor(source, self.size), image_tensor(target, self.size)


class ImageTranslationNet(nn.Module):
    """Small U-Net-like convolutional translator, initialized from scratch."""
    def __init__(self, base: int = 32):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, base, 4, 2, 1), nn.GELU(), nn.Conv2d(base, base, 3, 1, 1), nn.GELU())
        self.enc2 = nn.Sequential(nn.Conv2d(base, base * 2, 4, 2, 1), nn.GELU(), nn.Conv2d(base * 2, base * 2, 3, 1, 1), nn.GELU())
        self.enc3 = nn.Sequential(nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.GELU(), nn.Conv2d(base * 4, base * 4, 3, 1, 1), nn.GELU())
        self.mid = nn.Sequential(nn.Conv2d(base * 4, base * 4, 3, 1, 1), nn.GELU())
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.dec2 = nn.Sequential(nn.Conv2d(base * 4, base * 2, 3, 1, 1), nn.GELU())
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.dec1 = nn.Sequential(nn.Conv2d(base * 2, base, 3, 1, 1), nn.GELU())
        self.up0 = nn.ConvTranspose2d(base, base, 4, 2, 1)
        self.out = nn.Sequential(nn.Conv2d(base + 3, base, 3, 1, 1), nn.GELU(), nn.Conv2d(base, 3, 3, 1, 1), nn.Tanh())

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(a)
        c = self.enc3(b)
        z = self.mid(c)
        z = self.dec2(torch.cat([self.up2(z), b], dim=1))
        z = self.dec1(torch.cat([self.up1(z), a], dim=1))
        z = self.up0(z)
        return self.out(torch.cat([z, x], dim=1))


class VideoClipDataset(Dataset):
    """Loads ordered frame folders and forms input-frame -> next-frame samples."""
    def __init__(self, root: Path, size: int, input_frames: int, split: str = "train", validation_fraction: float = 0.1):
        self.size = size
        clip_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        clips = []
        for folder in clip_dirs:
            frames = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            if len(frames) >= input_frames + 1:
                clips.append(frames)
        if not clips:
            raise ValueError("Video dataset must contain clip folders, each with at least input_frames+1 image frames.")
        rng = random.Random(20270102)
        rng.shuffle(clips)
        if len(clips) >= 2:
            count = max(1, int(len(clips) * validation_fraction))
            count = min(count, len(clips) - 1)
            chosen = clips[count:] if split == "train" else clips[:count]
        else:
            # One clip only: split by chronological windows, with a gap between sets.
            frames = clips[0]
            window_count = len(frames) - input_frames
            if window_count < 2:
                raise ValueError("A single clip needs at least input_frames+2 frames for holdout evaluation.")
            cut = max(1, int(window_count * (1 - validation_fraction)))
            chosen = [frames[:cut + input_frames]] if split == "train" else [frames[cut:]]
        self.windows = []
        for frames in chosen:
            for start in range(len(frames) - input_frames):
                self.windows.append((frames[start:start + input_frames], frames[start + input_frames]))
        if not self.windows:
            raise ValueError(f"No {split} video windows available; add more clips/frames.")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        inputs, target = self.windows[index]
        return torch.cat([image_tensor(path, self.size) for path in inputs], dim=0), image_tensor(target, self.size)


class NextFrameNet(nn.Module):
    """Predicts one next frame from a short stack of prior frames."""
    def __init__(self, input_frames: int = 4, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_frames * 3, base, 5, 1, 2), nn.GELU(),
            nn.Conv2d(base, base, 3, 1, 1), nn.GELU(),
            nn.Conv2d(base, base * 2, 3, 2, 1), nn.GELU(),
            nn.Conv2d(base * 2, base * 2, 3, 1, 1), nn.GELU(),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1), nn.GELU(),
            nn.Conv2d(base, base, 3, 1, 1), nn.GELU(),
            nn.Conv2d(base, 3, 3, 1, 1), nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


def image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    mae = F.l1_loss(prediction, target).item()
    mse = F.mse_loss(prediction, target).item()
    psnr = 99.0 if mse <= 1e-10 else 10.0 * math.log10(4.0 / mse)
    return {"mae": mae, "mse": mse, "psnr_db": psnr}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    totals = {"mae": 0.0, "mse": 0.0, "psnr_db": 0.0}
    count = 0
    for inputs, targets in loader:
        prediction = model(inputs.to(device))
        values = image_metrics(prediction.cpu(), targets)
        batch = len(inputs)
        for key in totals:
            totals[key] += values[key] * batch
        count += batch
    model.train()
    return {key: round(value / max(count, 1), 6) for key, value in totals.items()} | {"samples": count}


def save_checkpoint(out: Path, model, optimizer, epoch: int, config: dict, metrics: dict, best: bool, best_mae: float, dataset_sha256: str):
    out.mkdir(parents=True, exist_ok=True)
    state = {"epoch": epoch, "config": config, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "validation": metrics,
             "best_validation_mae": best_mae, "dataset_sha256": dataset_sha256,
             "architecture": "arul_original_scratch"}
    for name in (["latest.pt", "best.pt"] if best else ["latest.pt"]):
        temporary = out / (name + ".tmp")
        torch.save(state, temporary)
        os.replace(temporary, out / name)
    evaluation = {
        "epoch": epoch,
        "task": config["task"],
        "config": config,
        "dataset_sha256": dataset_sha256,
        "checkpoint": "best.pt" if best else "latest.pt",
        "evaluation_split": "deterministic_held_out",
        "metrics": metrics,
        "metrics_scope": "pixel-level only; does not certify perceptual or semantic quality",
        "weights_origin": "random_initialization",
        "pretrained_weights": False,
    }
    evaluation_path = out / f"evaluation_epoch_{epoch:04d}.json"
    temporary_evaluation = evaluation_path.with_suffix(".json.tmp")
    temporary_evaluation.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary_evaluation, evaluation_path)
    (out / "training.json").write_text(json.dumps({
        "epoch": epoch, "config": config, "validation": metrics,
        "best_checkpoint": best, "best_validation_mae": best_mae,
        "dataset_sha256": dataset_sha256, "weights_origin": "random_initialization",
        "pretrained_weights": False, "external_ai_api": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def train(args):
    if args.size < 32 or args.size % 8:
        raise SystemExit("--size must be >=32 and divisible by 8.")
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise SystemExit("epochs/batch-size must be positive and learning-rate > 0.")
    device = "cuda" if torch.cuda.is_available() and args.device == "auto" else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but PyTorch reports no available CUDA device.")
    root = Path(args.data)
    if args.task == "image":
        train_set = PairedImageDataset(root, args.size, "train")
        val_set = PairedImageDataset(root, args.size, "validation")
        model = ImageTranslationNet(args.base_channels).to(device)
        config = {"task": "image_to_image", "size": args.size, "base_channels": args.base_channels, "batch_size": args.batch_size, "learning_rate": args.learning_rate}
    else:
        train_set = VideoClipDataset(root, args.size, args.input_frames, "train")
        val_set = VideoClipDataset(root, args.size, args.input_frames, "validation")
        model = NextFrameNet(args.input_frames, args.base_channels).to(device)
        config = {"task": "video_next_frame_prediction", "size": args.size,
                  "input_frames": args.input_frames, "base_channels": args.base_channels, "batch_size": args.batch_size, "learning_rate": args.learning_rate}
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    out = Path(args.out)
    dataset_files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    dataset_digest = hashlib.sha256()
    for file_path in dataset_files:
        dataset_digest.update(file_path.relative_to(root).as_posix().encode("utf-8"))
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                dataset_digest.update(chunk)
    dataset_sha256 = dataset_digest.hexdigest()
    best_mae = float("inf")
    start_epoch = 0
    if (out / "latest.pt").exists():
        state = torch.load(out / "latest.pt", map_location=device, weights_only=False)
        if (state.get("config") == config and state.get("architecture") == "arul_original_scratch"
                and state.get("dataset_sha256") == dataset_sha256):
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            best_mae = float(state.get("best_validation_mae", state.get("validation", {}).get("mae", best_mae)))
            start_epoch = int(state.get("epoch", 0))
            print(f"Resuming at epoch {start_epoch}")
        else:
            print("Existing media checkpoint does not match dataset/config; starting a fresh run.")
            (out / "best.pt").unlink(missing_ok=True)
    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        model.train()
        losses = []
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            prediction = model(inputs)
            loss = F.l1_loss(prediction, targets) + 0.25 * F.mse_loss(prediction, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        metrics = evaluate(model, val_loader, device)
        metrics["train_loss"] = round(sum(losses) / max(len(losses), 1), 6)
        improved = metrics["mae"] < best_mae
        if improved:
            best_mae = metrics["mae"]
        save_checkpoint(out, model, optimizer, epoch, config, metrics, improved, best_mae, dataset_sha256)
        print(json.dumps({"epoch": epoch, "device": device, **metrics}, ensure_ascii=False))
    print(f"Completed {args.task} baseline. Output: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["image", "video"], required=True)
    parser.add_argument("--data", required=True, help="Image paired root or video clip-folder root.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--input-frames", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
