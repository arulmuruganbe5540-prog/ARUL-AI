"""Generate a short sequence from one still image using ARUL's own checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

try:
    from .still_video_train import StillImageVideoNet, load_rgb
except ImportError:
    from still_video_train import StillImageVideoNet, load_rgb


def save_tensor(tensor, path):
    values = tensor.detach().float().clamp(-1, 1).add(1).mul(127.5).round().byte()
    pixels = values.permute(1, 2, 0).contiguous().cpu().view(-1).tolist()
    Image.frombytes("RGB", (values.shape[-1], values.shape[-2]), bytes(pixels)).save(path)


@torch.inference_mode()
def generate(checkpoint: Path, source: Path, output: Path, frames: int, device: str):
    if frames < 2 or frames > 120:
        raise ValueError("--frames must be between 2 and 120")
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    config = state.get("config", {})
    if config.get("task") != "single_image_to_video" or state.get("architecture") != "arul_original_scratch":
        raise ValueError("Checkpoint is not an ARUL single-image-to-video checkpoint.")
    model = StillImageVideoNet(int(config["base_channels"]))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    source_tensor = load_rgb(source, int(config["size"])).unsqueeze(0).to(device)
    output.mkdir(parents=True, exist_ok=True)
    for stale in output.glob("frame_*.png"):
        stale.unlink()
    (output / "arul_single_image_video.gif").unlink(missing_ok=True)
    images = []
    first_path = output / "frame_0000.png"
    save_tensor(source_tensor[0], first_path)
    with Image.open(first_path) as image:
        images.append(image.convert("RGB").copy())
    for index in range(1, frames):
        timestamp = torch.tensor([[index / (frames - 1)]], dtype=torch.float32, device=device)
        prediction = model(source_tensor, timestamp)[0]
        path = output / f"frame_{index:04d}.png"
        save_tensor(prediction, path)
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    gif = output / "arul_single_image_video.gif"
    images[0].save(gif, save_all=True, append_images=images[1:], duration=120, loop=0, optimize=False)
    return gif


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="One source image")
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    result = generate(Path(args.checkpoint), Path(args.input), Path(args.output), args.frames, device)
    print(f"Generated output: {result}")


if __name__ == "__main__":
    main()
