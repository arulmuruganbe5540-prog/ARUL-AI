"""Run ARUL's original image translation or autoregressive next-frame model."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

try:
    from .media_train import IMAGE_EXTENSIONS, ImageTranslationNet, NextFrameNet, image_tensor
except ImportError:
    from media_train import IMAGE_EXTENSIONS, ImageTranslationNet, NextFrameNet, image_tensor


def save_tensor(tensor: torch.Tensor, path: Path):
    values = tensor.detach().float().clamp(-1, 1).add(1).mul(127.5).round().byte()
    pixels = values.permute(1, 2, 0).contiguous().cpu().view(-1).tolist()
    height, width = values.shape[-2], values.shape[-1]
    Image.frombytes("RGB", (width, height), bytes(pixels)).save(path)


def load_model(checkpoint: Path, task: str, device: str):
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    config = state.get("config", {})
    expected = "image_to_image" if task == "image" else "video_next_frame_prediction"
    if config.get("task") != expected or state.get("architecture") != "arul_original_scratch":
        raise ValueError(f"Checkpoint is not an ARUL {task} media checkpoint.")
    if task == "image":
        model = ImageTranslationNet(config["base_channels"])
    else:
        model = NextFrameNet(config["input_frames"], config["base_channels"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, config


@torch.inference_mode()
def translate_image(checkpoint: Path, source: Path, output: Path, device: str):
    model, config = load_model(checkpoint, "image", device)
    tensor = image_tensor(source, int(config["size"])).unsqueeze(0).to(device)
    result = model(tensor)[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    save_tensor(result, output)
    return output


@torch.inference_mode()
def generate_video(checkpoint: Path, seed_dir: Path, output_dir: Path, frames_to_generate: int, device: str):
    if frames_to_generate < 1 or frames_to_generate > 120:
        raise ValueError("--frames must be between 1 and 120.")
    model, config = load_model(checkpoint, "video", device)
    input_frames = int(config["input_frames"])
    size = int(config["size"])
    paths = sorted(p for p in seed_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if len(paths) < input_frames:
        raise ValueError(f"Seed folder needs at least {input_frames} ordered frames.")
    history = [image_tensor(path, size).to(device) for path in paths[-input_frames:]]
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("frame_*.png"):
        stale.unlink()
    (output_dir / "arul_generated_video.gif").unlink(missing_ok=True)
    for index, frame in enumerate(history):
        save_tensor(frame, output_dir / f"frame_{index:04d}.png")
    for index in range(frames_to_generate):
        batch = torch.cat(history[-input_frames:], dim=0).unsqueeze(0)
        prediction = model(batch)[0].clamp(-1, 1)
        save_tensor(prediction, output_dir / f"frame_{input_frames + index:04d}.png")
        history.append(prediction)
    all_frames = []
    for path in sorted(output_dir.glob("frame_*.png")):
        with Image.open(path) as image:
            all_frames.append(image.convert("RGB").copy())
    gif_path = output_dir / "arul_generated_video.gif"
    if all_frames:
        all_frames[0].save(gif_path, save_all=True, append_images=all_frames[1:],
                           duration=120, loop=0, optimize=False)
    return gif_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["image", "video"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Source image or folder containing ordered seed frames.")
    parser.add_argument("--output", required=True, help="Output image path or video output directory.")
    parser.add_argument("--frames", type=int, default=16, help="Number of autoregressive frames for video mode.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available.")
    checkpoint, source, output = Path(args.checkpoint), Path(args.input), Path(args.output)
    if not checkpoint.is_file() or not source.exists():
        raise SystemExit("Checkpoint or input path does not exist.")
    result = translate_image(checkpoint, source, output, device) if args.task == "image" else generate_video(checkpoint, source, output, args.frames, device)
    print(f"Generated output: {result}")


if __name__ == "__main__":
    main()
