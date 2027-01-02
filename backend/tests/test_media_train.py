"""Smoke tests for ARUL's original media research baselines."""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from PIL import Image
    from backend.media_train import (
        ImageTranslationNet, NextFrameNet, PairedImageDataset,
        VideoClipDataset, image_metrics, train,
    )
except ModuleNotFoundError:
    torch = None
    Image = None


@unittest.skipIf(torch is None, "PyTorch and Pillow are installed only in the media CPU smoke job.")
class MediaTrainingTests(unittest.TestCase):
    def write_image(self, path: Path, value: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (value, 255 - value, value // 2)).save(path)

    def test_image_translation_model_preserves_image_dimensions(self):
        model = ImageTranslationNet(base=4)
        result = model(torch.zeros(2, 3, 32, 32))
        self.assertEqual(tuple(result.shape), (2, 3, 32, 32))
        self.assertTrue(torch.all(result <= 1.0))
        self.assertTrue(torch.all(result >= -1.0))

    def test_next_frame_model_predicts_one_rgb_frame(self):
        model = NextFrameNet(input_frames=2, base=4)
        result = model(torch.zeros(2, 6, 32, 32))
        self.assertEqual(tuple(result.shape), (2, 3, 32, 32))

    def test_image_metrics_are_finite_for_identical_images(self):
        values = image_metrics(torch.zeros(1, 3, 8, 8), torch.zeros(1, 3, 8, 8))
        self.assertEqual(values["mae"], 0.0)
        self.assertEqual(values["psnr_db"], 99.0)

    def test_paired_dataset_rejects_unmatched_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_image(root / "input" / "a.png", 20)
            self.write_image(root / "target" / "b.png", 30)
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                PairedImageDataset(root, 32)

    def test_image_training_writes_checkpoints_and_resumes_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "pairs"
            for index in range(4):
                self.write_image(root / "input" / f"{index}.png", 20 + index * 20)
                self.write_image(root / "target" / f"{index}.png", 100 + index * 20)
            out = Path(tmp) / "image-out"
            args = type("Args", (), {
                "size": 32, "epochs": 1, "batch_size": 1, "learning_rate": 1e-3,
                "device": "cpu", "data": str(root), "task": "image",
                "base_channels": 4, "input_frames": 2, "out": str(out),
            })()
            train(args)
            state = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(state["epoch"], 1)
            self.assertFalse(state.get("pretrained_weights", False))
            train(args)
            state = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(state["epoch"], 2)
            self.assertTrue((out / "training.json").is_file())
            self.assertTrue((out / "evaluation_epoch_0001.json").is_file())
            self.assertTrue((out / "evaluation_epoch_0002.json").is_file())

    def test_video_clip_dataset_and_training_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "clips"
            for clip in range(2):
                for frame in range(5):
                    self.write_image(root / f"clip-{clip}" / f"{frame:03d}.png", 20 + clip * 30 + frame * 15)
            dataset = VideoClipDataset(root, 32, 2, "train")
            inputs, target = dataset[0]
            self.assertEqual(tuple(inputs.shape), (6, 32, 32))
            self.assertEqual(tuple(target.shape), (3, 32, 32))
            out = Path(tmp) / "video-out"
            args = type("Args", (), {
                "size": 32, "epochs": 1, "batch_size": 1, "learning_rate": 1e-3,
                "device": "cpu", "data": str(root), "task": "video",
                "base_channels": 4, "input_frames": 2, "out": str(out),
            })()
            train(args)
            state = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(state["config"]["task"], "video_next_frame_prediction")
            self.assertTrue((out / "best.pt").is_file())
            self.assertTrue((out / "evaluation_epoch_0001.json").is_file())


if __name__ == "__main__":
    unittest.main()
