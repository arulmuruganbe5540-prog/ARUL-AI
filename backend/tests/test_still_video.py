"""CPU tests for original single-image-to-video model and inference."""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from PIL import Image
    from backend.still_video_train import StillImageVideoNet, StillVideoDataset, train
    from backend.still_video_generate import generate
except ModuleNotFoundError:
    torch = None
    Image = None


@unittest.skipIf(torch is None, "PyTorch and Pillow are required for media CPU tests.")
class StillVideoTests(unittest.TestCase):
    def write_frame(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (value, value // 2, 255 - value)).save(path)

    def make_dataset(self, root):
        for clip in range(2):
            for frame in range(5):
                self.write_frame(root / f"clip-{clip}" / f"{frame:03d}.png", 20 + clip * 40 + frame * 25)

    def test_model_output_shape_and_time_condition(self):
        model = StillImageVideoNet(base=4)
        source = torch.zeros(2, 3, 32, 32)
        first = model(source, torch.zeros(2, 1))
        later = model(source, torch.ones(2, 1))
        self.assertEqual(tuple(first.shape), (2, 3, 32, 32))
        self.assertEqual(tuple(later.shape), (2, 3, 32, 32))

    def test_dataset_has_source_time_and_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_dataset(root)
            dataset = StillVideoDataset(root, 32, "train")
            source, time_value, target = dataset[0]
            self.assertEqual(tuple(source.shape), (3, 32, 32))
            self.assertEqual(tuple(time_value.shape), (1,))
            self.assertEqual(tuple(target.shape), (3, 32, 32))
            self.assertGreater(float(time_value), 0)
            self.assertLessEqual(float(time_value), 1)

    def test_single_clip_holdout_preserves_late_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for frame in range(10):
                self.write_frame(root / "one-clip" / f"{frame:03d}.png", 10 + frame * 20)
            train_set = StillVideoDataset(root, 32, "train")
            validation_set = StillVideoDataset(root, 32, "validation")
            train_times = [float(train_set[i][1]) for i in range(len(train_set))]
            validation_times = [float(validation_set[i][1]) for i in range(len(validation_set))]
            self.assertLess(max(train_times), min(validation_times))
            self.assertGreater(min(validation_times), 0.5)

    def test_train_and_generate_gif_from_one_still(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "clips"
            self.make_dataset(data)
            out = root / "checkpoint"
            args = type("Args", (), {"size": 32, "epochs": 1, "batch_size": 2,
                "learning_rate": 1e-3, "device": "cpu", "data": str(data),
                "base_channels": 4, "out": str(out)})()
            train(args)
            state = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(state["config"]["task"], "single_image_to_video")
            source = data / "clip-0" / "000.png"
            gif = generate(out / "best.pt", source, root / "generated", 3, "cpu")
            self.assertTrue(gif.is_file())
            self.assertTrue((root / "generated" / "frame_0002.png").is_file())
            with Image.open(source) as original, Image.open(root / "generated" / "frame_0000.png") as first:
                self.assertEqual(first.getpixel((0, 0)), original.getpixel((0, 0)))

    def test_invalid_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "bad.pt"
            torch.save({"config": {"task": "video_next_frame_prediction"},
                        "architecture": "arul_original_scratch"}, bad)
            source = root / "source.png"
            self.write_frame(source, 50)
            with self.assertRaisesRegex(ValueError, "not an ARUL single-image"):
                generate(bad, source, root / "out", 3, "cpu")


if __name__ == "__main__":
    unittest.main()
