"""CPU smoke tests for ARUL media inference."""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from PIL import Image
    from backend.media_train import ImageTranslationNet, NextFrameNet
    from backend.media_generate import translate_image, generate_video
except ModuleNotFoundError:
    torch = None
    Image = None


@unittest.skipIf(torch is None, "PyTorch and Pillow are installed only in the media CPU smoke job.")
class MediaGenerationTests(unittest.TestCase):
    def make_image(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (value, value // 2, 255 - value)).save(path)

    def checkpoint(self, path, task):
        if task == "image":
            config = {"task": "image_to_image", "size": 32, "base_channels": 4,
                      "batch_size": 1, "learning_rate": 0.001}
            model = ImageTranslationNet(4)
        else:
            config = {"task": "video_next_frame_prediction", "size": 32,
                      "input_frames": 2, "base_channels": 4,
                      "batch_size": 1, "learning_rate": 0.001}
            model = NextFrameNet(2, 4)
        torch.save({"config": config, "model": model.state_dict(),
                    "architecture": "arul_original_scratch"}, path)

    def test_image_translation_writes_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "image.pt"
            source = root / "source.png"
            output = root / "result.png"
            self.checkpoint(checkpoint, "image")
            self.make_image(source, 90)
            result = translate_image(checkpoint, source, output, "cpu")
            self.assertEqual(result, output)
            self.assertTrue(output.is_file())
            with Image.open(output) as image:
                self.assertEqual(image.size, (32, 32))

    def test_video_rollout_writes_gif_and_ordered_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "video.pt"
            seed = root / "seed"
            output = root / "generated"
            self.checkpoint(checkpoint, "video")
            self.make_image(seed / "0001.png", 50)
            self.make_image(seed / "0002.png", 100)
            result = generate_video(checkpoint, seed, output, 2, "cpu")
            self.assertTrue(result.is_file())
            self.assertTrue((output / "frame_0002.png").is_file())
            self.assertTrue((output / "frame_0003.png").is_file())

    def test_wrong_task_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "video.pt"
            source = root / "source.png"
            self.checkpoint(checkpoint, "video")
            self.make_image(source, 100)
            with self.assertRaisesRegex(ValueError, "not an ARUL image"):
                translate_image(checkpoint, source, root / "result.png", "cpu")


if __name__ == "__main__":
    unittest.main()
