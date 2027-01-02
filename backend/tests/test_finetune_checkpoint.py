"""CPU smoke test for safe fine-tuning of an existing ARUL checkpoint."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from backend.tokenizer import ARULTokenizer
from backend.train_from_scratch import TinyARULTransformer


class FineTuneCheckpointTests(unittest.TestCase):
    def test_finetune_preserves_source_and_writes_separate_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paragraphs = [
                ("தமிழ் மொழி மற்றும் அறிவியல் பற்றிய விரிவான விளக்க உரை " * 4).strip(),
                ("கணிதம் இயற்கை வரலாறு மற்றும் தொழில்நுட்பம் பற்றிய உரை " * 4).strip(),
                ("கல்வி அறிவு ஆராய்ச்சி மற்றும் சமூக வளர்ச்சி பற்றிய உரை " * 4).strip(),
                ("மொழி இலக்கியம் பண்பாடு மற்றும் வரலாறு பற்றிய உரை " * 4).strip(),
                ("கணினி அறிவியல் தரவு மற்றும் செயற்கை நுண்ணறிவு பற்றிய உரை " * 4).strip(),
            ]
            corpus = root / "corpus.txt"
            corpus.write_text("\\n\\n".join(paragraphs), encoding="utf-8")
            tokenizer_path = root / "tokenizer.json"
            tokenizer = ARULTokenizer.train(corpus.read_text(encoding="utf-8"), vocab_size=280)
            tokenizer.save(tokenizer_path)
            config = {
                "vocab_size": tokenizer.vocab_size,
                "seq_len": 8,
                "width": 8,
                "heads": 2,
                "layers": 1,
                "dropout": 0.0,
            }
            model = TinyARULTransformer(**config)
            checkpoint = root / "latest.pt"
            torch.save({"step": 7, "config": config, "model": model.state_dict()}, checkpoint)
            original_bytes = checkpoint.read_bytes()
            output = root / "fine-tuned"
            result = subprocess.run(
                [
                    sys.executable, "backend/finetune_checkpoint.py",
                    "--checkpoint", str(checkpoint),
                    "--tokenizer", str(tokenizer_path),
                    "--data", str(corpus),
                    "--out", str(output),
                    "--steps", "1",
                    "--batch-size", "1",
                    "--save-every", "1",
                    "--eval-batches", "1",
                    "--learning-rate", "1e-5",
                ],
                check=False, capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            self.assertEqual(checkpoint.read_bytes(), original_bytes)
            self.assertTrue((output / "latest.pt").is_file())
            self.assertTrue((output / "best.pt").is_file())
            self.assertTrue((output / "training.json").is_file())
            self.assertEqual(
                (output / "tokenizer.json").read_bytes(),
                tokenizer_path.read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
