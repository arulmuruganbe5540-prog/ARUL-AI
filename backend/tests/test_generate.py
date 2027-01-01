"""Tests for ARUL text generation sampling helpers."""
import unittest

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("PyTorch is not installed in the lightweight CI environment.")

from backend.generate import sample_next


class GenerationHelperTests(unittest.TestCase):
    def test_sampling_returns_valid_token_id(self):
        logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
        token_id = sample_next(logits, temperature=1.0, top_k=1)
        self.assertEqual(token_id, 3)

    def test_invalid_temperature_is_rejected(self):
        with self.assertRaises(ValueError):
            sample_next(torch.tensor([1.0, 2.0]), temperature=0.0, top_k=0)


if __name__ == "__main__":
    unittest.main()
