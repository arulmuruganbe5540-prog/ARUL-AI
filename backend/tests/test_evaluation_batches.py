"""Tests for deterministic held-out validation window selection."""
import unittest

import torch

from backend.train_from_scratch import evaluation_batches


class EvaluationBatchesTests(unittest.TestCase):
    def test_windows_are_deterministic_and_cover_validation_range(self):
        ids = torch.arange(100, dtype=torch.long)
        first = evaluation_batches(ids, batch_size=2, seq_len=5, device="cpu", eval_batches=3)
        second = evaluation_batches(ids, batch_size=2, seq_len=5, device="cpu", eval_batches=3)

        self.assertEqual(len(first), 3)
        starts = []
        for (x1, y1), (x2, y2) in zip(first, second):
            self.assertTrue(torch.equal(x1, x2))
            self.assertTrue(torch.equal(y1, y2))
            self.assertTrue(torch.equal(y1, x1 + 1))
            starts.extend(x1[:, 0].tolist())

        self.assertEqual(starts, sorted(starts))
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1], 94)

    def test_rejects_too_small_validation_data(self):
        with self.assertRaises(ValueError):
            evaluation_batches(torch.arange(6), batch_size=1, seq_len=5,
                               device="cpu", eval_batches=1)


if __name__ == "__main__":
    unittest.main()
