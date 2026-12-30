"""Unit tests for ARUL's byte-level BPE tokenizer."""
import tempfile
import unittest
from pathlib import Path

from backend.tokenizer import ARULTokenizer


class TokenizerTests(unittest.TestCase):
    def test_round_trip_tamil_english_and_unseen_unicode(self):
        training = "அருள் AI\nதமிழ் மொழி\n"
        tokenizer = ARULTokenizer.train(training, vocab_size=280, min_frequency=1)
        sample = "வணக்கம்! ARUL AI 🚀 — புதிய எழுத்து"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_save_load_preserves_encoding(self):
        tokenizer = ARULTokenizer.train("தமிழ் தமிழ் AI AI", 270, 1)
        sample = "தமிழ் AI!"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            loaded = ARULTokenizer.load(path)
        self.assertEqual(loaded.encode(sample), tokenizer.encode(sample))
        self.assertEqual(loaded.decode(loaded.encode(sample)), sample)

    def test_empty_text(self):
        tokenizer = ARULTokenizer.train("", 256)
        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")

    def test_invalid_vocab_size(self):
        with self.assertRaises(ValueError):
            ARULTokenizer.train("தமிழ்", 100)


if __name__ == "__main__":
    unittest.main()
