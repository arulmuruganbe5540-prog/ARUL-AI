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

    def test_chat_markers_are_dedicated_tokens(self):
        tokenizer = ARULTokenizer.train("<|user|> வணக்கம்\n<|assistant|> வணக்கம்\n", 280, 1)
        encoded = tokenizer.encode("<|user|> வணக்கம்<|assistant|>வணக்கம்")
        self.assertIn(tokenizer.special_token_ids["<|user|>"], encoded)
        self.assertIn(tokenizer.special_token_ids["<|assistant|>"], encoded)
        self.assertEqual(tokenizer.decode(encoded), "<|user|> வணக்கம்<|assistant|>வணக்கம்")
        self.assertEqual(tokenizer.vocab_size, len(tokenizer.tokens) + 2)

    def test_special_tokens_survive_save_load(self):
        tokenizer = ARULTokenizer.train("<|user|> கேள்வி\n<|assistant|> பதில்", 270, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            loaded = ARULTokenizer.load(path)
        sample = "<|user|> கேள்வி<|assistant|> பதில்"
        self.assertEqual(loaded.decode(loaded.encode(sample)), sample)
        self.assertEqual(loaded.special_token_ids, tokenizer.special_token_ids)

    def test_rejects_out_of_range_ids(self):
        tokenizer = ARULTokenizer.train("தமிழ்", 256)
        for token_id in (-1, tokenizer.vocab_size):
            with self.assertRaises(ValueError):
                tokenizer.decode([token_id])

    def test_empty_text(self):
        tokenizer = ARULTokenizer.train("", 256)
        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")

    def test_invalid_vocab_size(self):
        with self.assertRaises(ValueError):
            ARULTokenizer.train("தமிழ்", 100)


if __name__ == "__main__":
    unittest.main()
