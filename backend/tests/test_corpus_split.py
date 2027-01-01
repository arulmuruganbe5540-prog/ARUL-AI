"""Tests for corpus splitting used by ARUL training."""
import unittest

from backend.train_from_scratch import split_corpus


class CorpusSplitTests(unittest.TestCase):
    def test_keeps_question_and_answer_in_same_split(self):
        first = "<|user|>\nகேள்வி ஒன்று\n<|assistant|>\nபதில் ஒன்று"
        second = "<|user|>\nகேள்வி இரண்டு\n<|assistant|>\nபதில் இரண்டு"
        train, validation = split_corpus(first + "\n\n" + second, 0.5)
        self.assertEqual(train.strip(), first)
        self.assertEqual(validation.strip(), second)
        self.assertIn("<|assistant|>\nபதில் ஒன்று", train)
        self.assertIn("<|assistant|>\nபதில் இரண்டு", validation)

    def test_falls_back_to_line_boundary_for_plain_text(self):
        train, validation = split_corpus("one\ntwo\nthree\nfour", 0.5)
        self.assertTrue(train.endswith("\n"))
        self.assertTrue(validation.startswith("three"))
        self.assertTrue(train)
        self.assertTrue(validation)


if __name__ == "__main__":
    unittest.main()
