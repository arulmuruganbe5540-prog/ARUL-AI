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


    def test_q_and_a_split_uses_nearest_boundary_even_near_end(self):
        records = [
            f"<|user|>\nகேள்வி {index}\n<|assistant|>\nபதில் {index}"
            for index in range(1, 4)
        ]
        train, validation = split_corpus("\n\n".join(records), 0.1)
        self.assertEqual(train.strip(), "\n\n".join(records[:2]))
        self.assertEqual(validation.strip(), records[2])

    def test_q_and_a_without_record_separator_is_rejected(self):
        text = "<|user|>\nகேள்வி\n<|assistant|>\nபதில்"
        with self.assertRaises(ValueError):
            split_corpus(text, 0.2)

    def test_invalid_validation_fraction_is_rejected(self):
        with self.assertRaises(ValueError):
            split_corpus("one\ntwo", 1.0)


if __name__ == "__main__":
    unittest.main()
