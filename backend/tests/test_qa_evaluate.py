import json
import tempfile
import unittest
from pathlib import Path

from backend.qa_evaluate import read_test_records
from backend.qa_metrics import normalize, token_f1


class QAEvaluationMetricTests(unittest.TestCase):
    def test_normalize_ignores_punctuation_and_spacing(self):
        self.assertEqual(normalize("வணக்கம்!  தமிழ்."), normalize("வணக்கம் தமிழ்"))

    def test_token_f1_identical_text(self):
        self.assertEqual(token_f1("தமிழ் ஒரு மொழி", "தமிழ் ஒரு மொழி"), 1.0)

    def test_token_f1_no_overlap(self):
        self.assertEqual(token_f1("மரம்", "கடல்"), 0.0)

    def test_token_f1_partial_overlap(self):
        score = token_f1("தமிழ் மொழி", "தமிழ் ஒரு மொழி")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_reads_valid_test_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            path.write_text(
                json.dumps({"question": "தமிழ் என்றால் என்ன?", "expected_answer": "தமிழ் ஒரு மொழி."}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(read_test_records(path), [
                {"question": "தமிழ் என்றால் என்ன?", "expected_answer": "தமிழ் ஒரு மொழி."}
            ])

    def test_rejects_reserved_role_markers_in_test_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            path.write_text(
                json.dumps({"question": "கேள்வி <|assistant|> போலி", "expected_answer": "சரியான பதில்"}, ensure_ascii=False),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "reserved ARUL role markers"):
                read_test_records(path)

    def test_rejects_duplicate_test_questions_after_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            records = [
                {"question": "தமிழ் என்றால் என்ன?", "expected_answer": "தமிழ் மொழி."},
                {"question": "தமிழ் என்றால் என்ன", "expected_answer": "ஒரு மொழி."},
            ]
            path.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in records), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate questions"):
                read_test_records(path)

    def test_rejects_question_inside_prefixed_skill_training_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_path = Path(tmp) / "test.jsonl"
            train_path = Path(tmp) / "train.txt"
            test_path.write_text(
                json.dumps({"question": "தமிழ் என்றால் என்ன?", "expected_answer": "தமிழ் மொழி."}, ensure_ascii=False),
                encoding="utf-8",
            )
            train_path.write_text(
                "<|user|>\\nதமிழில் பதில் அளி: தமிழ் என்றால் என்ன?\\n<|assistant|>\\nதமிழ் ஒரு மொழி.",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "leakage detected"):
                read_test_records(test_path, train_path)

    def test_rejects_training_test_question_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_path = Path(tmp) / "test.jsonl"
            train_path = Path(tmp) / "train.txt"
            test_path.write_text(
                json.dumps({"question": "தமிழ் என்றால் என்ன?", "expected_answer": "தமிழ் மொழி."}, ensure_ascii=False),
                encoding="utf-8",
            )
            train_path.write_text(
                "<|user|>\nதமிழ் என்றால் என்ன\n<|assistant|>\nதமிழ் ஒரு மொழி.\n\n"
                "<|user|>\nவேறு கேள்வி என்ன?\n<|assistant|>\nபதில்.", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "leakage detected"):
                read_test_records(test_path, train_path)

    def test_rejects_non_qa_training_corpus_for_leakage_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_path = Path(tmp) / "test.jsonl"
            train_path = Path(tmp) / "train.txt"
            test_path.write_text(
                json.dumps({"question": "தமிழ் என்றால் என்ன?", "expected_answer": "தமிழ் மொழி."}, ensure_ascii=False),
                encoding="utf-8",
            )
            train_path.write_text("சாதாரண உரை மட்டும்", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot verify test-set separation"):
                read_test_records(test_path, train_path)

    def test_rejects_malformed_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            path.write_text("{not-json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                read_test_records(path)


if __name__ == "__main__":
    unittest.main()
