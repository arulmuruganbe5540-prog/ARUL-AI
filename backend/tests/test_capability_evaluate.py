import json
import tempfile
import unittest
from pathlib import Path

from backend.capability_evaluate import (
    compare_math, compare_python_code, evaluate_prediction, numeric_value,
    read_task_records,
)


class CapabilityEvaluationTests(unittest.TestCase):
    def test_numeric_value_supports_tamil_digits(self):
        self.assertEqual(numeric_value("விடை ௧௨௩"), 123)

    def test_math_tolerance(self):
        self.assertTrue(compare_math("3.1416", "3.14", "0.002")["passed"])
        self.assertFalse(compare_math("3.2", "3.14", "0.01")["passed"])

    def test_math_rejects_ambiguous_multiple_numbers(self):
        self.assertIsNone(numeric_value("2 மற்றும் 3"))

    def test_python_code_ast_ignores_formatting(self):
        result = compare_python_code("x=1\nprint(x)", "x = 1\nprint ( x )")
        self.assertTrue(result["passed"])
        self.assertTrue(result["review_required"])

    def test_python_code_invalid_prediction_does_not_execute(self):
        result = compare_python_code("def (", "print('safe')")
        self.assertFalse(result["passed"])
        self.assertFalse(result["syntax_valid"])

    def test_image_and_video_are_explicitly_unsupported(self):
        self.assertEqual(evaluate_prediction("image", "x", "y")["status"], "unsupported")
        self.assertEqual(evaluate_prediction("video", "x", "y")["status"], "unsupported")

    def test_reads_typed_records_and_rejects_duplicate_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            rows = [
                {"task_type": "math", "question": "2+2?", "expected_answer": "4"},
                {"task_type": "code", "question": "print one", "expected_answer": "print(1)"},
            ]
            path.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
            self.assertEqual(len(read_task_records(path)), 2)
            rows.append(rows[0])
            path.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_task_records(path)

    def test_rejects_invalid_reference_python_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            row = {"task_type": "code", "question": "write code", "expected_answer": "def ("}
            path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not valid Python"):
                read_task_records(path)

    def test_separates_same_question_by_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            rows = [
                {"task_type": "text", "language": "ta", "question": "What is Tamil?", "expected_answer": "தமிழ்"},
                {"task_type": "text", "language": "en", "question": "What is Tamil?", "expected_answer": "Tamil"},
            ]
            path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
            records = read_task_records(path)
            self.assertEqual([item["language"] for item in records], ["ta", "en"])

    def test_plain_text_training_corpus_checks_question_substrings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "test.jsonl"
            train = root / "train.txt"
            data.write_text(json.dumps({
                "task_type": "math", "question": "2+2?", "expected_answer": "4"
            }), encoding="utf-8")
            train.write_text("தமிழ் மொழி பற்றிய பயிற்சி உரை.", encoding="utf-8")
            self.assertEqual(len(read_task_records(data, train)), 1)
            data.write_text(json.dumps({
                "task_type": "text", "question": "தமிழ் மொழி", "expected_answer": "ஒரு மொழி"
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "leakage"):
                read_task_records(data, train)

    def test_rejects_overlap_inside_prefixed_skill_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "test.jsonl"
            train = root / "train.txt"
            data.write_text(json.dumps({
                "task_type": "math", "question": "2+2 எவ்வளவு?", "expected_answer": "4"
            }, ensure_ascii=False), encoding="utf-8")
            train.write_text(
                "<|user|>\\nகணிதப் பயிற்சி: 2+2 எவ்வளவு?\\n<|assistant|>\\n4",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "leakage"):
                read_task_records(data, train)

    def test_rejects_training_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "test.jsonl"
            train = root / "train.txt"
            data.write_text(json.dumps({"task_type":"math","question":"2+2?","expected_answer":"4"}), encoding="utf-8")
            train.write_text("<|user|>\n2+2?\n<|assistant|>\n4", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "leakage"):
                read_task_records(data, train)


if __name__ == "__main__":
    unittest.main()
