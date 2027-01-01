import unittest

from backend.qa_evaluate import normalize, token_f1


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


if __name__ == "__main__":
    unittest.main()
