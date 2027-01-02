import unittest
from backend.curriculum_to_qa import build_candidates


class CurriculumToQATests(unittest.TestCase):
    def test_creates_question_answer_candidates(self):
        md = "## Python — மாறிகள்\n\nமாறி என்பது பெயரிடப்பட்ட மதிப்பு.\n\nதரவு வகை மதிப்பின் தன்மையைச் சொல்கிறது."
        rows = build_candidates(md, "docs/seed.md", "2027-01-02")
        self.assertEqual(len(rows), 2)
        self.assertIn("கேள்வி:", rows[0]["text"])
        self.assertIn("பதில்:", rows[0]["text"])
        self.assertEqual(rows[0]["section"], "Python — மாறிகள்")

    def test_candidates_are_not_approved_for_training(self):
        rows = build_candidates("## பாடம்\n\nஇது ஒரு விளக்கம்.", "seed.md", "2027-01-02")
        self.assertFalse(rows[0]["approved_for_training"])
        self.assertFalse(rows[0]["privacy_reviewed"])
        self.assertEqual(rows[0]["review_status"], "needs_owner_and_subject_review")

    def test_empty_markdown_produces_no_rows(self):
        self.assertEqual(build_candidates("# தலைப்பு மட்டும்", "seed.md", "2027-01-02"), [])


if __name__ == "__main__":
    unittest.main()
