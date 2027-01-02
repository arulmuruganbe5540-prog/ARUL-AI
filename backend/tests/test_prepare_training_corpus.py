import json
import tempfile
import unittest
from pathlib import Path
from backend.prepare_training_corpus import prepare

class PrepareCorpusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input = self.root / "in.jsonl"
        self.output = self.root / "out.txt"
        self.manifest = self.root / "manifest.json"

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, text, **overrides):
        row = {
            "text": text, "source_name": "Approved Sample",
            "origin": "https://example.org/source", "license": "CC-BY-4.0",
            "license_evidence": "https://example.org/license", "collected_on": "2027-01-02",
            "approved_for_training": True, "privacy_reviewed": True,
        }
        row.update(overrides)
        return row

    def test_redacts_personal_data_and_deduplicates(self):
        text = "தமிழ் கல்வி அறிவியல் வளர்ச்சி பற்றிய விரிவான உரை " * 8
        self.input.write_text("\\n".join(json.dumps(x, ensure_ascii=False) for x in [
            self.record(text + " contact test@example.com 9876543210"),
            self.record(text + " contact test@example.com 9876543210"),
        ]), encoding="utf-8")
        report = prepare(self.input, self.output, self.manifest)
        result = self.output.read_text(encoding="utf-8")
        self.assertIn("[REDACTED_EMAIL]", result)
        self.assertIn("[REDACTED_INDIAN_PHONE]", result)
        self.assertEqual(report["records_written"], 1)
        self.assertEqual(report["duplicate_records_removed"], 1)

    def test_unapproved_record_fails_closed(self):
        row = self.record("தமிழ் உரை " * 30, approved_for_training=False)
        self.input.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "approved_for_training"):
            prepare(self.input, self.output, self.manifest)

    def test_unknown_license_fails_closed(self):
        row = self.record("தமிழ் உரை " * 30, license="Free Download")
        self.input.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "allowlist"):
            prepare(self.input, self.output, self.manifest)

    def test_project_madurai_needs_explicit_permission(self):
        row = self.record("தமிழ் உரை " * 30, source_name="Project Madurai Sample", license="Public-Domain")
        self.input.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "record-specific permission"):
            prepare(self.input, self.output, self.manifest)

if __name__ == "__main__":
    unittest.main()
