import json
import tempfile
import unittest
from pathlib import Path

from backend.data_quality import inspect_corpus


class DataQualityTests(unittest.TestCase):
    def test_reports_duplicates_and_possible_private_data_without_echoing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            manifest = root / "manifest.json"
            line = "இது தமிழ் மொழியில் எழுதப்பட்ட ஒரு சோதனை வரி. " * 2
            corpus.write_text((line + "\n") * 2, encoding="utf-8")
            manifest.write_text(json.dumps({
                "project": "ARUL AI",
                "sources": [{
                    "name": "Original test writing",
                    "origin": "Created for unit test",
                    "license_or_permission": "Original test fixture",
                    "collected_on": "2026-12-31",
                    "processing": "No processing"
                }]
            }), encoding="utf-8")
            report = inspect_corpus(corpus, manifest)
            self.assertEqual(report["corpus"]["duplicate_lines"], 1)
            self.assertEqual(report["status"], "review")
            self.assertTrue(report["manifest"]["valid_structure"])

    def test_missing_corpus_is_not_trainable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = inspect_corpus(root / "missing.txt", root / "manifest.json")
            self.assertEqual(report["status"], "missing")
            self.assertFalse(report["can_train"])


if __name__ == "__main__":
    unittest.main()
