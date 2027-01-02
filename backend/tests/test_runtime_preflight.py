"""Smoke tests for the protected runtime's training preflight."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from backend import runtime_api


class RuntimePreflightTests(unittest.TestCase):
    def test_missing_token_is_rejected(self):
        with patch.object(runtime_api, "TOKEN", "test-secret"):
            with self.assertRaises(HTTPException) as caught:
                runtime_api.require_token(None)
        self.assertEqual(caught.exception.status_code, 401)

    def test_training_is_blocked_when_data_readiness_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "tamil_corpus.txt"
            trainer = root / "train_from_scratch.py"
            corpus.write_text("தமிழ் தரவு. " * 100, encoding="utf-8")
            trainer.write_text("# test trainer", encoding="utf-8")
            output = root / "output"

            with (
                patch.object(runtime_api, "TOKEN", "test-secret"),
                patch.object(runtime_api, "CORPUS", corpus),
                patch.object(runtime_api, "TRAINER", trainer),
                patch.object(runtime_api, "OUTPUT", output),
                patch.object(runtime_api, "LOG_FILE", output / "runtime.log"),
                patch.object(runtime_api, "inspect_corpus", return_value={
                    "can_train": False,
                    "errors": [],
                    "warnings": ["Manifest file is missing."],
                }),
                patch.object(runtime_api, "_process", None),
                patch.object(runtime_api.subprocess, "Popen") as popen,
            ):
                with self.assertRaises(HTTPException) as caught:
                    runtime_api.start_training(
                        runtime_api.TrainingRequest(steps=1),
                        authorization="Bearer test-secret",
                    )

            self.assertEqual(caught.exception.status_code, 400)
            self.assertIn("data-readiness check", caught.exception.detail)
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
