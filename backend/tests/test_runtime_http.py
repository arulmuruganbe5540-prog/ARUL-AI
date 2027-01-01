"""HTTP-level smoke tests for the protected runtime API."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import runtime_api


class RuntimeHttpTests(unittest.TestCase):
    def setUp(self):
        self.token_patch = patch.object(runtime_api, "TOKEN", "test-secret")
        self.token_patch.start()
        self.client = TestClient(runtime_api.app)

    def tearDown(self):
        self.client.close()
        self.token_patch.stop()

    def test_health_is_public_and_reports_no_arbitrary_execution(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["arbitrary_code_execution"])

    def test_status_requires_bearer_token(self):
        response = self.client.get("/v1/training/status")
        self.assertEqual(response.status_code, 401)

    def test_status_rejects_wrong_bearer_token(self):
        response = self.client.get(
            "/v1/training/status", headers={"Authorization": "Bearer wrong-secret"}
        )
        self.assertEqual(response.status_code, 401)

    def test_status_accepts_correct_bearer_token(self):
        with patch.object(runtime_api, "_torch_runtime", return_value=None):
            response = self.client.get(
                "/v1/training/status", headers={"Authorization": "Bearer test-secret"}
            )
        self.assertEqual(response.status_code, 200)

    def test_quality_endpoint_requires_token_and_returns_report(self):
        with patch.object(runtime_api, "inspect_corpus", return_value={
            "status": "review", "can_train": False, "errors": [], "warnings": ["Check sources."]
        }):
            denied = self.client.get("/v1/data/quality")
            allowed = self.client.get(
                "/v1/data/quality", headers={"Authorization": "Bearer test-secret"}
            )
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.json()["status"], "review")


    def test_qa_evaluation_requires_token(self):
        response = self.client.post("/v1/model/evaluate", json={
            "records": [{"question": "வணக்கம்", "expected_answer": "வணக்கம்"}]
        })
        self.assertEqual(response.status_code, 401)

    def test_qa_evaluation_validates_record_fields_and_count(self):
        headers = {"Authorization": "Bearer test-secret"}
        missing_answer = self.client.post("/v1/model/evaluate", headers=headers, json={
            "records": [{"question": "வணக்கம்"}]
        })
        too_many = self.client.post("/v1/model/evaluate", headers=headers, json={
            "records": [{"question": "Q", "expected_answer": "A"}] * 101
        })
        self.assertEqual(missing_answer.status_code, 422)
        self.assertEqual(too_many.status_code, 422)

    def test_qa_evaluation_requires_a_trained_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runtime_api, "OUTPUT", Path(tmp)):
            response = self.client.post(
                "/v1/model/evaluate",
                headers={"Authorization": "Bearer test-secret"},
                json={"records": [{"question": "வணக்கம்", "expected_answer": "வணக்கம்"}]},
            )
        self.assertEqual(response.status_code, 404)

    def test_training_http_route_blocks_unready_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "tamil_corpus.txt"
            trainer = root / "train_from_scratch.py"
            corpus.write_text("தமிழ் தரவு. " * 100, encoding="utf-8")
            trainer.write_text("# test trainer", encoding="utf-8")
            output = root / "output"
            with (
                patch.object(runtime_api, "CORPUS", corpus),
                patch.object(runtime_api, "TRAINER", trainer),
                patch.object(runtime_api, "OUTPUT", output),
                patch.object(runtime_api, "LOG_FILE", output / "runtime.log"),
                patch.object(runtime_api, "inspect_corpus", return_value={
                    "can_train": False, "errors": [], "warnings": ["Manifest file is missing."]
                }),
                patch.object(runtime_api, "_process", None),
                patch.object(runtime_api.subprocess, "Popen") as popen,
            ):
                response = self.client.post(
                    "/v1/training/start",
                    headers={"Authorization": "Bearer test-secret"},
                    json={"steps": 1},
                )
            self.assertEqual(response.status_code, 400)
            self.assertIn("data-readiness check", response.json()["detail"])
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
