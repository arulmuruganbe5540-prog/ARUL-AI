"""HTTP tests for the authenticated Kaggle GPU queue."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import runtime_api
from backend.gpu_bridge import GPUJobBroker


class GPUBridgeHttpTests(unittest.TestCase):
    def setUp(self):
        self.user_token = patch.object(runtime_api, "TOKEN", "browser-secret")
        self.worker_token = patch.object(runtime_api, "GPU_WORKER_TOKEN", "worker-secret")
        self.broker = patch.object(runtime_api, "GPU_JOB_BROKER", GPUJobBroker(max_pending=2, ttl_seconds=180))
        self.user_token.start()
        self.worker_token.start()
        self.broker.start()
        self.client = TestClient(runtime_api.app)

    def tearDown(self):
        self.client.close()
        self.broker.stop()
        self.worker_token.stop()
        self.user_token.stop()

    def test_worker_cannot_use_browser_credential(self):
        response = self.client.get(
            "/v1/gpu/worker/next",
            headers={"Authorization": "Bearer browser-secret"},
        )
        self.assertEqual(response.status_code, 401)

    def test_browser_cannot_use_worker_credential(self):
        response = self.client.post(
            "/v1/gpu/jobs",
            headers={"Authorization": "Bearer worker-secret"},
            json={"prompt": "hello"},
        )
        self.assertEqual(response.status_code, 401)

    def test_end_to_end_queue_claim_and_result(self):
        browser = {"Authorization": "Bearer browser-secret"}
        worker = {"Authorization": "Bearer worker-secret"}
        created = self.client.post(
            "/v1/gpu/jobs", headers=browser,
            json={"prompt": "வணக்கம்", "max_new_tokens": 32},
        )
        self.assertEqual(created.status_code, 200)
        job_id = created.json()["job_id"]
        claimed = self.client.get("/v1/gpu/worker/next", headers=worker)
        self.assertEqual(claimed.status_code, 200)
        self.assertEqual(claimed.json()["job_id"], job_id)
        self.assertEqual(claimed.json()["prompt"], "வணக்கம்")
        completed = self.client.post(
            f"/v1/gpu/worker/jobs/{job_id}/result", headers=worker,
            json={"text": "வணக்கம்!", "device": "cuda", "model_family": "arul-v17"},
        )
        self.assertEqual(completed.status_code, 200)
        status = self.client.get(f"/v1/gpu/jobs/{job_id}", headers=browser)
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["status"], "completed")
        self.assertEqual(status.json()["result"]["text"], "வணக்கம்!")

    def test_no_worker_claim_returns_204(self):
        response = self.client.get(
            "/v1/gpu/worker/next",
            headers={"Authorization": "Bearer worker-secret"},
        )
        self.assertEqual(response.status_code, 204)

    def test_worker_not_configured_rejects_submissions(self):
        with patch.object(runtime_api, "GPU_WORKER_TOKEN", ""):
            response = self.client.post(
                "/v1/gpu/jobs",
                headers={"Authorization": "Bearer browser-secret"},
                json={"prompt": "test"},
            )
        self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
