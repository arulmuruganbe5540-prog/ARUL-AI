"""HTTP authorization and disabled-state tests for durable checkpoint storage."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import runtime_api


class CheckpointStorageHttpTests(unittest.TestCase):
    def setUp(self):
        self.runtime_patch = patch.object(runtime_api, "TOKEN", "runtime-test-token")
        self.worker_patch = patch.object(runtime_api, "GPU_WORKER_TOKEN", "worker-test-token")
        self.runtime_patch.start()
        self.worker_patch.start()
        self.client = TestClient(runtime_api.app)

    def tearDown(self):
        self.client.close()
        self.runtime_patch.stop()
        self.worker_patch.stop()

    def test_storage_status_requires_runtime_token(self):
        response = self.client.get("/v1/checkpoints/storage/status")
        self.assertEqual(response.status_code, 401)

    def test_storage_status_does_not_expose_credentials(self):
        with patch.object(runtime_api.checkpoint_storage, "storage_configured", return_value=False):
            response = self.client.get(
                "/v1/checkpoints/storage/status",
                headers={"Authorization":"Bearer runtime-test-token"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["configured"])
        self.assertNotIn("secret", response.text.lower())

    def test_checkpoint_upload_requires_worker_token(self):
        response = self.client.post(
            "/v1/checkpoints/approved",
            headers={"Authorization":"Bearer runtime-test-token"},
            files={"checkpoint_zip":("approved.zip", b"not a zip", "application/zip")},
        )
        self.assertEqual(response.status_code, 401)

    def test_checkpoint_upload_is_blocked_until_storage_configured(self):
        with patch.object(runtime_api.checkpoint_storage, "storage_configured", return_value=False):
            response = self.client.post(
                "/v1/checkpoints/approved",
                headers={"Authorization":"Bearer worker-test-token"},
                files={"checkpoint_zip":("approved.zip", b"not a zip", "application/zip")},
            )
        self.assertEqual(response.status_code, 503)

    def test_latest_checkpoint_download_requires_worker_token(self):
        response = self.client.get(
            "/v1/checkpoints/approved/latest",
            headers={"Authorization":"Bearer runtime-test-token"},
        )
        self.assertEqual(response.status_code, 401)

    def test_latest_checkpoint_download_returns_not_found_when_none_approved(self):
        with patch.object(runtime_api.checkpoint_storage, "storage_configured", return_value=True), \
             patch.object(runtime_api.checkpoint_storage, "list_approved_checkpoints", return_value=[]):
            response = self.client.get(
                "/v1/checkpoints/approved/latest",
                headers={"Authorization":"Bearer worker-test-token"},
            )
        self.assertEqual(response.status_code, 404)

    def test_checkpoint_listing_is_blocked_until_storage_configured(self):
        with patch.object(runtime_api.checkpoint_storage, "storage_configured", return_value=False):
            response = self.client.get(
                "/v1/checkpoints/approved",
                headers={"Authorization":"Bearer runtime-test-token"},
            )
        self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
