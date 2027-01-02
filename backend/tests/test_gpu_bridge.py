"""Unit tests for the ephemeral Kaggle GPU job broker."""
import unittest
from unittest.mock import patch

from backend.gpu_bridge import GPUJobBroker


class GPUJobBrokerTests(unittest.TestCase):
    def test_submit_claim_and_complete(self):
        broker = GPUJobBroker()
        created = broker.submit({"prompt": "வணக்கம்", "max_new_tokens": 20})
        self.assertEqual(created["status"], "queued")
        job = broker.claim()
        self.assertEqual(job["job_id"], created["job_id"])
        self.assertEqual(job["prompt"], "வணக்கம்")
        self.assertEqual(broker.status(created["job_id"])["status"], "claimed")
        self.assertTrue(broker.complete(created["job_id"], {"text": "வணக்கம்"}))
        status = broker.status(created["job_id"])
        self.assertEqual(status["status"], "completed")
        self.assertEqual(status["result"]["text"], "வணக்கம்")

    def test_job_cannot_be_claimed_twice_or_completed_twice(self):
        broker = GPUJobBroker()
        job = broker.submit({"prompt": "test"})
        broker.claim()
        self.assertIsNone(broker.claim())
        self.assertTrue(broker.complete(job["job_id"], {"text": "ok"}))
        self.assertFalse(broker.complete(job["job_id"], {"text": "again"}))

    def test_queue_is_bounded(self):
        broker = GPUJobBroker(max_pending=1)
        broker.submit({"prompt": "one"})
        with self.assertRaisesRegex(RuntimeError, "queue is full"):
            broker.submit({"prompt": "two"})

    def test_expired_jobs_are_removed(self):
        broker = GPUJobBroker(ttl_seconds=1)
        with patch("backend.gpu_bridge.time.monotonic", return_value=10):
            job = broker.submit({"prompt": "old"})
        with patch("backend.gpu_bridge.time.monotonic", return_value=12):
            self.assertIsNone(broker.status(job["job_id"]))


if __name__ == "__main__":
    unittest.main()
