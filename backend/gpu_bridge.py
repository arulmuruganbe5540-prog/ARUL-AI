"""Small, bounded in-memory broker for an explicitly running Kaggle GPU worker.

Jobs are ephemeral by design: Render's free filesystem is not durable. The
browser token and worker token are separate credentials. No arbitrary code is
accepted; a job contains only a bounded text prompt and decoding settings.
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Any


class GPUJobBroker:
    def __init__(self, *, max_pending: int = 8, ttl_seconds: int = 180):
        self.max_pending = max_pending
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def _purge(self, now: float) -> None:
        expired = [
            key for key, job in self._jobs.items()
            if now - job["created_at"] > self.ttl_seconds
            or (job["status"] == "claimed" and now - job["claimed_at"] > self.ttl_seconds)
        ]
        for key in expired:
            del self._jobs[key]

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._purge(now)
            pending = sum(job["status"] in {"queued", "claimed"} for job in self._jobs.values())
            if pending >= self.max_pending:
                raise RuntimeError("GPU queue is full. Try again when the worker is available.")
            job_id = uuid.uuid4().hex
            self._jobs[job_id] = {
                "id": job_id, "status": "queued", "payload": dict(payload),
                "created_at": now, "claimed_at": None, "result": None,
            }
            return {"job_id": job_id, "status": "queued"}

    def claim(self) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._purge(now)
            for job in self._jobs.values():
                if job["status"] == "queued":
                    job["status"] = "claimed"
                    job["claimed_at"] = now
                    return {"job_id": job["id"], **job["payload"]}
        return None

    def complete(self, job_id: str, result: dict[str, Any]) -> bool:
        now = time.monotonic()
        with self._lock:
            self._purge(now)
            job = self._jobs.get(job_id)
            if not job or job["status"] != "claimed":
                return False
            job["status"] = "completed"
            job["result"] = dict(result)
            job["completed_at"] = now
            return True

    def fail(self, job_id: str, message: str) -> bool:
        now = time.monotonic()
        with self._lock:
            self._purge(now)
            job = self._jobs.get(job_id)
            if not job or job["status"] != "claimed":
                return False
            job["status"] = "failed"
            job["result"] = {"error": message[:500]}
            job["completed_at"] = now
            return True

    def status(self, job_id: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._purge(now)
            job = self._jobs.get(job_id)
            if not job:
                return None
            output = {"job_id": job["id"], "status": job["status"]}
            if job["status"] in {"completed", "failed"}:
                output["result"] = dict(job["result"] or {})
            return output
