"""Validation tests for private approved-checkpoint object storage."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from backend import checkpoint_storage


class CheckpointStorageTests(unittest.TestCase):
    def make_archive(self, root: Path, *, approved=True, valid_hash=True, step=5000, layers=6):
        checkpoint = b"ARUL v17 checkpoint bytes"
        tokenizer = b'{"vocab_size":1024}'
        config = {"vocab_size":1024,"seq_len":256,"width":256,"heads":4,"layers":layers,"dropout":0.1}
        manifest = {
            "project":"ARUL AI",
            "status":"approved_for_continuation" if approved else "candidate",
            "step":step,
            "round":2,
            "config":config,
            "checkpoint_sha256":hashlib.sha256(checkpoint).hexdigest() if valid_hash else "0"*64,
            "tokenizer_sha256":hashlib.sha256(tokenizer).hexdigest(),
        }
        path = root / "approved.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("latest.pt", checkpoint)
            archive.writestr("tokenizer.json", tokenizer)
            archive.writestr("training.json", json.dumps({"step":step}))
            archive.writestr("manifest.json", json.dumps(manifest))
        return path

    def test_accepts_valid_approved_v17_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            metadata = checkpoint_storage.validate_approved_archive(self.make_archive(Path(tmp)))
        self.assertEqual(metadata["step"], 5000)
        self.assertEqual(metadata["round"], 2)
        self.assertEqual(metadata["architecture"]["layers"], 6)

    def test_rejects_unapproved_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_archive(Path(tmp), approved=False)
            with self.assertRaisesRegex(ValueError, "not marked as an approved"):
                checkpoint_storage.validate_approved_archive(path)

    def test_rejects_checkpoint_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_archive(Path(tmp), valid_hash=False)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                checkpoint_storage.validate_approved_archive(path)

    def test_rejects_old_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_archive(Path(tmp), step=4899)
            with self.assertRaisesRegex(ValueError, "at least 4900"):
                checkpoint_storage.validate_approved_archive(path)

    def test_rejects_wrong_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_archive(Path(tmp))
            with zipfile.ZipFile(path, "a") as archive:
                manifest = json.loads(archive.read("manifest.json"))
                manifest["config"]["layers"] = 4
                archive.writestr("manifest.json", json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "architecture"):
                checkpoint_storage.validate_approved_archive(path)

    def test_storage_requires_all_private_environment_values(self):
        keys = (
            "ARUL_OBJECT_STORAGE_ENDPOINT",
            "ARUL_OBJECT_STORAGE_BUCKET",
            "ARUL_OBJECT_STORAGE_ACCESS_KEY_ID",
            "ARUL_OBJECT_STORAGE_SECRET_ACCESS_KEY",
        )
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(checkpoint_storage.storage_configured())
        with patch.dict("os.environ", {key:"test" for key in keys}, clear=True):
            self.assertTrue(checkpoint_storage.storage_configured())


if __name__ == "__main__":
    unittest.main()
