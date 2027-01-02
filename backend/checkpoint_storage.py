"""Private S3-compatible storage for approved ARUL checkpoint ZIPs.

The bucket must be private. No public ACLs or public URLs are created here.
Credentials are read only from the runtime environment and never returned by API.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from urllib.parse import urlparse
from pathlib import Path
from typing import Any

REQUIRED_FILES = {"latest.pt", "tokenizer.json", "training.json", "manifest.json"}
MAX_ARCHIVE_BYTES = 350 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 1200 * 1024 * 1024
OBJECT_ID_RE = re.compile(r"^step-[0-9]{1,12}-[a-f0-9]{16}$")


def storage_configured() -> bool:
    required = (
        "ARUL_OBJECT_STORAGE_ENDPOINT",
        "ARUL_OBJECT_STORAGE_BUCKET",
        "ARUL_OBJECT_STORAGE_ACCESS_KEY_ID",
        "ARUL_OBJECT_STORAGE_SECRET_ACCESS_KEY",
    )
    if not all(os.environ.get(key, "").strip() for key in required):\n        return False\n    endpoint = urlparse(os.environ["ARUL_OBJECT_STORAGE_ENDPOINT"].strip())\n    return endpoint.scheme == "https" and bool(endpoint.netloc)\n

def validate_approved_archive(path: Path) -> dict[str, Any]:
    """Validate archive structure and SHA-256 values before accepting a model."""
    if not path.is_file() or path.stat().st_size <= 0 or path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("Checkpoint ZIP is missing, empty, or larger than 350 MB.")
    if not zipfile.is_zipfile(path):
        raise ValueError("Checkpoint upload is not a valid ZIP archive.")
    with zipfile.ZipFile(path) as archive:
        members: dict[str, zipfile.ZipInfo] = {}
        total = 0
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename.replace("\\", "/")).name
            if name not in REQUIRED_FILES or name in members:
                raise ValueError("Checkpoint ZIP contains an unexpected or duplicate file.")
            if info.flag_bits & 0x1:
                raise ValueError("Encrypted checkpoint ZIP entries are not supported.")
            total += info.file_size
            if total > MAX_UNCOMPRESSED_BYTES:
                raise ValueError("Checkpoint ZIP expands beyond the safe size limit.")
            members[name] = info
        if set(members) != REQUIRED_FILES:
            raise ValueError("Approved ZIP must contain latest.pt, tokenizer.json, training.json and manifest.json.")
        try:
            manifest = json.loads(archive.read(members["manifest.json"]).decode("utf-8"))
            training = json.loads(archive.read(members["training.json"]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError) as exc:
            raise ValueError("Checkpoint manifest or training metrics are invalid JSON.") from exc
        if manifest.get("project") != "ARUL AI" or manifest.get("status") != "approved_for_continuation":
            raise ValueError("Checkpoint is not marked as an approved ARUL continuation bundle.")
        step = manifest.get("step")
        if not isinstance(step, int) or step < 4900:
            raise ValueError("Approved checkpoint step must be at least 4900.")
        config = manifest.get("config")
        if not isinstance(config, dict) or any(config.get(k) != v for k, v in {
            "vocab_size": 1024, "seq_len": 256, "width": 256, "heads": 4, "layers": 6
        }.items()):
            raise ValueError("Checkpoint architecture does not match ARUL v17.")
        for filename, hash_key in (("latest.pt", "checkpoint_sha256"), ("tokenizer.json", "tokenizer_sha256")):
            digest = hashlib.sha256()
            with archive.open(members[filename]) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != manifest.get(hash_key):
                raise ValueError(f"{filename} SHA-256 does not match its manifest.")
        if int(training.get("step", -1)) != step:
            raise ValueError("Training metrics step does not match the approved manifest.")
        return {
            "step": step,
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "tokenizer_sha256": manifest["tokenizer_sha256"],
            "round": manifest.get("round"),
            "architecture": config,
        }


def _client():
    if not storage_configured():
        raise RuntimeError("Private object storage is not configured.")
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        raise RuntimeError("S3 storage support is not installed in this runtime.") from exc
    return boto3.client(
        "s3",
        endpoint_url=os.environ["ARUL_OBJECT_STORAGE_ENDPOINT"].strip(),
        aws_access_key_id=os.environ["ARUL_OBJECT_STORAGE_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["ARUL_OBJECT_STORAGE_SECRET_ACCESS_KEY"],
        region_name=os.environ.get("ARUL_OBJECT_STORAGE_REGION", "auto"),
        config=Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
    )


def upload_approved_checkpoint(path: Path, object_id: str, metadata: dict[str, Any]) -> None:
    if not OBJECT_ID_RE.fullmatch(object_id):
        raise ValueError("Invalid checkpoint object ID.")
    _client().upload_file(
        str(path),
        os.environ["ARUL_OBJECT_STORAGE_BUCKET"].strip(),
        f"approved/{object_id}.zip",
        ExtraArgs={
            "ContentType": "application/zip",
            "Metadata": {
                "project": "arul-ai",
                "step": str(metadata["step"]),
                "checkpoint-sha256": metadata["checkpoint_sha256"],
                "tokenizer-sha256": metadata["tokenizer_sha256"],
            },
        },
    )


def list_approved_checkpoints(limit: int = 20) -> list[dict[str, Any]]:
    response = _client().list_objects_v2(
        Bucket=os.environ["ARUL_OBJECT_STORAGE_BUCKET"].strip(),
        Prefix="approved/",
        MaxKeys=max(1, min(int(limit), 50)),
    )
    items = []
    for item in response.get("Contents", []):
        key = item.get("Key", "")
        object_id = Path(key).stem
        if not OBJECT_ID_RE.fullmatch(object_id):
            continue
        items.append({
            "object_id": object_id,
            "bytes": item.get("Size"),
            "last_modified": item.get("LastModified").isoformat() if item.get("LastModified") else None,
        })
    return sorted(items, key=lambda item: item["last_modified"] or "", reverse=True)[:limit]


def download_approved_checkpoint(object_id: str, destination: Path) -> None:
    if not OBJECT_ID_RE.fullmatch(object_id):
        raise ValueError("Invalid checkpoint object ID.")
    _client().download_file(
        os.environ["ARUL_OBJECT_STORAGE_BUCKET"].strip(),
        f"approved/{object_id}.zip",
        str(destination),
    )
