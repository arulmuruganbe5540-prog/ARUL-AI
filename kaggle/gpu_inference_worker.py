"""Run this manually inside a private Kaggle GPU notebook to serve ARUL text jobs.

Required Kaggle Secret: ARUL_GPU_WORKER_TOKEN.
Required Kaggle Input: one private ARUL v17 ZIP containing latest.pt and tokenizer.json.
This worker does not start training and never executes prompt-supplied code.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import requests
import torch

RUNTIME_URL = "https://arul-ai-runtime.onrender.com"
POLL_SECONDS = 2
MAX_SESSION_SECONDS = 45 * 60
MODEL_ARCHIVE_NAMES = {"arul_v17_chat.zip", "arul_v17.zip", "arul-v17.zip", "arul_model.zip"}


def get_worker_token() -> str:
    try:
        from kaggle_secrets import UserSecretsClient
        value = UserSecretsClient().get_secret("ARUL_GPU_WORKER_TOKEN")
    except Exception as exc:
        raise RuntimeError(
            "Kaggle Secret ARUL_GPU_WORKER_TOKEN is missing or unavailable. "
            "Add it in the private notebook's Add-ons / Secrets settings."
        ) from exc
    if not value or len(value) < 24:
        raise RuntimeError("Worker token is empty or too short.")
    return value


def find_model_archive() -> Path:
    root = Path("/kaggle/input")
    matches = [p for p in root.rglob("*.zip") if p.name.lower() in MODEL_ARCHIVE_NAMES]
    if len(matches) != 1:
        raise RuntimeError(
            "Attach exactly one private ARUL v17 ZIP to Kaggle Input; "
            f"found {len(matches)} matching archives."
        )
    return matches[0]


def load_arul_model(repo: Path, device: str):
    sys.path.insert(0, str(repo / "backend"))
    from generate import generate, load_checkpoint
    from tokenizer import ARULTokenizer
    from train_from_scratch import TinyARULTransformer

    archive_path = find_model_archive()
    work = Path(tempfile.mkdtemp(prefix="arul-v17-worker-"))
    with zipfile.ZipFile(archive_path) as archive:
        wanted = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            base = Path(info.filename.replace("\\", "/")).name
            if base in {"latest.pt", "tokenizer.json"}:
                if base in wanted:
                    raise RuntimeError(f"Duplicate {base} in the v17 ZIP.")
                wanted[base] = info
        if set(wanted) != {"latest.pt", "tokenizer.json"}:
            raise RuntimeError("The v17 ZIP must contain latest.pt and tokenizer.json.")
        for name, info in wanted.items():
            if info.file_size > (1024 * 1024 * 1024):
                raise RuntimeError(f"{name} is too large.")
            with archive.open(info) as src, (work / name).open("wb") as dst:
                while True:
                    block = src.read(1024 * 1024)
                    if not block:
                        break
                    dst.write(block)

    checkpoint = work / "latest.pt"
    tokenizer_path = work / "tokenizer.json"
    state = load_checkpoint(checkpoint, device)
    config = state.get("config")
    digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if not isinstance(config, dict) or state.get("tokenizer_sha256") != digest:
        raise RuntimeError("Checkpoint/tokenizer fingerprint mismatch.")
    tokenizer = ARULTokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != int(config["vocab_size"]):
        raise RuntimeError("Tokenizer vocabulary does not match checkpoint.")
    model = TinyARULTransformer(**config).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return generate, model, tokenizer, state, work


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is not active. Select a GPU accelerator before starting this worker.")
    token = get_worker_token()
    headers = {"Authorization": "Bearer " + token}
    response = requests.get(RUNTIME_URL + "/health", timeout=20)
    response.raise_for_status()
    # The repository is cloned by the Kaggle training notebook into this fixed path.
    repo = Path("/kaggle/working/ARUL-AI")
    if not (repo / "backend" / "generate.py").is_file():
        raise RuntimeError("ARUL project source is missing. Run the repository setup cell first.")
    generate, model, tokenizer, state, temp_dir = load_arul_model(repo, "cuda")
    print("ARUL GPU worker ready:", torch.cuda.get_device_name(0))
    print("Checkpoint step:", state.get("step"), "| v17 source loaded | training is not running")
    print("Worker runs for at most 45 minutes. Stop the cell to disconnect.")

    session_start = time.monotonic()
    while time.monotonic() - session_start < MAX_SESSION_SECONDS:
        try:
            job_response = requests.get(
                RUNTIME_URL + "/v1/gpu/worker/next",
                headers=headers, timeout=20,
            )
            if job_response.status_code == 204:
                time.sleep(POLL_SECONDS)
                continue
            job_response.raise_for_status()
            job = job_response.json()
            job_id = job["job_id"]
            try:
                text = generate(
                    model, tokenizer, job["prompt"],
                    int(job["max_new_tokens"]), float(job["temperature"]),
                    int(job["top_k"]), "cuda",
                )
                result = {
                    "text": text, "device": "cuda", "model_family": "arul-v17",
                    "checkpoint_step": int(state.get("step") or 0),
                }
            except Exception as exc:
                result = {"error": (type(exc).__name__ + ": " + str(exc))[:500]}
            submitted = requests.post(
                RUNTIME_URL + "/v1/gpu/worker/jobs/" + job_id + "/result",
                headers=headers, json=result, timeout=30,
            )
            submitted.raise_for_status()
            print("Completed job:", job_id, "|", "error" if "error" in result else "ok")
        except requests.RequestException as exc:
            print("Runtime connection error:", str(exc)[:300])
            time.sleep(5)
    print("Worker session limit reached. It is now offline.")


if __name__ == "__main__":
    main()
