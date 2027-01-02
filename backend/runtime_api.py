"""Private local control API for the ARUL-owned training script.

This API never accepts or executes arbitrary user-supplied Python. It can only
launch backend/train_from_scratch.py with validated numeric parameters and the
fixed data/tamil_corpus.txt input. Bind to localhost; do not expose publicly.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.data_quality import inspect_corpus
import hashlib
import hmac
import json

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "backend" / "train_from_scratch.py"
CORPUS = ROOT / "data" / "tamil_corpus.txt"
OUTPUT = ROOT / "models" / "arul-tiny-v2"
TOKEN = os.environ.get("ARUL_RUNTIME_TOKEN", "")

app = FastAPI(title="ARUL Private Training Runtime", version="0.2.0")
_allowed_origins = [item.strip() for item in os.environ.get("ARUL_ALLOWED_ORIGINS", "").split(",") if item.strip()]
if _allowed_origins:
    app.add_middleware(CORSMiddleware, allow_origins=_allowed_origins, allow_credentials=False, allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Authorization", "Content-Type"])
_lock = threading.Lock()
_process: Optional[subprocess.Popen] = None
_last_output = ""
_last_error = ""
LOG_FILE = OUTPUT / "runtime.log"


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=100, ge=1, le=256)
    temperature: float = Field(default=0.7, gt=0.05, le=2.0)
    top_k: int = Field(default=40, ge=0, le=200)


class QARecord(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    expected_answer: str = Field(min_length=1, max_length=2000)


class QAEvaluationRequest(BaseModel):
    records: List[QARecord] = Field(min_items=1, max_items=100)
    max_new_tokens: int = Field(default=96, ge=1, le=256)


class TrainingRequest(BaseModel):
    steps: int = Field(default=100, ge=1, le=5000)
    batch_size: int = Field(default=4, ge=1, le=32)
    seq_len: int = Field(default=64, ge=16, le=256)
    save_every: int = Field(default=25, ge=1, le=500)
    learning_rate: float = Field(default=0.0003, gt=0, le=0.01)
    tokenizer_vocab_size: int = Field(default=512, ge=256, le=4096)
    eval_batches: int = Field(default=10, ge=1, le=100)
    validation_fraction: float = Field(default=0.1, ge=0.05, le=0.3)


def _torch_runtime():
    """Load PyTorch only when a model/compute endpoint needs it."""
    try:
        import torch
        return torch
    except ImportError:
        return None


def _read_metrics():
    metrics_path = OUTPUT / "training.json"
    if not metrics_path.is_file():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _validate_runtime_test_records(records: list[QARecord], training_corpus: Path = CORPUS) -> None:
    """Reject duplicate or training-overlapping questions before reporting QA scores."""
    from backend.qa_metrics import normalize

    if not training_corpus.is_file():
        raise ValueError("Training corpus is missing; cannot verify held-out test separation.")
    try:
        training_text = training_corpus.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Training corpus must be UTF-8 for held-out test checks.") from exc
    training_questions = re.findall(
        r"<\|user\|>\s*(.*?)\s*<\|assistant\|>",
        training_text,
        flags=re.DOTALL,
    )
    if not training_questions:
        raise ValueError("Training corpus has no ARUL Q&A records; cannot verify held-out test separation.")
    test_questions = [normalize(record.question) for record in records]
    if any(not question for question in test_questions):
        raise ValueError("Test questions must contain readable text after normalization.")
    if len(set(test_questions)) != len(test_questions):
        raise ValueError("Test set contains duplicate questions after normalization.")
    training_keys = {normalize(question) for question in training_questions}
    overlap = set(test_questions) & training_keys
    if overlap:
        raise ValueError("Test set leakage detected: " + str(len(overlap)) + " question(s) also appear in training data.")
    for index, record in enumerate(records, 1):
        if any(marker in record.question or marker in record.expected_answer for marker in ("<|user|>", "<|assistant|>")):
            raise ValueError("Test record " + str(index) + " contains a reserved ARUL role marker.")


def require_token(authorization: Optional[str]) -> None:
    if not TOKEN:
        raise HTTPException(status_code=503, detail="Set ARUL_RUNTIME_TOKEN before using control endpoints.")
    expected = ("Bearer " + TOKEN).encode("utf-8")
    supplied = authorization.encode("utf-8") if isinstance(authorization, str) else b""
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid runtime token.")


@app.get("/health")
def health():
    return {"service": "arul-private-training-runtime", "status": "ready", "arbitrary_code_execution": False}


@app.get("/v1/training/status")
def training_status(authorization: Optional[str] = Header(default=None)):
    require_token(authorization)
    running = _process is not None and _process.poll() is None
    torch = _torch_runtime()
    compute = (
        {"device": "cuda" if torch.cuda.is_available() else "cpu",
         "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        if torch is not None else
        {"device": "unavailable", "gpu_name": None,
         "detail": "PyTorch is not installed in this runtime."}
    )
    return {
        "running": running,
        "pid": _process.pid if running and _process else None,
        "return_code": None if running or _process is None else _process.returncode,
        "recent_output": LOG_FILE.read_text(encoding="utf-8", errors="replace")[-6000:] if LOG_FILE.is_file() else _last_output[-6000:],
        "recent_error": _last_error[-2000:],
        "corpus_present": CORPUS.is_file(),
        "checkpoint_present": (OUTPUT / "latest.pt").is_file(),
        "training_metrics": _read_metrics(),
        "compute": compute,
    }


@app.get("/v1/data/quality")
def data_quality_report(authorization: Optional[str] = Header(default=None)):
    """Return a read-only quality report for the fixed local training corpus."""
    require_token(authorization)
    return inspect_corpus(CORPUS, ROOT / "data" / "manifest.json")


@app.post("/v1/training/start")
def start_training(request: TrainingRequest, authorization: Optional[str] = Header(default=None)):
    global _process, _last_output, _last_error
    require_token(authorization)
    with _lock:
        if _process is not None and _process.poll() is None:
            raise HTTPException(status_code=409, detail="A training run is already active.")
        if not TRAINER.is_file():
            raise HTTPException(status_code=500, detail="ARUL training script is missing.")
        if not CORPUS.is_file():
            raise HTTPException(status_code=400, detail="Add a rights-cleared UTF-8 corpus at data/tamil_corpus.txt first.")
        if CORPUS.stat().st_size < 256:
            raise HTTPException(status_code=400, detail="Corpus is too small; add more permitted training text.")
        quality_report = inspect_corpus(CORPUS, ROOT / "data" / "manifest.json")
        if not quality_report.get("can_train", False):
            reasons = quality_report.get("errors", []) + quality_report.get("warnings", [])
            summary = "; ".join(reasons[:4]) or "Data readiness checks did not pass."
            raise HTTPException(
                status_code=400,
                detail="Training blocked by the data-readiness check: " + summary
                + " Review the Training Data Quality Manager before retrying.",
            )
        command = [
            sys.executable, str(TRAINER),
            "--data", str(CORPUS),
            "--out", str(OUTPUT),
            "--steps", str(request.steps),
            "--batch-size", str(request.batch_size),
            "--seq-len", str(request.seq_len),
            "--save-every", str(request.save_every),
            "--lr", str(request.learning_rate),
            "--tokenizer-vocab-size", str(request.tokenizer_vocab_size),
            "--eval-batches", str(request.eval_batches),
            "--validation-fraction", str(request.validation_fraction),
        ]
        try:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            with LOG_FILE.open("w", encoding="utf-8") as log_handle:
                _process = subprocess.Popen(
                    command, cwd=ROOT, stdout=log_handle, stderr=subprocess.STDOUT,
                    text=True, shell=False,
                )
            _last_output = f"Started ARUL trainer (pid={_process.pid})."
            _last_error = ""
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not start trainer: {exc}") from exc
        return {"started": True, "pid": _process.pid, "message": "ARUL-owned training script started."}


@app.post("/v1/training/stop")
def stop_training(authorization: Optional[str] = Header(default=None)):
    global _process
    require_token(authorization)
    with _lock:
        if _process is None or _process.poll() is not None:
            return {"stopped": False, "message": "No active training run."}
        _process.terminate()
        try:
            _process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _process.kill()
            _process.wait(timeout=5)
        return {"stopped": True, "return_code": _process.returncode}


@app.get("/v1/training/versions")
def training_versions(authorization: Optional[str] = Header(default=None)):
    """List checkpoint metadata without exposing checkpoint bytes."""
    require_token(authorization)
    versions = []
    if OUTPUT.is_dir():
        best = OUTPUT / "best.pt"
        if best.is_file():
            stat = best.stat()
            versions.append({"name": best.name, "size_bytes": stat.st_size, "modified_at": stat.st_mtime})
        for path in sorted(OUTPUT.glob("step-*.pt"), reverse=True):
            stat = path.stat()
            versions.append({"name": path.name, "size_bytes": stat.st_size, "modified_at": stat.st_mtime})
        latest = OUTPUT / "latest.pt"
        if latest.is_file():
            stat = latest.stat()
            versions.insert(0, {"name": "latest.pt", "size_bytes": stat.st_size, "modified_at": stat.st_mtime})
    return {"versions": versions, "count": len(versions)}



@app.post("/v1/model/generate")
def model_generate(request: GenerateRequest, authorization: Optional[str] = Header(default=None)):
    """Generate a sample using only the locally trained ARUL checkpoint."""
    require_token(authorization)
    best_checkpoint = OUTPUT / "best.pt"
    checkpoint = best_checkpoint if best_checkpoint.is_file() else OUTPUT / "latest.pt"
    tokenizer_path = OUTPUT / "tokenizer.json"
    if not checkpoint.is_file() or not tokenizer_path.is_file():
        raise HTTPException(status_code=404, detail="ARUL v2 checkpoint/tokenizer not found. Train the model first.")
    torch = _torch_runtime()
    if torch is None:
        raise HTTPException(status_code=503, detail="PyTorch is not installed in this runtime.")
    from backend.generate import generate, load_checkpoint
    from backend.tokenizer import ARULTokenizer
    from backend.train_from_scratch import TinyARULTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        state = load_checkpoint(checkpoint, device)
        config = state.get("config")
        expected_hash = state.get("tokenizer_sha256")
        actual_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        if not isinstance(config, dict) or expected_hash != actual_hash:
            raise ValueError("Checkpoint and tokenizer fingerprint do not match.")
        tokenizer = ARULTokenizer.load(tokenizer_path)
        model = TinyARULTransformer(**config).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        answer = generate(
            model, tokenizer, request.prompt, request.max_new_tokens,
            request.temperature, request.top_k, device
        )
        return {
            "text": answer,
            "device": device,
            "checkpoint": checkpoint.name,
            "step": state.get("step"),
            "validation_loss": state.get("validation_loss"),
        }
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"ARUL model test failed: {exc}") from exc


@app.post("/v1/model/evaluate")
def model_evaluate(request: QAEvaluationRequest, authorization: Optional[str] = Header(default=None)):
    """Evaluate the local ARUL checkpoint against a small held-out Q&A set."""
    require_token(authorization)
    best_checkpoint = OUTPUT / "best.pt"
    checkpoint = best_checkpoint if best_checkpoint.is_file() else OUTPUT / "latest.pt"
    tokenizer_path = OUTPUT / "tokenizer.json"
    if not checkpoint.is_file() or not tokenizer_path.is_file():
        raise HTTPException(status_code=404, detail="ARUL checkpoint/tokenizer not found. Train the model first.")
    try:
        _validate_runtime_test_records(request.records)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    torch = _torch_runtime()
    if torch is None:
        raise HTTPException(status_code=503, detail="PyTorch is not installed in this runtime.")
    from backend.evaluate import load_checkpoint
    from backend.qa_evaluate import greedy_generate
    from backend.qa_metrics import normalize, token_f1
    from backend.tokenizer import ARULTokenizer
    from backend.train_from_scratch import TinyARULTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        state = load_checkpoint(checkpoint, device)
        config = state.get("config")
        tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        if not isinstance(config, dict) or state.get("tokenizer_sha256") != tokenizer_hash:
            raise ValueError("Checkpoint and tokenizer fingerprint do not match.")
        tokenizer = ARULTokenizer.load(tokenizer_path)
        if tokenizer.vocab_size != int(config["vocab_size"]):
            raise ValueError("Tokenizer vocabulary size does not match checkpoint.")
        model = TinyARULTransformer(**config).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        results = []
        for index, record in enumerate(request.records, 1):
            prediction = greedy_generate(model, tokenizer, record.question, request.max_new_tokens, device)
            expected = record.expected_answer
            results.append({
                "case": index, "question": record.question,
                "expected_answer": expected, "prediction": prediction,
                "exact_match": normalize(prediction) == normalize(expected),
                "token_f1": round(token_f1(prediction, expected), 4),
            })
        record_dicts = [r.model_dump() if hasattr(r, "model_dump") else r.dict() for r in request.records]
        test_bytes = json.dumps(record_dicts, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return {
            "project": "ARUL AI", "checkpoint": checkpoint.name,
            "checkpoint_step": state.get("step"),
            "test_file_sha256": hashlib.sha256(test_bytes).hexdigest(),
            "tokenizer_sha256": tokenizer_hash, "device": device,
            "cases": len(results),
            "exact_match_rate": round(sum(x["exact_match"] for x in results) / len(results), 4),
            "mean_token_f1": round(sum(x["token_f1"] for x in results) / len(results), 4),
            "decoding": "greedy deterministic",
            "limitations": [
                "Token F1 is lexical overlap, not semantic correctness.",
                "Metrics do not establish factual accuracy or general conversational ability.",
                "Keep evaluation questions separate from training data."
            ],
            "results": results,
        }
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"ARUL Q&A evaluation failed: {exc}") from exc
