"""Authenticated control API for the ARUL-owned training and fine-tuning runtime.

The API never executes arbitrary uploaded Python. It launches only fixed ARUL
training scripts with validated numeric parameters and fixed storage paths.
Expose it only behind HTTPS with a strong bearer token and restricted CORS.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional, List, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.data_quality import inspect_corpus
import hashlib
import hmac
import json
import tempfile
import zipfile
from fastapi import UploadFile, File

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("ARUL_DATA_DIR", str(ROOT / "data"))).resolve()
MODEL_DIR = Path(os.environ.get("ARUL_MODEL_DIR", str(ROOT / "models"))).resolve()
TRAINER = ROOT / "backend" / "train_from_scratch.py"
CORPUS = DATA_DIR / "tamil_corpus.txt"
OUTPUT = MODEL_DIR / "arul-tiny-v2"
V17_INPUT = DATA_DIR / "v17-source"
V17_CHECKPOINT = V17_INPUT / "latest.pt"
V17_TOKENIZER = V17_INPUT / "tokenizer.json"
V17_CORPUS = DATA_DIR / "v17-finetune.txt"
V17_OUTPUT = MODEL_DIR / "arul-v17-finetuned"
V17_TRAINER = ROOT / "backend" / "finetune_checkpoint.py"
V17_LOG_FILE = V17_OUTPUT / "runtime.log"
TOKEN = os.environ.get("ARUL_RUNTIME_TOKEN", "")

app = FastAPI(title="ARUL Private Training Runtime", version="0.3.0")
_allowed_origins = [item.strip() for item in os.environ.get("ARUL_ALLOWED_ORIGINS", "").split(",") if item.strip()]
if _allowed_origins:
    app.add_middleware(CORSMiddleware, allow_origins=_allowed_origins, allow_credentials=False, allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Authorization", "Content-Type"])
_lock = threading.Lock()
_process: Optional[subprocess.Popen] = None
_last_output = ""
_last_error = ""
_active_mode = "idle"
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


class CapabilityRecord(BaseModel):
    task_type: Literal["text", "math", "code", "image", "video"]
    language: Optional[Literal["ta", "en"]] = None
    question: str = Field(min_length=1, max_length=1000)
    expected_answer: str = Field(min_length=1, max_length=4000)
    tolerance: str = Field(default="0", max_length=40)


class CapabilityEvaluationRequest(BaseModel):
    records: List[CapabilityRecord] = Field(min_items=1, max_items=100)
    max_new_tokens: int = Field(default=128, ge=1, le=256)


class TrainingRequest(BaseModel):
    steps: int = Field(default=100, ge=1, le=5000)
    batch_size: int = Field(default=4, ge=1, le=32)
    seq_len: int = Field(default=64, ge=16, le=256)
    save_every: int = Field(default=25, ge=1, le=500)
    learning_rate: float = Field(default=0.0003, gt=0, le=0.01)
    tokenizer_vocab_size: int = Field(default=512, ge=256, le=4096)
    eval_batches: int = Field(default=10, ge=1, le=100)
    validation_fraction: float = Field(default=0.1, ge=0.05, le=0.3)


class FineTuneRequest(BaseModel):
    steps: int = Field(default=500, ge=1, le=5000)
    batch_size: int = Field(default=4, ge=1, le=32)
    save_every: int = Field(default=50, ge=1, le=500)
    learning_rate: float = Field(default=0.00001, gt=0, le=0.001)
    validation_fraction: float = Field(default=0.1, ge=0.05, le=0.3)
    eval_batches: int = Field(default=10, ge=1, le=100)


def _torch_runtime():
    """Load PyTorch only when a model/compute endpoint needs it."""
    try:
        import torch
        return torch
    except ImportError:
        return None


def _read_metrics_from(directory: Path):
    metrics_path = directory / "training.json"
    if not metrics_path.is_file():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_metrics():
    return _read_metrics_from(OUTPUT)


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
        # QA leakage checks require extractable training questions; plain prose
        # cannot establish whether a held-out question appeared in training.
        raise ValueError(
            "Training corpus is not role-tagged Q&A; cannot verify held-out test separation."
        )
    test_questions = [normalize(record.question) for record in records]
    if any(not question for question in test_questions):
        raise ValueError("Test questions must contain readable text after normalization.")
    if len(set(test_questions)) != len(test_questions):
        raise ValueError("Test set contains duplicate questions after normalization.")
    training_keys = [normalize(question) for question in training_questions]
    overlap = [question for question in test_questions if any(question == key or question in key for key in training_keys)]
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
    active_log = V17_LOG_FILE if _active_mode == "v17_finetune" else LOG_FILE
    return {
        "running": running,
        "active_mode": _active_mode,
        "v17_source_ready": all(path.is_file() for path in (V17_CHECKPOINT, V17_TOKENIZER, V17_CORPUS)),
        "v17_training_metrics": _read_metrics_from(V17_OUTPUT),
        "pid": _process.pid if running and _process else None,
        "return_code": None if running or _process is None else _process.returncode,
        "recent_output": active_log.read_text(encoding="utf-8", errors="replace")[-6000:] if active_log.is_file() else _last_output[-6000:],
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
    return inspect_corpus(CORPUS, DATA_DIR / "manifest.json")


@app.post("/v1/training/start")
def start_training(request: TrainingRequest, authorization: Optional[str] = Header(default=None)):
    global _process, _last_output, _last_error, _active_mode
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
            _active_mode = "scratch"
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not start trainer: {exc}") from exc
        return {"started": True, "pid": _process.pid, "message": "ARUL-owned training script started."}


@app.post("/v1/training/v17/upload")
async def upload_v17_training_inputs(
    model_zip: UploadFile = File(...),
    corpus_file: UploadFile = File(...),
    authorization: Optional[str] = Header(default=None),
):
    """Upload the user's own v17 checkpoint bundle and reviewed UTF-8 fine-tuning corpus."""
    require_token(authorization)
    if _process is not None and _process.poll() is None:
        raise HTTPException(status_code=409, detail="Stop the active training run before replacing v17 inputs.")
    if not model_zip.filename or not model_zip.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Upload the ARUL v17 ZIP containing latest.pt and tokenizer.json.")
    V17_INPUT.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="arul-v17-upload-", dir=str(V17_INPUT.parent)))
    try:
        zip_path = staging / "model.zip"
        size = 0
        with zip_path.open("wb") as out:
            while True:
                chunk = await model_zip.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > 300 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Model ZIP exceeds the 300 MB upload limit.")
                out.write(chunk)
        if not zipfile.is_zipfile(zip_path):
            raise HTTPException(status_code=400, detail="The model upload is not a valid ZIP archive.")
        try:
            archive_context = zipfile.ZipFile(zip_path)
        except zipfile.BadZipFile as exc:
            raise HTTPException(status_code=400, detail="The model ZIP is damaged or invalid.") from exc
        with archive_context as archive:
            candidates = {}
            total_uncompressed = 0
            for info in archive.infolist():
                if info.is_dir():
                    continue
                base = Path(info.filename.replace("\\", "/")).name
                if base in {"latest.pt", "tokenizer.json"}:
                    if base in candidates:
                        raise HTTPException(status_code=400, detail=f"ZIP contains duplicate {base} entries.")
                    total_uncompressed += info.file_size
                    candidates[base] = info
            if set(candidates) != {"latest.pt", "tokenizer.json"}:
                raise HTTPException(status_code=400, detail="ZIP must contain exactly one latest.pt and one tokenizer.json.")
            if total_uncompressed > 1024 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Uncompressed model files exceed the 1 GB limit.")
            for name, info in candidates.items():
                with archive.open(info) as src, (staging / name).open("wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
        corpus_tmp = staging / "v17-finetune.txt"
        corpus_size = 0
        with corpus_tmp.open("wb") as out:
            while True:
                chunk = await corpus_file.read(1024 * 1024)
                if not chunk:
                    break
                corpus_size += len(chunk)
                if corpus_size > 100 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Training corpus exceeds the 100 MB upload limit.")
                out.write(chunk)
        try:
            corpus_text = corpus_tmp.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="Training corpus must be UTF-8.") from exc
        if len(corpus_text.strip()) < 500 or len([p for p in corpus_text.split("\n\n") if p.strip()]) < 5:
            raise HTTPException(status_code=400, detail="Corpus needs at least 500 non-whitespace characters and 5 separate paragraphs.")
        # Verify tokenizer JSON structure without loading untrusted PyTorch pickle data.
        try:
            tokenizer_data = json.loads((staging / "tokenizer.json").read_text(encoding="utf-8"))
            if not isinstance(tokenizer_data, dict):
                raise ValueError("Tokenizer JSON must be an object.")
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="tokenizer.json is invalid.") from exc
        V17_INPUT.mkdir(parents=True, exist_ok=True)
        V17_CORPUS.parent.mkdir(parents=True, exist_ok=True)
        for name in ("latest.pt", "tokenizer.json"):
            os.replace(staging / name, V17_INPUT / name)
        os.replace(corpus_tmp, V17_CORPUS)
        return {"uploaded": True, "checkpoint_bytes": (V17_CHECKPOINT.stat().st_size), "tokenizer_bytes": V17_TOKENIZER.stat().st_size, "corpus_bytes": V17_CORPUS.stat().st_size, "source_files": ["latest.pt", "tokenizer.json", "v17-finetune.txt"]}
    finally:
        shutil.rmtree(staging, ignore_errors=True)


@app.post("/v1/training/v17/start")
def start_v17_finetuning(request: FineTuneRequest, authorization: Optional[str] = Header(default=None)):
    global _process, _last_output, _last_error, _active_mode
    require_token(authorization)
    with _lock:
        if _process is not None and _process.poll() is None:
            raise HTTPException(status_code=409, detail="A training run is already active.")
        missing = [str(path.name) for path in (V17_TRAINER, V17_CHECKPOINT, V17_TOKENIZER, V17_CORPUS) if not path.is_file()]
        if missing:
            raise HTTPException(status_code=400, detail="Upload v17 model ZIP and training corpus first. Missing: " + ", ".join(missing))
        command = [
            sys.executable, str(V17_TRAINER),
            "--checkpoint", str(V17_CHECKPOINT), "--tokenizer", str(V17_TOKENIZER),
            "--data", str(V17_CORPUS), "--out", str(V17_OUTPUT),
            "--steps", str(request.steps), "--batch-size", str(request.batch_size),
            "--save-every", str(request.save_every), "--learning-rate", str(request.learning_rate),
            "--validation-fraction", str(request.validation_fraction), "--eval-batches", str(request.eval_batches),
        ]
        try:
            V17_OUTPUT.mkdir(parents=True, exist_ok=True)
            with V17_LOG_FILE.open("w", encoding="utf-8") as log_handle:
                _process = subprocess.Popen(command, cwd=ROOT, stdout=log_handle, stderr=subprocess.STDOUT, text=True, shell=False)
            _last_output = f"Started ARUL v17 fine-tuning (pid={_process.pid})."
            _last_error = ""
            _active_mode = "v17_finetune"
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not start v17 fine-tuning: {exc}") from exc
        return {"started": True, "mode": "v17_finetune", "pid": _process.pid, "message": "ARUL v17 fine-tuning started; original checkpoint remains read-only."}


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
    """List v17 and scratch checkpoints without exposing checkpoint bytes."""
    require_token(authorization)
    versions = []
    for directory, prefix in ((V17_OUTPUT, "v17-"), (OUTPUT, "scratch-")):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.pt"), reverse=True):
            stat = path.stat()
            versions.append({
                "name": prefix + path.name,
                "size_bytes": stat.st_size,
                "modified_at": stat.st_mtime,
            })
    return {"versions": versions, "count": len(versions)}


@app.post("/v1/model/generate")
def model_generate(request: GenerateRequest, authorization: Optional[str] = Header(default=None)):
    """Generate with the newest fine-tuned v17 model, falling back to ARUL scratch v2."""
    require_token(authorization)
    v17_best = V17_OUTPUT / "best.pt"
    v17_latest = V17_OUTPUT / "latest.pt"
    if v17_best.is_file() or v17_latest.is_file():
        checkpoint = v17_best if v17_best.is_file() else v17_latest
        tokenizer_path = V17_OUTPUT / "tokenizer.json"
        model_family = "arul-v17-finetuned"
    else:
        best_checkpoint = OUTPUT / "best.pt"
        checkpoint = best_checkpoint if best_checkpoint.is_file() else OUTPUT / "latest.pt"
        tokenizer_path = OUTPUT / "tokenizer.json"
        model_family = "arul-scratch-v2"
    if not checkpoint.is_file() or not tokenizer_path.is_file():
        raise HTTPException(status_code=404, detail="No trained ARUL checkpoint/tokenizer is available yet.")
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
        actual_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        expected_hash = state.get("tokenizer_sha256")
        if not isinstance(config, dict) or expected_hash != actual_hash:
            raise ValueError("Checkpoint and tokenizer fingerprint do not match.")
        tokenizer = ARULTokenizer.load(tokenizer_path)
        if tokenizer.vocab_size != int(config["vocab_size"]):
            raise ValueError("Tokenizer vocabulary size does not match checkpoint.")
        model = TinyARULTransformer(**config).to(device)
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        answer = generate(
            model, tokenizer, request.prompt, request.max_new_tokens,
            request.temperature, request.top_k, device
        )
        return {
            "text": answer,
            "device": device,
            "model_family": model_family,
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
    v17_best = V17_OUTPUT / "best.pt"
    v17_latest = V17_OUTPUT / "latest.pt"
    if v17_best.is_file() or v17_latest.is_file():
        checkpoint = v17_best if v17_best.is_file() else v17_latest
        tokenizer_path = V17_OUTPUT / "tokenizer.json"
        training_corpus = V17_CORPUS
        model_family = "arul-v17-finetuned"
    else:
        best_checkpoint = OUTPUT / "best.pt"
        checkpoint = best_checkpoint if best_checkpoint.is_file() else OUTPUT / "latest.pt"
        tokenizer_path = OUTPUT / "tokenizer.json"
        training_corpus = CORPUS
        model_family = "arul-scratch-v2"
    if not checkpoint.is_file() or not tokenizer_path.is_file():
        raise HTTPException(status_code=404, detail="ARUL checkpoint/tokenizer not found. Train the model first.")
    try:
        _validate_runtime_test_records(request.records, training_corpus)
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
            "project": "ARUL AI", "model_family": model_family, "checkpoint": checkpoint.name,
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



@app.post("/v1/model/evaluate/capabilities")
def model_capability_evaluate(request: CapabilityEvaluationRequest, authorization: Optional[str] = Header(default=None)):
    """Run protected math/code/text benchmark scoring; never execute generated code."""
    require_token(authorization)
    v17_best = V17_OUTPUT / "best.pt"
    v17_latest = V17_OUTPUT / "latest.pt"
    if v17_best.is_file() or v17_latest.is_file():
        checkpoint = v17_best if v17_best.is_file() else v17_latest
        tokenizer_path = V17_OUTPUT / "tokenizer.json"
        training_corpus = V17_CORPUS
        model_family = "arul-v17-finetuned"
    else:
        best_checkpoint = OUTPUT / "best.pt"
        checkpoint = best_checkpoint if best_checkpoint.is_file() else OUTPUT / "latest.pt"
        tokenizer_path = OUTPUT / "tokenizer.json"
        training_corpus = CORPUS
        model_family = "arul-scratch-v2"
    if not checkpoint.is_file() or not tokenizer_path.is_file():
        raise HTTPException(status_code=404, detail="ARUL checkpoint/tokenizer not found. Train the model first.")

    try:
        from backend.capability_evaluate import read_task_records, evaluate_prediction
        record_dicts = [
            item.model_dump() if hasattr(item, "model_dump") else item.dict()
            for item in request.records
        ]
        with tempfile.TemporaryDirectory(prefix="arul-capability-test-") as tmp:
            test_path = Path(tmp) / "capability.jsonl"
            test_path.write_text(
                "\n".join(json.dumps(item, ensure_ascii=False) for item in record_dicts),
                encoding="utf-8",
            )
            records = read_task_records(test_path, training_corpus)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    torch = _torch_runtime()
    if torch is None:
        raise HTTPException(status_code=503, detail="PyTorch is not installed in this runtime.")
    from backend.evaluate import load_checkpoint
    from backend.qa_evaluate import greedy_generate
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
            raise ValueError("Tokenizer vocabulary does not match checkpoint.")
        model = TinyARULTransformer(**config).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        results = []
        for index, record in enumerate(records, 1):
            if record["task_type"] in {"image", "video"}:
                prediction = ""
            else:
                prediction = greedy_generate(model, tokenizer, record["question"], request.max_new_tokens, device)
            score = evaluate_prediction(
                record["task_type"], prediction, record["expected_answer"],
                record.get("tolerance", "0"),
            )
            results.append({"case": index, **record, "prediction": prediction, **score})
        summary = {}
        grouped_results = {}
        for item in results:
            group_key = item["task_type"] + ("_" + item["language"] if item.get("language") else "")
            grouped_results.setdefault(group_key, []).append(item)
        for group_key, group in sorted(grouped_results.items()):
            supported = [item for item in group if item.get("passed") is not None]
            summary[group_key] = {
                "cases": len(group),
                "supported_cases": len(supported),
                "pass_rate": round(sum(bool(item["passed"]) for item in supported) / len(supported), 4) if supported else None,
                "unsupported_cases": len(group) - len(supported),
            }
        test_bytes = json.dumps(record_dicts, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return {
            "project": "ARUL AI",
            "model_family": model_family,
            "checkpoint": checkpoint.name,
            "checkpoint_step": state.get("step"),
            "test_file_sha256": hashlib.sha256(test_bytes).hexdigest(),
            "tokenizer_sha256": tokenizer_hash,
            "device": device,
            "summary": summary,
            "results": results,
            "limitations": [
                "Math checks numeric answer tolerance or normalized text; it does not verify reasoning.",
                "Python code is parsed and compared by AST only; generated code is never executed.",
                "Image/video are marked unsupported until native ARUL media models and artifact evaluators exist.",
            ],
        }
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"ARUL capability evaluation failed: {exc}") from exc
