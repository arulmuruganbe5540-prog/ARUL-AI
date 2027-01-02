# ARUL AI Training Lab — Phase 1

## Ownership boundary
ARUL owns its application, notebook format/exporter, model implementation, tokenizer, training loop, datasets (subject to contributor rights), checkpoints, and orchestration code. GPU providers are compute hosts only. No third-party pretrained AI weights or AI inference APIs are allowed in the ARUL model path.

## Phase 1 delivered
- A browser-based Python notebook-cell editor.
- Export to standard Jupyter notebook format.
- A provider selector for Kaggle, Colab Free, other reviewed free GPU hosts, and CPU-only work.
- Links to the provider's notebook UI.
- A locally saved provider preference.
- Clear labels that selection is not a live GPU connection and cells are not executed in the static website.

## What this phase does not do
- It does not read live provider quota or guarantee GPU availability.
- It does not launch remote notebooks, run code, switch providers automatically, or sync checkpoints.
- It does not bypass provider sign-in, quotas, or acceptable-use rules.

## Phase 2
Build an ARUL-owned orchestration backend and provider adapters only where official interfaces and terms permit. Require user-authorized sign-in, inspect available free compute where supported, choose a permitted runtime, package the ARUL training job, and persist checkpoints to ARUL-controlled storage. If a provider does not expose quota/runtime APIs, require a user-assisted launch rather than scraping or bypassing controls.

## Training model
Use the repository's randomly initialized ARUL tiny Transformer. Do not add external pretrained model downloads. Train only on rights-cleared Tamil text. A GPU session is an ephemeral worker, not the owner of the model or training process.


## Phase 2 — connected runtime console

Cloud Lab now has an authenticated console for a separately hosted ARUL Runtime API. It can health-check the runtime, read training status, start/stop the fixed ARUL trainer, and list immutable checkpoint snapshots. It does not execute arbitrary notebook cells, provision GPU, or control Kaggle/Colab sessions. Those providers remain user-launched compute hosts under their terms.

### Runtime deployment

1. Install `requirements-runtime.txt`; it includes FastAPI, Uvicorn, Pydantic, and PyTorch. Choose a host-compatible Python version and verify the installed PyTorch build can use the host GPU if CUDA training is intended.
2. Set a long random ARUL_RUNTIME_TOKEN secret.
3. Set ARUL_ALLOWED_ORIGINS to the exact HTTPS origin serving ARUL Cloud Lab.
4. Ensure `data/tamil_corpus.txt` and `data/manifest.json` exist. The API blocks training unless the read-only data-readiness report passes its minimum checks. Manually verify all source permissions; automated checks cannot prove legal rights.
5. Run uvicorn backend.runtime_api:app --host 0.0.0.0 --port 8000 behind an HTTPS reverse proxy. Never expose it without TLS and a strong token.
6. Enter the HTTPS runtime URL and token in Cloud Lab. The token is kept in session storage only.

The runtime uses the host device; it does not attach a Kaggle/Colab GPU automatically. For Kaggle/Colab, launch the notebook in the provider UI and save checkpoints to persistent storage.


## Phase 3 — held-out validation and safe model versioning

The trainer now splits the raw corpus into training and validation portions before fitting the tokenizer. The default split is 90% training and 10% validation; validation text is not used to learn tokenizer merges or update model weights. Each checkpoint records a validation loss estimated over ten random validation batches, and the runtime writes this generation to `models/arul-tiny-v2` so the earlier `models/arul-tiny` output is not overwritten.

Use a corpus large enough that both splits contain at least `seq_len + 2` tokens. The reported validation loss is an estimate from sampled batches, not a guarantee of conversational quality. Keep a separate final test set for model-selection decisions once the corpus grows.

## Phase 4 — model evaluation console and best-checkpoint tracking

The runtime now exposes an authenticated `POST /v1/model/generate` endpoint. It loads the best checkpoint selected by held-out validation loss (falling back to latest when no best checkpoint exists), verifies the tokenizer SHA-256 fingerprint, and generates with the ARUL model only. The Cloud Lab includes a prompt-testing panel with token limit, temperature, and top-k controls.

Training controls include learning rate, checkpoint interval, validation split, and number of sampled validation batches. Each save records the current validation loss and preserves the lowest-validation-loss checkpoint as `best.pt`; the latest checkpoint and step snapshots remain available. Runtime status reports the detected CPU/GPU and training metrics. Metrics JSON is written through a temporary file and renamed to reduce partial-read errors.

Validation loss is a language-model next-token metric, not a measure of factual correctness, Tamil conversation quality, safety, or reasoning. Always test a separate set of prompts and inspect outputs before treating a checkpoint as useful. A lower validation loss does not by itself prove that ARUL is a capable assistant.


## Phase 5 — independent test-set evaluation

Use `backend/evaluate.py` with a separate UTF-8 test file that was not included in the training or validation corpus:

```bash
python -m backend.evaluate --data data/heldout_test.txt --checkpoint models/arul-tiny-v2/best.pt --eval-batches 50 --output models/arul-tiny-v2/test-report.json
```

The evaluator checks that the checkpoint and tokenizer fingerprints match, records the test file SHA-256, and reports token-weighted next-token loss and perplexity. Keep this test file separate and do not tune model settings against it repeatedly; otherwise it stops being an independent test set. The report does not measure factual accuracy, instruction following, safety, or Tamil conversational usefulness. Those need a human-reviewed prompt/answer benchmark.

## Phase 6 — website-driven v17 fine-tuning

Cloud Lab now includes a separate v17 upload and fine-tuning path:
- Upload the user's ARUL v17 ZIP (must contain `latest.pt` and `tokenizer.json`) plus a reviewed UTF-8 Tamil corpus from the website.
- The runtime validates the ZIP structure, tokenizer JSON, corpus encoding, minimum text length, and paragraph count before saving inputs.
- The authenticated `POST /v1/training/v17/start` route launches only the fixed `backend/finetune_checkpoint.py` command with bounded numeric parameters. It never executes notebook cells or arbitrary uploaded code.
- The original v17 checkpoint is read-only. Fine-tuning writes to a separate `arul-v17-finetuned` output folder.
- The model generation endpoint prefers the fine-tuned v17 checkpoint when available, otherwise it uses the scratch v2 checkpoint.
- Runtime status reports v17 input readiness and fine-tuning metrics. Model Versions lists v17 and scratch checkpoints separately.
- `python-multipart` is required for authenticated browser uploads.

### Persistent runtime storage

Set `ARUL_DATA_DIR` and `ARUL_MODEL_DIR` to persistent writable directories on the runtime host. If unset, the API uses the repository's `data/` and `models/` directories. Do not run this service on ephemeral storage for real training: uploads and checkpoints would be lost on restart/redeploy. Keep the runtime behind HTTPS, restrict `ARUL_ALLOWED_ORIGINS` to the Cloud Lab origin, use a long random `ARUL_RUNTIME_TOKEN`, and restrict access to the Cloud Lab administrator.

### Not yet a live GPU deployment

These code changes provide website-driven upload and training controls, but they do not provision a GPU or create a hosted runtime automatically. A persistent compute host with PyTorch and sufficient RAM/VRAM must be connected and verified before the website can actually start training. The existing static GitHub Pages host cannot run the Python training process. Do not start training until the runtime health check, persistent storage, GPU/CPU device report, upload test, and short fine-tuning smoke test all pass. No production merge or paid service has been authorized by this phase.
