# ARUL AI — அருள்

A Tamil-first AI platform built as an independently owned software and model-development project.

## Non-negotiable ownership rule

- Do not download, call, embed, or depend on another company's pretrained AI model or AI API.
- Do not copy another product's model weights, source code, branding, or proprietary datasets.
- Build ARUL's model architecture, tokenizer, training pipeline, datasets, evaluation, and application code in this repository.
- Use free GPU compute only when available. Never require a payment method, paid credits, or paid GPU.
- Every capability must be labelled honestly until implemented and tested.

## Project goals

- Own the application code, training code, model checkpoints, and datasets (subject to the rights of the data contributors).
- Train a small language model from random initialization as the first research milestone.
- Preserve training progress with checkpoints so interrupted free sessions can resume.
- Build the Tamil-first web control panel, backend, knowledge tools, and later original media-generation research.
- Keep this repository separate from TAMILAN CAREERS and TC-NOVA.

## Important reality check

A genuinely original foundation model requires large amounts of lawful training data, compute, time, and evaluation. An Android phone with no local GPU cannot train a large model. Free shared GPUs are limited and can be unavailable. The first model will therefore be deliberately small and experimental; it will not be comparable to commercial assistants.

## Free compute policy

- Primary free GPU notebook: Kaggle, subject to its current account quota and availability.
- Backup: Google Colab free tier, only for notebook-based experiments and subject to its changing limits.
- No background worker, hosted web UI, or persistent service on free notebook runtimes.
- Save source, datasets, and checkpoints to durable project storage before a session ends.
- Use CPU for data preparation and code work; enable GPU only for actual training.
- Never attempt to bypass provider quotas or acceptable-use rules.

## Initial structure

- `web/` — Tamil-first web interface.
- `docs/` — architecture, ownership rules, and free-compute plan.
- `backend/` — original model and backend code.
- `data/` — dataset instructions; private or licensed datasets are not committed by default.
- `models/` — ARUL-created checkpoints and runtime configuration; no third-party weights.

## Status

- [x] Repository initialized
- [x] Tamil-first static control panel
- [x] Free-GPU strategy documented
- [x] First from-scratch training script added
- [ ] Collect and validate an original, rights-cleared Tamil corpus
- [ ] Run the first small training experiment on an available free GPU
- [ ] Evaluate and improve ARUL's own model
- [x] Add per-round held-out Q&A evaluation, old-topic retention tracking, and optional separate remedial fine-tuning to the Kaggle runner
- [x] Add per-round math, text, and Python AST benchmark scoring; route weak supported domains to separate remedial training data
- [x] Add Tamil/English language labels and math/code task prompts to the Q&A corpus builder
- [x] Connect the protected capability evaluation endpoint and Cloud Lab test panel
- [x] Add original from-scratch image-to-image, next-frame video, and single-image-conditioned video research models with held-out pixel metrics
- [x] Add authenticated media checkpoint upload and image/GIF inference endpoints with safe checkpoint loading and source-image limits
- [x] Connect Cloud Lab media checkpoint upload, generation, preview, and download controls
- [x] Add original from-scratch paired image-to-image and video next-frame research baselines with per-epoch held-out pixel metrics and resumable checkpoints
- [x] Add an original single-image-conditioned video frame research baseline with held-out clip evaluation, resumable checkpoints, and GIF inference
- [ ] Build a useful general image-to-image / single-image-to-video generator and add perceptual/human-reviewed evaluation
- [ ] Attach reviewed development, retention, remedial, and untouched final Q&A datasets; execute and inspect a real Kaggle run
- [ ] Build backend inference and knowledge services
- [ ] Research original image, video, and voice models when compute and data permit

## Full platform roadmap (same ARUL AI project)

The existing ARUL project is being extended into one complete Tamil-first AI workspace:
- modern responsive text-chat experience with conversation history and knowledge workflows;
- microphone input and spoken replies, with clear disclosure when browser/device speech is used and no silent external AI calls;
- future website-control agent, limited to sites/actions explicitly defined by the owner, with least-privilege permissions, confirmation for high-impact actions, audit history, and verified outcomes;
- integration with the existing v17 checkpoint, rights-reviewed data pipeline, Kaggle training workflow, and current runtime.

Architecture and delivery gates: `docs/ARUL_FULL_PLATFORM_ARCHITECTURE.md`.

These are project requirements, not claims that chat inference, voice, website automation, or scheduled GPU training are already live. Preserve the v17 source checkpoint and promote only separately evaluated candidate checkpoints.

## Development principle

No feature is marked complete until implemented and tested. No third-party pretrained AI model or paid AI API is part of the ARUL AI plan.
