# ARUL AI Architecture

## Current phase: static control-panel foundation

The first milestone is a static, Tamil-first control panel served from GitHub Pages. It is intentionally honest about which capabilities are not connected.

## Target architecture

1. **Web UI** — static frontend; no AI provider dependency.
2. **Self-hostable API** — a small backend for auth, model registry, jobs, and dataset metadata.
3. **Model runtime** — pluggable open-weight model runners. Runtime selection depends on CPU/RAM/GPU.
4. **Knowledge service** — document ingestion, chunking, embeddings, and retrieval with user-controlled storage.
5. **Media workers** — optional image/video generation workers; GPU capacity is a hard constraint.
6. **Admin and observability** — explicit model, data, job, and resource status.

## Constraints

- Android-only access and zero GPU budget mean development and small CPU-compatible experiments must come first.
- Free hosted GPUs are quota-limited and can disappear; they are not a reliable unlimited production runtime.
- Large-scale foundation-model training is not feasible on a phone or a zero-budget cloud setup.
- Prefer open licenses and verify model/data licenses before use.
- Never label a mock screen as a working AI feature.

## Next milestones

- Add a minimal backend with health endpoint and model registry.
- Add a documented local development path.
- Select one small open model that can be tested within available compute.
- Add knowledge retrieval before attempting fine-tuning.
- Add media generation only after a suitable runtime is available.
