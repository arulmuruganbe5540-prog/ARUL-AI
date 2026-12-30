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
