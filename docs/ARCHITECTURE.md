# ARUL AI Architecture

## Ownership boundary

ARUL AI is intended to become an independently developed AI system. The project will not use another company's pretrained AI model, model API, proprietary weights, or copied product code as its brain. All ARUL model weights must be produced by training ARUL-authored model code from random initialization on data that ARUL has the right to use.

This is a long-term research goal, not a claim that a capable foundation model already exists.

## Staged architecture

1. **Web UI** — original Tamil-first frontend; no external AI dependency.
2. **Data preparation** — collect, clean, deduplicate, document provenance, and validate rights for Tamil text.
3. **Tokenizer** — implement and version ARUL's own tokenizer.
4. **Model architecture** — implement a small decoder-only Transformer from scratch, initialized randomly.
5. **Training runtime** — PyTorch training code that uses CUDA when a free GPU is available and CPU for small tests.
6. **Checkpointing** — save model, optimizer, tokenizer file and SHA-256 fingerprint, configuration, and training step; resume only when tokenizer/config match.
7. **Evaluation** — maintain held-out data and test Tamil language quality, factuality, safety, and memorization.
8. **Text generation** — minimal local next-token generation from ARUL checkpoints, with tokenizer fingerprint checks; this is not yet a chat service or useful assistant.\n9. **Backend inference** — self-hostable service only after a useful model exists.
10. **Knowledge service** — user-controlled documents and retrieval; document retrieval is not a substitute for a trained model.
11. **Original media research** — separate image/video models require suitable paired images or chronological clips and substantial compute. The first random-initialized paired-image translator and next-frame predictor now live in `backend/media_train.py`; they are research baselines only, not general-purpose generation. Per-epoch held-out MAE/MSE/PSNR reports are saved, but perceptual/human evaluation remains pending.

## Compute policy

- First choice: free Kaggle Notebook GPU, subject to the account's live quota, queue, and session limits.
- Backup: free Google Colab notebook GPU, subject to dynamic availability and usage restrictions.
- Never rely on a free notebook as an always-on production server.
- Save checkpoints and outputs to persistent storage. Notebook virtual machines can be stopped or reset.
- Prepare data and debug on CPU; reserve GPU time for actual tensor training.
- No paid GPU, paid credits, paid AI APIs, quota circumvention, or unattended web-app hosting on notebook runtimes.

## Current hardware reality

Android-only access and zero GPU budget mean the first model must be small. Free GPU access is shared, intermittent, and not guaranteed. A small from-scratch language model can be used to validate the pipeline, but it will not immediately have the knowledge or quality of a commercial assistant. Large language, image, video, and speech foundation models are not feasible to train at commercial scale under the current constraints.

## Data and licensing

Only use text that the project owner created, has permission to use, or whose license explicitly permits the intended training use. Record source, license, collection date, and processing steps. Do not scrape private content or assume that publicly visible content is automatically licensed for model training.

## Current phase

The repository contains a static control panel, an original byte-level BPE tokenizer, and a small-model training script integrated with that tokenizer. No trained ARUL model, useful assistant, or deployed AI inference backend exists yet. A minimal checkpoint-based text-generation script is present but has not yet been executed. The starter seed corpus is for pipeline checks only, not useful assistant training.
