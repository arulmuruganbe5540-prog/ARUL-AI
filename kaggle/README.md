# ARUL AI — Kaggle CLI connection

This folder is prepared for Kaggle's official CLI. It does **not** contain Kaggle credentials and does not start a GPU run automatically.

## Files

- `ARUL_AI_Kaggle_Import.ipynb`: notebook source prepared from the ARUL Kaggle starter.
- `kernel-metadata.json`: private metadata for the existing notebook URL slug `msarulmurugan/notebookd775482817`.

- Attach exactly one rights-cleared dataset file named `tamil_qa.jsonl`, `tamil_qa_corpus.txt`, or `tamil_corpus.txt`. The notebook automatically converts reviewed Q&A JSONL using `backend/build_qa_corpus.py`; it does not invent answers or fetch data.

- In `tamil_qa.jsonl`, each record may optionally include `task_type` (`text`, `math`, `code`) and `language` (`ta`, `en`). The builder adds task-specific prompts so the same scratch model can practise Tamil, English, mathematics and Python code. Image/video records are not accepted by this text trainer.

- Optional image training dataset: include a folder named `arul_image_pairs/` containing matching `input/` and `target/` subfolders. Each source image must have a target image with the same relative filename. The Kaggle notebook trains the original random-initialized image translator only when GPU is available, saves a checkpoint ZIP after every epoch, and writes held-out pixel-metric evaluation JSON.
- Optional video research dataset: include a folder named `arul_video_frames/` containing at least two clip subfolders; each clip contains chronologically named RGB frame images. The current original model predicts the next frame from prior frames; it is not yet general prompt-to-video or single-image-to-video. Each epoch produces a checkpoint ZIP and held-out MAE/MSE/PSNR report.
- Media data must be user-owned or explicitly licensed for training. Keep input/target pairs aligned and reserve distinct clips/images for validation. Media training is skipped if GPU is unavailable; no paid compute is started.

- Optionally attach a separate `tamil_capability_test.jsonl` for per-round math, Python AST, text, and explicit image/video unsupported reporting. It must not overlap any training or other test set. Python code is parsed but never executed.\n- Optionally attach a separate file named `tamil_qa_test.jsonl` with `question` and `expected_answer` fields. These questions and answers must not appear in training data. If attached, the notebook runs the held-out QA evaluator and includes its report in the output ZIP. If absent, only next-token training/validation metrics are reported.
- Full training defaults to 5,000 steps, batch size 8, context length 256, width 256, 4 attention heads, 6 layers, and vocabulary size 1,024. This is the ARUL v15-sized scratch configuration, not a guarantee of model quality; use `TRAINING_MODE = "smoke"` for a short 20-step check.
- Kaggle metadata requests GPU availability (`enable_gpu: true`). Kaggle may still deny GPU access when quota or account eligibility is unavailable; no GPU run starts during notebook synchronization.

## Safe setup (on a computer or terminal)

1. Install the official CLI: `pip install kaggle`.
2. Authenticate locally using `kaggle auth login`, or use Kaggle's official token setup. Never paste an API token into this repository, notebook cells, chat, or a public file.
3. Clone this repository and enter the `kaggle/` folder.
4. First synchronize the notebook without running it:

   ```bash
   kaggle kernels push -p . --no-run
   ```

5. Open the notebook in Kaggle, confirm it is still private, attach only your rights-cleared Tamil corpus, and inspect the accelerator setting.
6. Start a run only when you explicitly choose to spend the available free GPU quota:

   ```bash
   kaggle kernels push -p .
   ```

7. Check status and download outputs:

   ```bash
   kaggle kernels status msarulmurugan/notebookd775482817
   kaggle kernels output msarulmurugan/notebookd775482817 -p ./arul-output
   ```

## Phone-only workflow

If you are using only the Kaggle Android website/app, open the existing notebook directly:

https://www.kaggle.com/code/msarulmurugan/notebookd775482817/edit

The CLI path above is optional; do not create or share API tokens just to follow the browser workflow. In Kaggle, check Settings / Session options for GPU availability. If GPU is unavailable or disabled for the account, use CPU for a tiny smoke test only and wait for free GPU availability.

## Important limits

- Kaggle CLI can create/update a notebook version and run it; it does not provide a permanent interactive GPU server for the ARUL Cloud Lab.
- Notebook execution is a batch/session workload. A stable always-on API endpoint is not provided by this setup.
- A Kaggle run may consume quota and may be unavailable due to account eligibility, quota, or platform capacity.
- This workflow never bypasses Kaggle limits and does not start a paid resource.
- The notebook must receive a legal, permission-cleared corpus before training. No external pretrained model or AI API is used by ARUL's trainer.


## GitHub Actions remote launch (new)

A manually gated workflow is available at `.github/workflows/kaggle-training.yml`. It uses the official Kaggle CLI from a GitHub-hosted runner to synchronize or launch the existing private Kaggle notebook, poll its status, and attach its output files as a GitHub Actions artifact.

### One-time secure setup

1. In the GitHub repository, open **Settings → Secrets and variables → Actions → New repository secret**.
2. Name the secret exactly `KAGGLE_API_TOKEN`.
3. Generate the token from Kaggle **Settings → API → Create New Token** and paste it directly into the GitHub secret field. Never paste the token into ChatGPT, notebook source, a commit, or the Cloud Lab browser.
4. Open **Actions → ARUL Kaggle GPU training → Run workflow**.
5. First choose `sync_only` to verify authentication and notebook synchronization without running training.
6. Only after that succeeds, choose `run_training`. Select `NvidiaTeslaT4` only if Kaggle shows GPU quota is available; otherwise choose `CPU` for a small test. GPU execution can consume the account's free quota and is subject to Kaggle availability.
7. When execution completes, download the `arul-kaggle-training-output` artifact from the workflow run.

### Current boundary

- This is a secure intermediate bridge, not yet a button-to-GPU connection from the ARUL website. GitHub Actions is currently triggered from the GitHub Actions page.
- The existing notebook still reads the corpus from its Kaggle Input dataset. This workflow does not yet upload a new corpus or the user's v17 ZIP from Cloud Lab.
- A future website trigger needs an authenticated server-side broker for GitHub/Kaggle credentials and a private upload/download channel. Do not put a GitHub token or Kaggle token in browser JavaScript.
- The workflow defaults to `sync_only`; a GPU run is never started by a push, PR, or routine CI run.


## Optional v17 checkpoint fine-tuning

The notebook can now fine-tune the existing ARUL v17 checkpoint without modifying the source files. Attach one ZIP named `arul_v17_chat.zip` (or `arul_v17.zip` / `arul-v17.zip` / `arul_model.zip`) to the same private Kaggle notebook Input, containing both `latest.pt` and `tokenizer.json`. Keep the rights-cleared Tamil corpus attached as described above.

When a v17 ZIP is present, the notebook uses `backend/finetune_checkpoint.py`, retains the original tokenizer, writes new checkpoints to a separate output folder, and records the source checkpoint hash. If no v17 ZIP is attached, it uses the existing from-scratch training path. The notebook rejects duplicate model files, missing required files, and oversized model members. The v17 archive and corpus must be uploaded to a private Kaggle Dataset/Input by the account owner; the GitHub Actions bridge does not transfer those files yet.


- The optional Kaggle media cell also trains backend/still_video_train.py from the same arul_video_frames/ clip dataset. It conditions each generated frame on the clip's first still image and normalized time. Its checkpoint and per-epoch held-out report are included in the final artifacts ZIP. This is a limited research baseline, not prompt-to-video; use clip-disjoint validation where multiple clips are available.
