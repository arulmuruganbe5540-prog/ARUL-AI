# ARUL AI — Kaggle CLI connection

This folder is prepared for Kaggle's official CLI. It does **not** contain Kaggle credentials and does not start a GPU run automatically.

## Files

- `ARUL_AI_Kaggle_Import.ipynb`: notebook source prepared from the ARUL Kaggle starter.
- `kernel-metadata.json`: private metadata for the existing notebook URL slug `msarulmurugan/notebookd775482817`.

- Attach exactly one rights-cleared dataset file named `tamil_qa.jsonl`, `tamil_qa_corpus.txt`, or `tamil_corpus.txt`. The notebook automatically converts reviewed Q&A JSONL using `backend/build_qa_corpus.py`; it does not invent answers or fetch data.

- Optionally attach a separate file named `tamil_qa_test.jsonl` with `question` and `expected_answer` fields. These questions and answers must not appear in training data. If attached, the notebook runs the held-out QA evaluator and includes its report in the output ZIP. If absent, only next-token training/validation metrics are reported.
- Full training defaults to 5,000 steps, batch size 8, context length 256, width 256, 4 attention heads, 6 layers, and vocabulary size 1,024. This is the ARUL v15-sized scratch configuration, not a guarantee of model quality; use `TRAINING_MODE = "smoke"` for a short 20-step check.
- GPU is deliberately disabled in metadata. Enable it in Kaggle only after checking that your account has free GPU availability.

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
