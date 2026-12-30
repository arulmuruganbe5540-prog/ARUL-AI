# ARUL AI — Free GPU operating plan

## Primary: Kaggle Notebooks

Kaggle's official documentation describes a weekly GPU quota of 30 hours, sometimes higher depending on demand and resources. Actual quota and hardware availability must be checked in the account. Notebook sessions have a maximum execution time, so training must checkpoint frequently.

- Open: https://www.kaggle.com/code
- Create a new notebook.
- In notebook Settings, select Accelerator: GPU when available.
- Upload or attach only ARUL-owned code and rights-cleared datasets.
- Run training only when GPU is actually needed.
- Save checkpoints and outputs under /kaggle/working and download/save notebook outputs before ending the session.
- Stop unused sessions to conserve quota.

## Backup: Google Colab free

Colab provides free notebook compute, including GPUs, but resource availability and usage limits change. Google states that resources are not guaranteed or unlimited and that free runtimes can run for at most 12 hours depending on availability and usage. Use it only as an occasional backup for notebook experiments.

- Open: https://colab.research.google.com/
- Do not use a free managed runtime as an always-on web server or to bypass notebook restrictions.
- Save checkpoints outside the temporary runtime before it stops.

## Training workflow

1. Prepare and validate the dataset on CPU.
2. Run a short CPU smoke test to verify the code.
3. Request a free GPU only for training.
4. Save a checkpoint frequently.
5. When the session ends, resume from the latest saved checkpoint in a later permitted session.
6. Track GPU time used and model quality; stop if the data or training run is not useful.

## Important

Free GPU time is not guaranteed, unlimited, or permanently reserved. Never enter payment details or start a paid plan for this project. Do not attempt to bypass service quotas.
