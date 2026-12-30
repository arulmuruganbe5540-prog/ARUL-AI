# ARUL Cloud Lab — runtime phase 2

## What was added

- `backend/runtime_api.py` is a private control API for the ARUL-owned trainer.
- It exposes health, training status, start, and stop endpoints.
- It accepts only numeric training settings. It never accepts Python source or runs arbitrary notebook cells.
- Training is restricted to `backend/train_from_scratch.py` and the fixed corpus path `data/tamil_corpus.txt`.
- A bearer token is required for all training control endpoints.

## Run on a trusted machine

1. Install Python 3.10+ and the dependencies in `requirements-runtime.txt`.
2. Put a UTF-8 corpus you created or have permission to train on at `data/tamil_corpus.txt`.
3. Set a long random `ARUL_RUNTIME_TOKEN` in the environment. Do not commit it or share it.
4. Start the API from the repository root:

```bash
python -m uvicorn backend.runtime_api:app --host 127.0.0.1 --port 8765
```

5. Open `http://127.0.0.1:8765/docs` only on that trusted machine.

## Safety and deployment limits

- The API binds to localhost in the documented command. Do not expose it to the public internet as-is.
- Do not add a public endpoint that runs arbitrary notebook code. A public multi-user notebook service needs isolated containers/VMs, per-user auth, quotas, network/filesystem restrictions, process limits, and monitoring.
- This API does not connect to Kaggle or Colab, and it does not provide remote GPU. Kaggle/Colab notebook runtimes remain user-launched, temporary compute environments.
- A free web host is not a GPU host. Do not deploy this training API to a public free web service expecting GPU training.
- The current project has no training corpus yet, so a training request will correctly refuse to start until a rights-cleared corpus is supplied.
- This phase is code committed to the repository, not a deployed or live-connected runtime.
