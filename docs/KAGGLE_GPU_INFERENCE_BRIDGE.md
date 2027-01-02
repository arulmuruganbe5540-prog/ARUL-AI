# ARUL AI — Kaggle GPU inference bridge (phase 1)

## Design

- The ARUL website sends a bounded prompt to the authenticated Render API.
- Render places it in a small in-memory queue.
- A separately authenticated worker, started manually inside the user's private Kaggle notebook, polls for one job.
- The worker loads only the user's ARUL checkpoint and matching tokenizer, generates text with the ARUL code, then posts the result.
- The browser polls the job status and displays the returned text only after the worker completes it.

The browser's `ARUL_RUNTIME_TOKEN` and the worker's `ARUL_GPU_WORKER_TOKEN` are different secrets. Never place the worker token in browser JavaScript, GitHub source, notebook output, or chat.

## Availability and data boundaries

This is a prototype bridge, not a permanent GPU server. Kaggle sessions can stop, GPU quota can be unavailable, and Render's free service may sleep. The queue is in memory and jobs disappear on restart or expiry. A website request must time out clearly if no worker claims it. Do not send private or sensitive prompts unless the user accepts that they pass through the configured Render service and the active Kaggle session.

Only text prompts and numeric decoding settings are accepted. No Python, shell commands, files, or arbitrary code are sent to the worker. The worker may execute only the project's fixed ARUL model-generation function.

## Required next setup

1. Add a strong random `ARUL_GPU_WORKER_TOKEN` as a Render secret.
2. Add the same value to the private Kaggle notebook as a Kaggle Secret named `ARUL_GPU_WORKER_TOKEN`.
3. Attach the v17 ZIP privately to Kaggle Input and confirm its tokenizer fingerprint.
4. Start the worker cell manually in Kaggle when GPU is available.
5. Only after the API endpoints and worker cell pass integration tests should the Chat page offer GPU queue mode.

No GPU session is started automatically and no paid resource is used.
