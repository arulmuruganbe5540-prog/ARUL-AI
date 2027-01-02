# ARUL text generation

ARUL's first text-generation command uses only the project's own Transformer
checkpoint and ARUL byte-level BPE tokenizer. It does not call an external AI
service or download pretrained weights.

## Requirements

Install the project's PyTorch dependency in a Python environment. Then train
a checkpoint using a rights-cleared corpus:

```bash
python backend/train_from_scratch.py \
  --data data/tamil_corpus.txt \
  --out models/arul-tiny \
  --steps 1000
```

The trainer writes `models/arul-tiny/latest.pt` and the matching
`models/arul-tiny/tokenizer.json`.

## Generate

```bash
python backend/generate.py \
  --checkpoint models/arul-tiny/latest.pt \
  --prompt "வணக்கம். ARUL AI என்பது" \
  --max-new-tokens 80
```

Use `--device cpu` or `--device cuda` to choose a device explicitly.
The default `auto` uses CUDA only when PyTorch reports it available.
Sampling controls: `--temperature` (greater than zero) and `--top-k`
(zero disables top-k filtering).

## Important limitations

- This is a minimal next-token text generator, not a chat assistant or a
  capable language model.
- The generated continuation is based only on what the model learned.
  Random/untrained weights produce meaningless output.
- The 54-sentence seed file is for pipeline tests only. Do not use it to claim
  meaningful Tamil capability.
- The tokenizer file's SHA-256 must match the checkpoint. A mismatch stops
  generation rather than silently using incorrect token IDs.
- No training, generation, GPU runtime, or deployment is claimed until run
  in an actual Python environment.


## Original image and video research baselines

The project now includes backend/media_train.py. Both model families are
initialized randomly and train only on the supplied local dataset.

### Image-to-image paired translation

Prepare a directory with matching filenames:

~~~text
paired-images/
  input/
    0001.png
    0002.png
  target/
    0001.png
    0002.png
~~~

input/0001.png is the source image and target/0001.png is the desired
transformed result. Keep each pair aligned and use only images you own or
have permission to use. A deterministic held-out split is reserved for
validation.

Run:

~~~bash
python backend/media_train.py --task image \
  --data data/paired-images --out models/arul-image-v0 \
  --size 64 --epochs 5 --batch-size 4
~~~

### Video next-frame research

This first video baseline learns to predict the next frame from a short
sequence of prior frames. It is NOT yet a general prompt-to-video or
single-image-to-video generator.

Prepare at least two clip folders (or one sufficiently long clip), with
chronologically ordered frames:

~~~text
video-frames/
  clip-001/
    000001.png
    000002.png
    000003.png
    000004.png
    000005.png
  clip-002/
    000001.png
    000002.png
    000003.png
    000004.png
    000005.png
~~~

Run:

~~~bash
python backend/media_train.py --task video \
  --data data/video-frames --out models/arul-video-v0 \
  --input-frames 4 --size 64 --epochs 5 --batch-size 2
~~~

Both tasks save latest.pt, the best validation checkpoint best.pt, and
training.json. Validation reports MAE, MSE and PSNR; these pixel metrics
are useful smoke checks but do not fully measure perceptual quality, motion
coherence, or semantic correctness. Human review and a larger held-out
benchmark are required before claiming useful media generation.

The training code does not download pretrained weights, call an AI API, or
fetch remote datasets. It requires a local rights-cleared dataset and a
PyTorch/Pillow environment. Small CPU tests validate the code path; useful
training needs an available GPU and a much larger, well-curated dataset.


## Run the original media checkpoints

Translate one source image using a trained paired-image checkpoint:

~~~bash
python backend/media_generate.py --task image \
  --checkpoint models/arul-image-v0/best.pt \
  --input data/source.png --output outputs/translated.png
~~~

Generate a short autoregressive continuation from ordered seed frames:

~~~bash
python backend/media_generate.py --task video \
  --checkpoint models/arul-video-v0/best.pt \
  --input data/seed-frames --output outputs/arul-video \
  --frames 16
~~~

The video command saves numbered PNG frames and an animated GIF. Autoregressive
predictions can blur or drift over time; this is a proof-of-pipeline baseline,
not cinematic video synthesis.


## Single-image-to-video research baseline

A separate original model accepts one still image and a normalized time value,
then predicts a frame for that point in time. It is trained from clip folders
using each clip's first frame as conditioning and later frames as targets.

~~~bash
python backend/still_video_train.py \
  --data data/video-frames --out models/arul-still-video-v0 \
  --size 64 --epochs 5 --batch-size 2
~~~

Generate a short sequence from one still image:

~~~bash
python backend/still_video_generate.py \
  --checkpoint models/arul-still-video-v0/best.pt \
  --input data/source.png --output outputs/arul-still-video \
  --frames 16
~~~

This is an early frame-conditioned research baseline, not text-to-video.
It can learn only motion patterns represented by its training clips; a single
conditioning image plus time does not guarantee coherent object motion. Review
the generated frames manually and use clip-disjoint held-out data. MAE/MSE/PSNR
are pixel metrics, not a measure of realistic motion or semantic quality.


## Cloud Lab media inference API

The protected runtime exposes native ARUL-owned media inference endpoints:

- POST /v1/media/image/upload — upload a ZIP containing the trained best.pt (or latest.pt) from the image task.
- POST /v1/media/image/generate — multipart field source_image; returns a PNG.
- POST /v1/media/still_video/upload — upload a ZIP containing the trained single-image-to-video checkpoint.
- POST /v1/media/still_video/generate?frames=16 — multipart field source_image; returns an animated GIF.

All four endpoints require Authorization: Bearer <ARUL_RUNTIME_TOKEN>. Checkpoint uploads are loaded with PyTorch's weights-only deserializer and checked against the expected ARUL architecture before being installed. Source images are limited to 15 MB and 20 megapixels. Inference output is returned directly to the browser and its temporary server directory is removed after the response.

The model files are stored under ARUL_MODEL_DIR/arul-media-image/ and ARUL_MODEL_DIR/arul-media-still-video/. Configure ARUL_MODEL_DIR on a persistent volume for deployments where the filesystem is ephemeral. The Cloud Lab media panel is a client for these endpoints; it does not itself provide a GPU. The runtime uses CUDA only when its host has a working CUDA-enabled PyTorch installation, otherwise it uses CPU.


## Free runtime boundary

The lightweight Render Free service is an authenticated API host only. It does
not install PyTorch, provide a GPU, or provide durable local checkpoint storage.
Its `/health` response reports whether model compute is actually available.
Training endpoints return HTTP 503 when PyTorch is absent instead of pretending
a training process has started. Use the Kaggle notebook for GPU training and
checkpoint creation; upload a resulting checkpoint to the runtime only for
short-lived inference tests. Render Free may sleep and its local filesystem is
ephemeral, so do not treat it as the permanent model or dataset store.
