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
