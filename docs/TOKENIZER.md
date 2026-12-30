# ARUL byte-level BPE tokenizer

ARUL now has an original byte-pair-encoding tokenizer in
`backend/tokenizer.py`. It uses Python's standard library only; it downloads
no tokenizer, model, vocabulary, or AI API.

## Train a tokenizer

From the repository root:

```bash
python backend/tokenizer.py train \
  --input data/seed_tamil.txt \
  --output models/tokenizer/arul-byte-bpe.json \
  --vocab-size 320
```

The 54-sentence seed file is only a pipeline smoke-test sample. It is much too
small to represent Tamil well or to train a useful language model. For a real
tokenizer, use a much larger, diverse UTF-8 corpus whose training rights and
privacy have been checked.

## Encode and decode

```bash
printf 'வணக்கம் ARUL' > /tmp/sample.txt
python backend/tokenizer.py encode \
  --tokenizer models/tokenizer/arul-byte-bpe.json --input /tmp/sample.txt
```

Put a JSON array of token IDs in a file, then decode it:

```bash
python backend/tokenizer.py decode \
  --tokenizer models/tokenizer/arul-byte-bpe.json --input /tmp/token-ids.json
```

## Design and limits

- Starts with all 256 byte values, then learns frequent adjacent-byte merges.
- UTF-8 text, including Tamil and previously unseen Unicode characters, can
  be round-tripped without an unknown-character token.
- The algorithm is a compact educational BPE implementation. It does not
  perform Tamil morphology, word segmentation, or linguistic normalization.
- Training is deterministic for the same input and parameters.
- The from-scratch trainer now trains/loads this tokenizer for each corpus and
  uses its token IDs as model input. It saves `tokenizer.json` beside the
  checkpoint and records a SHA-256 fingerprint. A checkpoint resumes only
  when both model configuration and tokenizer fingerprint match.

## Tests

Run:

```bash
python -m unittest discover -s backend/tests -v
```
