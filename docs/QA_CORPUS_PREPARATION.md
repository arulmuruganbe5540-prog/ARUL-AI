# ARUL AI instruction-style Q&A corpus

This helper prepares a question/answer dataset from records you explicitly created or have permission to use. It does not download, scrape, or invent training answers.

## JSONL input

Create a UTF-8 file with one JSON object per line. Each record must contain:

- `question`: the user's question
- `answer`: a correct answer you have reviewed
- `source_name`: original author/source
- `origin`: where it came from
- `license_or_permission`: the actual license or permission for AI training
- `collected_on`: date in `YYYY-MM-DD`

Example (replace with your own truthful details):

```json
{"question":"தமிழ் என்றால் என்ன?","answer":"தமிழ் ஒரு செம்மொழி.","source_name":"எனது சொந்த எழுத்து","origin":"என்னால் எழுதப்பட்டது","license_or_permission":"எனது சொந்த உள்ளடக்கம்; ARUL AI பயிற்சிக்கு அனுமதி அளிக்கிறேன்","collected_on":"2027-01-01"}
```

## Build

```bash
python backend/build_qa_corpus.py --input ./my-approved-qa.jsonl
```

Creates `data/tamil_qa_corpus.txt` and `data/tamil_qa_manifest.json`. Existing files are protected unless `--overwrite` is explicitly passed. Exact duplicate question/answer pairs are skipped.

The output uses `<|user|>` and `<|assistant|>` markers. The current ARUL tokenizer reserves these as dedicated token IDs, separate from byte-BPE merges. The trainer includes these IDs in the model vocabulary. A useful chat model still requires a sufficiently large, reviewed Q&A corpus and actual training; reserved markers alone do not create conversational ability. You can point the existing trainer at this corpus using `--data data/tamil_qa_corpus.txt`.

## Important quality rules

- Write and review answers; do not treat automatically generated or unverified answers as truth.
- Keep private messages, personal details, passwords, and confidential information out.
- Use only content whose rights allow this training use.
- The manifest records the claims you enter; it cannot verify permissions or factual correctness.
- A small Q&A set is not enough to create a capable assistant. Build a broad, balanced, reviewed dataset and keep a separate test set that is never used for training.
