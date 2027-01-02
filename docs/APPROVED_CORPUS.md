# ARUL approved corpus preparation

This tool creates a UTF-8 plain-text corpus and a provenance manifest from a reviewed JSONL file. It is fail-closed and must run before model training.

## Required JSONL fields

Each line is one JSON object with:
- `text`: source text excerpt.
- `source_name`: publisher or dataset name.
- `origin`: source URL.
- `license`: one of `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `Public-Domain`, `Explicit-Permission`.
- `license_evidence`: URL or reference proving the exact license/permission.
- `collected_on`: date in YYYY-MM-DD format.
- `approved_for_training`: boolean true, set only after a human rights review.
- `privacy_reviewed`: boolean true, set only after a human privacy review.

Do not set approval flags automatically. Downloadable/free-to-read is not the same as permission for model training. Project Madurai records are rejected unless their record has been reviewed and uses `Explicit-Permission`; consult the specific etext header and coordinator terms first.

## Run

```bash
python backend/prepare_training_corpus.py \
  --input data/approved_sources.jsonl \
  --output data/approved_corpus.txt \
  --manifest data/approved_corpus_manifest.json
```

The script normalizes whitespace, redacts common email / Indian phone / Aadhaar-like / PAN-like patterns, removes exact duplicate text after normalization, and writes source-level provenance. The manifest records counts and SHA-256 hashes.

## Important privacy limitation

Pattern matching does not reliably detect names, postal addresses, account identifiers, medical details, or contextual personal information. A human must review every source and the prepared output. Redaction does not itself grant copyright permission. Do not put private or sensitive records into training.

## Tests

```bash
python -m unittest backend.tests.test_prepare_training_corpus -v
```
