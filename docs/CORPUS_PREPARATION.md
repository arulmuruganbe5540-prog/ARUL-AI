# ARUL AI corpus preparation and validation

## Why this step comes before training

The starter trainer expects `data/tamil_corpus.txt`, but that file is intentionally absent. Do not train on guessed, copied, private, or unlicensed material. Build a corpus only from text you created or material whose license/permission clearly allows this use.

## Prepare the files

1. Create a UTF-8 plain-text file named `data/tamil_corpus.txt` on your computer.
2. Add only approved training text. Keep personal data and private messages out.
3. Copy `data/manifest.example.json` to `data/manifest.json`.
4. Replace every example value in the manifest with the real source details. Do not claim permission you do not have.

## Build a corpus from your own approved text files

The helper combines only the local files you explicitly pass to it. It does not
download or scrape anything. Example (replace the details with truthful values):

```bash
python backend/build_corpus.py \
  --input ./my-tamil-notes.txt \
  --source-name "My original writing" \
  --origin "Written by me; local file" \
  --permission "Original text; I grant permission for ARUL AI training" \
  --collected-on 2026-12-30
```

You can repeat `--input` for more files. It creates
`data/tamil_corpus.txt` and `data/manifest.json`. Existing files are not
overwritten unless you deliberately add `--overwrite`. The manifest only
records the details you enter; it does not prove that permission is valid.

## Validate

From the repository root, run:

```bash
python backend/validate_corpus.py
```

The validator checks UTF-8, empty content, basic text statistics, duplicate lines, and whether each source has provenance and permission fields. It does not verify legal rights or content quality.

## Current limitations

- No corpus is included in the repository.
- No model training has started.
- Passing validation does not mean the corpus is large or good enough to train a useful assistant.
- Keep the corpus local/private until its rights and privacy have been checked.


## Quality report

Run a read-only heuristic report before training:

```bash
python backend/data_quality.py --output models/data-quality-report.json
```

The report counts total bytes/characters, non-empty and duplicate lines, Tamil-letter ratio, very short/long lines, common placeholder phrases, URL-containing lines, repeated-character patterns, and possible email/phone matches. It does not print the matched contact details. It also checks that the manifest has the expected source fields.

The Cloud Lab exposes the same report through the authenticated `GET /v1/data/quality` endpoint. The scan does not upload, edit, delete, or train on any text. A `review` status means warnings exist; it is not an automatic approval. A passing report cannot verify copyright permission, factual accuracy, or model usefulness. Review all warnings and source permissions manually.
