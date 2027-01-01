# ARUL AI held-out Q&A evaluation

This evaluates generated answers against a separate, reviewed test set. It is intentionally distinct from next-token loss/perplexity.

## Test JSONL

One UTF-8 JSON object per line:

```json
{"question":"தமிழ் என்றால் என்ன?","expected_answer":"தமிழ் ஒரு மொழி."}
```

Keep these questions and answers out of both training and validation data. Do not include private or confidential information.

For the Kaggle notebook, name the separate file `tamil_qa_test.jsonl` and attach it as an input alongside the training corpus. The notebook detects this exact filename and writes `arul_qa_evaluation.json` into the run artifacts. It never copies test records into the training corpus.

## Run

```bash
python backend/qa_evaluate.py --data ./my-held-out-test.jsonl --checkpoint models/arul-tiny-v2/best.pt
```

The evaluator uses deterministic greedy decoding and reports exact-match rate plus whitespace-token F1. Tamil paraphrases and equivalent answers can score poorly under these simple metrics; manually review each prediction in the JSON report. These scores do not prove factual accuracy, safety, or broad conversational ability.

Use a sufficiently varied test set. Do not tune repeatedly against the held-out set; keep it for final evaluation.

## Cloud Lab Runtime evaluation

The authenticated private Runtime API also exposes `POST /v1/model/evaluate`.
After connecting the Cloud Lab to your own trusted Runtime URL and bearer token,
choose a separate UTF-8 JSONL test file in **Runtime வழியாக Q&A சோதனை**.
The browser parses the file and sends only the question/expected-answer pairs
to the Runtime. The API accepts 1–100 records, limits question and answer
lengths, loads the locally trained ARUL checkpoint, and returns the same
deterministic metrics and per-question predictions. It does not call an
external AI service or execute submitted code.

Keep the Runtime private, use HTTPS and a strong token, and do not send
confidential test content to a Runtime you do not control. The test records
are not written to the training corpus by this endpoint.
