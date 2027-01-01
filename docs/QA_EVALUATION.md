# ARUL AI held-out Q&A evaluation

This evaluates generated answers against a separate, reviewed test set. It is intentionally distinct from next-token loss/perplexity.

## Test JSONL

One UTF-8 JSON object per line:

```json
{"question":"தமிழ் என்றால் என்ன?","expected_answer":"தமிழ் ஒரு மொழி."}
```

Keep these questions and answers out of both training and validation data. Do not include private or confidential information.

## Run

```bash
python backend/qa_evaluate.py --data ./my-held-out-test.jsonl --checkpoint models/arul-tiny-v2/best.pt
```

The evaluator uses deterministic greedy decoding and reports exact-match rate plus whitespace-token F1. Tamil paraphrases and equivalent answers can score poorly under these simple metrics; manually review each prediction in the JSON report. These scores do not prove factual accuracy, safety, or broad conversational ability.

Use a sufficiently varied test set. Do not tune repeatedly against the held-out set; keep it for final evaluation.
