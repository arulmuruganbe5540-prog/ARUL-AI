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

## Preparing training Q&A records

The training JSONL format is separate from the held-out test format. Each line
must contain all six non-empty fields below:

```json
{"question":"தமிழ் என்றால் என்ன?","answer":"தமிழ் ஒரு மொழி.","source_name":"எனது சொந்தக் குறிப்புகள்","origin":"எனது சொந்தமாக எழுதிய உள்ளடக்கம்","license_or_permission":"எனது சொந்தப் படைப்பு; பயிற்சிக்கு அனுமதி உண்டு","collected_on":"2027-01-02"}
```

Use accurate source and permission details for every record. The builder does
not verify ownership, permission, or factual correctness; it only records what
you supply. Do not include personal, confidential, or copied material without
the necessary rights.

Exact duplicate question-and-answer pairs are skipped. If the same question
(after case and whitespace normalization) has different answers, conversion
stops and identifies the conflicting line. Review the source material and
resolve the conflict before training; do not simply delete one answer without
checking which is correct.

The notebook converts this training JSONL into ARUL role-formatted text. A
separate `tamil_qa_test.jsonl` is used only for evaluation and must not repeat
training questions. Keep the held-out test set private and do not tune the
model repeatedly against it.

## Automatic evaluation after every Kaggle training round

The Kaggle training loop evaluates the newly completed checkpoint before it
starts the next round. It writes one report per round:
`arul_round_01_evaluation.json`, `arul_round_02_evaluation.json`, and so on.
Each report records the checkpoint step, test-file SHA-256, exact-match rate,
mean token F1, and a suggested next action. The reports are included in the
final run-artifacts ZIP.

The current guidance bands use mean token F1 as a rough triage signal only:

- 0.90–1.00: advance to the next topic/stage.
- 0.75–0.89: prepare targeted remedial examples from separate, rights-cleared sources.
- 0.50–0.74: plan a focused retraining round and retest.
- Below 0.50: revisit prerequisite material and rebuild the training curriculum.

These are provisional operational bands, not validated mastery thresholds.
Token F1 is not semantic grading and can underrate valid Tamil paraphrases.
Review per-question predictions before deciding that a capability is mastered.

**Leakage protection:** the held-out test set is never copied into training or
remediation data. If the training corpus is plain text and leakage separation
cannot be verified, or if the evaluator fails, the notebook stops before the
next round rather than publishing a misleading score. If no test file is
attached, the round is explicitly marked `skipped`; no learning score is
claimed.

The Kaggle notebook can optionally accept a separate `tamil_qa_remedial.jsonl`
file using the six-field training schema above. If the per-round score is below
the provisional advance band, it fine-tunes a candidate checkpoint on this
separate reviewed corpus, records the remediation, and tests the updated model
in the following round. The original checkpoint is retained in the earlier
step ZIPs. The combined training/remedial corpus is used for subsequent
leakage checks. If no remedial file is attached, the report says
`awaiting_separate_reviewed_data`; it never trains on failed test questions.

When a supported math/code/text domain falls below the advance band, its lowest domain score can also trigger the same remedial stage. To remediate those skills, include reviewed examples in `tamil_qa_remedial.jsonl` with the task type clearly stated in the question (for example, `கணிதப் பயிற்சி:` or `Python code:`). The next round re-evaluates the same held-out benchmark. Unsupported image/video entries do not produce scores and cannot trigger false mastery.\n\nThe per-round `tamil_qa_test.jsonl` is a progress/development benchmark because
its scores guide remediation. Keep a separate, untouched `tamil_qa_final_test.jsonl` for a
one-time final assessment after all rounds and remediation, before claiming mastery. Image-to-image, video,
coding, mathematics, Tamil, and English will need capability-specific held-out
tasks and metrics; this Q&A evaluator does not certify those tasks.


## Capability-specific benchmark

Attach a separate `tamil_capability_test.jsonl` to Kaggle Input to evaluate
math, Python code, text QA, and explicitly unsupported media task records after
each training round. Every record has `task_type`, `question`, and
`expected_answer`; `task_type` is one of `math`, `code`, `text`,
`image`, or `video`. Optional `language` (`ta` or `en`) separates Tamil and
English scores (for example `text_ta` and `text_en`). Math records may set a
non-negative decimal `tolerance`. See `backend/capability_evaluate.py` for the schema and
scoring details. The machine-readable record schema is\n\`data/schemas/capability_test.schema.json\`.

- Math: compare a single extracted numeric answer within the declared absolute tolerance; reasoning is not verified.
- Python: parse and compare AST structure, ignoring whitespace; generated code is never executed. This is not a functional unit test.
- Text: normalized exact match and token F1.
- Image/video: reported as unsupported until native ARUL media models and artifact-based evaluation exist; no score is fabricated.

Capability benchmark questions are checked against training Q&A records for exact normalized overlap. For plain-text training corpora, the evaluator checks exact normalized question substrings in the full corpus; this is a conservative heuristic, not semantic proof. The report is included in the run-artifacts ZIP.


## Protected runtime API

The private runtime also exposes `POST /v1/model/evaluate/capabilities`.
It accepts the same typed record fields as the Kaggle benchmark and requires
the runtime bearer token. It checks held-out question separation against the
active training corpus, returns per-domain metrics, and never executes
generated Python. Keep the token server-side; do not put it in browser code.


## Training mixed Tamil, English, maths and code

The existing `backend/build_qa_corpus.py` now accepts optional
`task_type` (`text`, `math`, or `code`) and `language` (`ta` or `en`)
fields in the same approved Q&A training JSONL. It adds explicit skill
instructions to the user prompt and records task counts in the provenance
manifest. Omit these optional fields for backwards-compatible general Q&A.
Image/video training records are rejected by this text-corpus builder until
native media training pipelines exist.
