# ARUL curriculum → QA candidate export

Run from the repository root:

```bash
python -m backend.curriculum_to_qa docs/ARUL_TAMIL_CURRICULUM_SEED.md data/candidates/arul_curriculum_candidates.jsonl
```

The exporter turns each paragraph into a Tamil question/answer-shaped training example. It is a **candidate generator only**. Every row is emitted with:

- `approved_for_training: false`
- `privacy_reviewed: false`
- `review_status: needs_owner_and_subject_review`

Therefore the existing fail-closed corpus preparation pipeline must reject these rows until a human has checked factual accuracy, source ownership, privacy, and training suitability and explicitly approves them. The export does not start training and does not change the v17 checkpoint.

The source label `ARUL-Project-Original` means the draft was authored for this repository; it is not a blanket public licence and does not replace the project owner's review. Do not add third-party book or website text under this label.
