# ARUL v17 checkpoint fine-tuning

This workflow continues from an existing ARUL v17 checkpoint without changing
its tokenizer or overwriting the original model.

## Expected source files

- `latest.pt` from the user's ARUL v17 ZIP.
- The matching `tokenizer.json` from that same ZIP.
- A UTF-8 Tamil corpus prepared from material the user has permission to use.

The v17 archive inspected for this workflow contains only `latest.pt` and
`tokenizer.json`. The checkpoint records step 4900 and model configuration
(vocabulary 1024, context 256, width 256, 4 heads, 6 layers, dropout 0.1).
It does not contain optimizer state or the original training corpus. Fine-tuning
therefore starts a fresh optimizer from the saved model weights; it is not an
exact optimizer-state resume.

## Corpus format

Use plain UTF-8 text. Keep each complete Q&A pair or topic in its own paragraph,
with a blank line between paragraphs. Example structure:

```text
கேள்வி: ...
பதில்: ...

கேள்வி: ...
பதில்: ...
```

The legacy v17 tokenizer has 1024 vocabulary entries and no dedicated
`<|user|>` / `<|assistant|>` role tokens. Do not add or retrain tokenizer
tokens for this workflow. Use ordinary Tamil labels such as "கேள்வி:" and
"பதில்:" instead. Keep a separate untouched test file for later evaluation;
do not copy test questions into training paragraphs.

Use fact-checked, permission-cleared content. Remove personal contact details,
passwords, account identifiers, private conversations, unverified claims,
duplicates, and contradictory answers. A language-model loss score alone does
not establish factual correctness or good conversational ability.

## Run

On Kaggle, attach the checkpoint, tokenizer, and corpus as inputs. Copy them to
the notebook working directory, then run:

```bash
python backend/finetune_checkpoint.py \
  --checkpoint /kaggle/input/arul-v17/latest.pt \
  --tokenizer /kaggle/input/arul-v17/tokenizer.json \
  --data /kaggle/input/arul-tamil-corpus/tamil_corpus.txt \
  --out /kaggle/working/arul-v17-finetuned \
  --steps 1000 --batch-size 4 --save-every 100 --learning-rate 0.00001
```

Replace the input paths with the actual Kaggle dataset paths. Start with a
small smoke run before spending GPU quota. Full training requires a GPU for
reasonable speed; the script does not provision a GPU or start Kaggle remotely.

## Safety and outputs

- The source checkpoint and source tokenizer are read-only.
- The output goes to a new directory, default `models/arul-v17-finetuned`.
- The tokenizer fingerprint and model vocabulary are checked before training.
- Training and validation are split by paragraph before tokenization.
- Outputs include `latest.pt`, `best.pt`, immutable step snapshots,
  `tokenizer.json`, and `training.json`.
- If the validation loss worsens, retain the original checkpoint and compare
  generations on a separate held-out Q&A test set before selecting a model.
