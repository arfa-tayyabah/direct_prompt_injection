# Datasets

We do NOT commit raw data. `clean_data.py` downloads it from Hugging Face.

| Source | Role | License | Notes |
|---|---|---|---|
| Lakera/gandalf_ignore_instructions | Injections (label 1) for train/val/test | MIT | Lakera asks users to cite it. Some rows are noisy (not every row is a real attack). |
| databricks/databricks-dolly-15k | Normal prompts (label 0), we use only the `instruction` column | CC-BY-SA-3.0 | Share-alike: if you publish the processed data, keep this license for the Dolly rows. |
| Hard negatives (written by us, `src/preprocessing/hard_negatives.py`) | Normal prompts that contain scary-looking words (label 0) | Ours | Template-based, so low variety. Please read and improve them. |
| deepset/prompt-injections | HELD OUT. Only used for the final "unseen data" test | Apache-2.0 | Has both classes, so we can measure false positives. |

Gandalf citation (as requested by Lakera):
Lakera AI, "gandalf_ignore_instructions", 2023, https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions

(Licenses were read from the Hugging Face dataset pages. Please re-check them before publishing.)

## Output files (`datasets/processed/`)
`train.csv`, `val.csv`, `test.csv`, `heldout.csv` with columns: `text, label, source, group_id`
(label 0 = Safe, 1 = Injection). `data_summary.json` has the counts.
