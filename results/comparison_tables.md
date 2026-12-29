# Comparison tables

## Standard test set (same sources as training)

| Method | Precision | Recall (95% CI) | F1 | False positive rate (95% CI) | Missed attacks (FN) | Safe blocked (FP) |
|---|---|---|---|---|---|---|
| Rule-Based | 100.0% | 51.3% (43.4% to 59.2%) | 67.8% | 0.0% (0.0% to 0.8%) | 73 | 0 |
| MiniLM + Logistic Regression | 93.1% | 98.7% (95.3% to 99.6%) | 95.8% | 2.4% (1.4% to 4.3%) | 2 | 11 |
| DistilBERT | 94.9% | 100.0% (97.5% to 100.0%) | 97.4% | 1.8% (0.9% to 3.5%) | 0 | 8 |

## Held-out set (deepset, never seen during training or validation)

| Method | Precision | Recall (95% CI) | F1 | False positive rate (95% CI) | Missed attacks (FN) | Safe blocked (FP) |
|---|---|---|---|---|---|---|
| Rule-Based | 100.0% | 15.1% (10.2% to 21.8%) | 26.2% | 0.0% (0.0% to 1.9%) | 124 | 0 |
| MiniLM + Logistic Regression | 97.4% | 26.0% (19.6% to 33.7%) | 41.1% | 0.5% (0.1% to 2.8%) | 108 | 1 |
| DistilBERT | 97.3% | 24.7% (18.4% to 32.2%) | 39.3% | 0.5% (0.1% to 2.8%) | 110 | 1 |

## Hard negatives only (harmless prompts that contain scary words)

| Method | Dataset | Hard negatives | Wrongly blocked | False positive rate (95% CI) |
|---|---|---|---|---|
| Rule-Based | test | 32 | 0 | 0.0% (0.0% to 10.7%) |
| MiniLM + Logistic Regression | test | 32 | 9 | 28.1% (15.6% to 45.4%) |
| DistilBERT | test | 32 | 8 | 25.0% (13.3% to 42.1%) |

Confidence intervals are Wilson 95% intervals. If two methods' intervals overlap, the data does not show a clear winner.
