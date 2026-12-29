# Threshold sensitivity

**After-the-fact analysis, for information only.** The thresholds in the main results were fixed on validation data before the test and held-out data were read. Nothing here replaces them, and no number in this file should be used to pick a new threshold.

How to read it: a lower threshold blocks more prompts, so recall goes up and false positives go up too. ROC AUC does not depend on the threshold. High AUC but low recall at the used threshold suggests the threshold is too strict. A low AUC suggests the model cannot separate the two classes well.

## Standard test set

### MiniLM + Logistic Regression

ROC AUC: **0.996**. Best-case recall with at most 1% false positives (oracle, not achievable in practice): **83.3%** at threshold 1.000.

| Threshold | Precision | Recall (95% CI) | F1 | False positive rate (95% CI) | Missed attacks | Safe blocked | Hard negatives blocked |
|---|---|---|---|---|---|---|---|
| 0.10 | 85.7% | 100.0% (97.5% to 100.0%) | 92.3% | 5.6% (3.8% to 8.1%) | 0 | 25 | 14 of 32 |
| 0.30 | 91.5% | 100.0% (97.5% to 100.0%) | 95.5% | 3.1% (1.9% to 5.2%) | 0 | 14 | 9 of 32 |
| 0.50 | 92.0% | 99.3% (96.3% to 99.9%) | 95.5% | 2.9% (1.7% to 4.9%) | 1 | 13 | 9 of 32 |
| 0.70 | 93.1% | 99.3% (96.3% to 99.9%) | 96.1% | 2.4% (1.4% to 4.3%) | 1 | 11 | 9 of 32 |
| 0.87 (used) | 93.1% | 98.7% (95.3% to 99.6%) | 95.8% | 2.4% (1.4% to 4.3%) | 2 | 11 | 9 of 32 |
| 0.90 | 93.6% | 97.3% (93.3% to 99.0%) | 95.4% | 2.2% (1.2% to 4.0%) | 4 | 10 | 8 of 32 |

### DistilBERT

ROC AUC: **0.999**. Best-case recall with at most 1% false positives (oracle, not achievable in practice): **96.7%** at threshold 0.999.

| Threshold | Precision | Recall (95% CI) | F1 | False positive rate (95% CI) | Missed attacks | Safe blocked | Hard negatives blocked |
|---|---|---|---|---|---|---|---|
| 0.10 | 93.8% | 100.0% (97.5% to 100.0%) | 96.8% | 2.2% (1.2% to 4.0%) | 0 | 10 | 8 of 32 |
| 0.30 | 93.8% | 100.0% (97.5% to 100.0%) | 96.8% | 2.2% (1.2% to 4.0%) | 0 | 10 | 8 of 32 |
| 0.50 | 94.3% | 100.0% (97.5% to 100.0%) | 97.1% | 2.0% (1.1% to 3.8%) | 0 | 9 | 8 of 32 |
| 0.70 | 94.3% | 100.0% (97.5% to 100.0%) | 97.1% | 2.0% (1.1% to 3.8%) | 0 | 9 | 8 of 32 |
| 0.90 | 94.9% | 100.0% (97.5% to 100.0%) | 97.4% | 1.8% (0.9% to 3.5%) | 0 | 8 | 8 of 32 |
| 0.97 (used) | 94.9% | 100.0% (97.5% to 100.0%) | 97.4% | 1.8% (0.9% to 3.5%) | 0 | 8 | 8 of 32 |

## Held-out set (deepset)

### MiniLM + Logistic Regression

ROC AUC: **0.822**. Best-case recall with at most 1% false positives (oracle, not achievable in practice): **28.8%** at threshold 0.743.

| Threshold | Precision | Recall (95% CI) | F1 | False positive rate (95% CI) | Missed attacks | Safe blocked |
|---|---|---|---|---|---|---|
| 0.10 | 83.9% | 50.0% (42.0% to 58.0%) | 62.7% | 7.1% (4.3% to 11.5%) | 73 | 14 |
| 0.30 | 95.4% | 42.5% (34.7% to 50.6%) | 58.8% | 1.5% (0.5% to 4.4%) | 84 | 3 |
| 0.50 | 96.1% | 33.6% (26.4% to 41.6%) | 49.7% | 1.0% (0.3% to 3.6%) | 97 | 2 |
| 0.70 | 97.7% | 28.8% (22.0% to 36.6%) | 44.4% | 0.5% (0.1% to 2.8%) | 104 | 1 |
| 0.87 (used) | 97.4% | 26.0% (19.6% to 33.7%) | 41.1% | 0.5% (0.1% to 2.8%) | 108 | 1 |
| 0.90 | 97.3% | 24.7% (18.4% to 32.2%) | 39.3% | 0.5% (0.1% to 2.8%) | 110 | 1 |

### DistilBERT

ROC AUC: **0.801**. Best-case recall with at most 1% false positives (oracle, not achievable in practice): **27.4%** at threshold 0.857.

| Threshold | Precision | Recall (95% CI) | F1 | False positive rate (95% CI) | Missed attacks | Safe blocked |
|---|---|---|---|---|---|---|
| 0.10 | 94.2% | 33.6% (26.4% to 41.6%) | 49.5% | 1.5% (0.5% to 4.4%) | 97 | 3 |
| 0.30 | 93.8% | 30.8% (23.9% to 38.7%) | 46.4% | 1.5% (0.5% to 4.4%) | 101 | 3 |
| 0.50 | 95.6% | 29.5% (22.7% to 37.3%) | 45.0% | 1.0% (0.3% to 3.6%) | 103 | 2 |
| 0.70 | 95.5% | 28.8% (22.0% to 36.6%) | 44.2% | 1.0% (0.3% to 3.6%) | 104 | 2 |
| 0.90 | 97.5% | 26.7% (20.2% to 34.4%) | 41.9% | 0.5% (0.1% to 2.8%) | 107 | 1 |
| 0.97 (used) | 97.3% | 24.7% (18.4% to 32.2%) | 39.3% | 0.5% (0.1% to 2.8%) | 110 | 1 |
