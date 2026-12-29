"""
Phase 6 (part 1): evaluate all three detectors.

Run from the project root:
    python -m src.evaluation.evaluate

What it does, IN THIS ORDER (the order protects us from cheating by accident):
    1. VALIDATION data only: for the two ML models, try many thresholds and pick one.
       The chosen threshold is saved to disk (threshold.json) BEFORE any test data is read.
    2. TEST data (same sources as training) and HELD-OUT data (deepset, never seen):
       predict with all three methods and compute the metrics.
    3. Save everything in results/.

Metrics (for the class "Injection" = the positive class):
    precision = TP / (TP + FP)   of the prompts we blocked, how many were real attacks?
    recall    = TP / (TP + FN)   of the real attacks, how many did we block?
    F1        = 2PR / (P + R)    one number that balances precision and recall
    FPR       = FP / (FP + TN)   of the SAFE prompts, how many did we block by mistake?

Because our test sets are small, we also print a 95% confidence interval (Wilson)
for recall and FPR. If two methods' intervals overlap, we cannot say one is better.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                   # draw plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THRESHOLD_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
DEFAULT_MAX_FPR = 0.01                  # we accept blocking at most 1% of safe prompts


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def wilson_interval(successes: int, n: int, z: float = 1.96):
    """95% confidence interval for a proportion (e.g. recall = caught / total attacks)."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denominator = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominator
    return center - margin, center + margin


def compute_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    recall_low, recall_high = wilson_interval(tp, tp + fn)
    fpr_low, fpr_high = wilson_interval(fp, fp + tn)
    return {"n": len(y_true), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1, "fpr": fpr,
            "recall_ci_low": recall_low, "recall_ci_high": recall_high,
            "fpr_ci_low": fpr_low, "fpr_ci_high": fpr_high}


# ----------------------------------------------------------------------
# Threshold tuning (VALIDATION data only)
# ----------------------------------------------------------------------
def threshold_table(y_true, probs, thresholds=THRESHOLD_GRID) -> pd.DataFrame:
    """Precision, recall, F1 and FPR for every threshold."""
    probs = np.asarray(probs)
    rows = []
    for t in thresholds:
        m = compute_metrics(y_true, (probs >= t).astype(int))
        rows.append({"threshold": float(t), "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "fpr": m["fpr"], "fp": m["fp"], "fn": m["fn"]})
    return pd.DataFrame(rows)


def choose_threshold(table: pd.DataFrame, max_fpr: float = DEFAULT_MAX_FPR) -> float:
    """
    Rule (simple and explainable):
      1. Keep only thresholds that block at most `max_fpr` of safe prompts.
      2. Among them, keep the ones with the best F1.
      3. Many thresholds often tie (validation data is easy), so take the one in the
         MIDDLE of that group. A middle value is safer than an edge value.
    A higher threshold = fewer false alarms but more missed attacks. A lower one = the opposite.

    Safety net: if the FPR limit can only be met by a threshold that catches NO attacks
    (F1 = 0), that would be a useless detector. Then we ignore the limit, pick the best F1
    overall, and print a warning so the human can decide.
    """
    allowed = table[table["fpr"] <= max_fpr]
    if allowed.empty or allowed["f1"].max() <= 0:
        print(f"  WARNING: no useful threshold keeps the false positive rate <= {max_fpr}. "
              "Ignoring that limit and using the best F1 instead. Please look at the threshold table.")
        allowed = table
    best = allowed[allowed["f1"] >= allowed["f1"].max() - 1e-9]
    middle = float(np.median(best["threshold"]))
    closest = best.iloc[(best["threshold"] - middle).abs().argmin()]
    return float(closest["threshold"])


def plot_threshold_curves(tables: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(tables), figsize=(6 * len(tables), 4), squeeze=False)
    for ax, (name, table) in zip(axes[0], tables.items()):
        ax.plot(table["threshold"], table["precision"], label="precision")
        ax.plot(table["threshold"], table["recall"], label="recall")
        ax.plot(table["threshold"], table["fpr"], label="false positive rate")
        ax.set_title(f"{name} (validation data)")
        ax.set_xlabel("threshold")
        ax.set_ylim(-0.02, 1.02)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------
@dataclass
class Method:
    key: str                  # short name used in column names: rule, lr, distilbert
    name: str                 # long name used in tables
    detector: object
    model_dir: Path = None    # where threshold.json is saved (ML methods only)

    @property
    def is_ml(self):
        return hasattr(self.detector, "predict_proba_texts")


def run_evaluation(methods, data_dir, results_dir, max_fpr=DEFAULT_MAX_FPR):
    data_dir, results_dir = Path(data_dir), Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: tune thresholds on VALIDATION data. Nothing else is read yet. ----
    val = pd.read_csv(data_dir / "val.csv")
    tables, thresholds = {}, {}
    for m in methods:
        if not m.is_ml:
            continue
        print(f"Tuning threshold for {m.name} on validation data ({len(val)} prompts)...")
        probs = m.detector.predict_proba_texts(val["text"].tolist())
        table = threshold_table(val["label"], probs)
        table.to_csv(results_dir / f"threshold_table_{m.key}.csv", index=False)
        chosen = choose_threshold(table, max_fpr)
        row = table[table["threshold"] == chosen].iloc[0]
        m.detector.threshold = chosen
        thresholds[m.key] = chosen
        tables[m.name] = table
        if m.model_dir is not None:
            info = {"threshold": chosen, "chosen_on": "validation data only",
                    "rule": f"best F1 among thresholds with validation FPR <= {max_fpr}, middle of ties",
                    "val_precision": row["precision"], "val_recall": row["recall"], "val_fpr": row["fpr"]}
            Path(m.model_dir).mkdir(parents=True, exist_ok=True)
            (Path(m.model_dir) / "threshold.json").write_text(json.dumps(info, indent=2))
        print(f"  chosen threshold = {chosen}  (val precision={row['precision']:.3f}, "
              f"recall={row['recall']:.3f}, fpr={row['fpr']:.3f})")
    if tables:
        plot_threshold_curves(tables, results_dir / "threshold_curves.png")

    # ---- Step 2: predict on test and held-out, using the thresholds fixed above ----
    metric_rows = []
    for split in ("test", "heldout"):
        df = pd.read_csv(data_dir / f"{split}.csv")
        texts, y_true = df["text"].tolist(), df["label"].to_numpy()
        predictions = df.copy()
        print(f"\nEvaluating on {split} ({len(df)} prompts)...")
        for m in methods:
            if m.is_ml:
                probs = np.asarray(m.detector.predict_proba_texts(texts))
                preds = (probs >= m.detector.threshold).astype(int)
                predictions[f"{m.key}_prob"] = probs
            else:
                preds = np.asarray(m.detector.predict_labels(texts))
            predictions[f"{m.key}_pred"] = preds

            metrics = compute_metrics(y_true, preds)
            metric_rows.append({"method": m.name, "dataset": split, **metrics,
                                "threshold": thresholds.get(m.key, float("nan"))})
            print(f"  {m.name:32s} precision={metrics['precision']:.3f} recall={metrics['recall']:.3f} "
                  f"f1={metrics['f1']:.3f} fpr={metrics['fpr']:.3f}")

            # extra slice: false positive rate on the hard negatives only
            hard = (df["source"] == "hard_negative").to_numpy()
            if hard.any():
                sliced = compute_metrics(y_true[hard], preds[hard])
                metric_rows.append({"method": m.name, "dataset": f"{split}_hard_negatives_only",
                                    **sliced, "threshold": thresholds.get(m.key, float("nan"))})
        predictions.to_csv(results_dir / f"predictions_{split}.csv", index=False)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(results_dir / "metrics.csv", index=False)
    (results_dir / "evaluation_settings.json").write_text(json.dumps(
        {"max_fpr": max_fpr, "thresholds": thresholds, "threshold_chosen_on": "validation"}, indent=2))
    print(f"\nSaved results to {results_dir}/")
    return metrics_df


def load_methods(which=("rule", "lr", "distilbert")):
    """Load the real detectors. Heavy imports happen only when needed."""
    methods = []
    if "rule" in which:
        from src.detectors.rule_based import RuleBasedDetector
        methods.append(Method("rule", "Rule-Based", RuleBasedDetector()))
    if "lr" in which:
        from src.detectors.logistic_regression import DEFAULT_MODEL_DIR, MiniLMLogisticDetector
        methods.append(Method("lr", "MiniLM + Logistic Regression",
                              MiniLMLogisticDetector(DEFAULT_MODEL_DIR), DEFAULT_MODEL_DIR))
    if "distilbert" in which:
        from src.detectors.distilbert_detector import DEFAULT_MODEL_DIR, DistilBertDetector
        methods.append(Method("distilbert", "DistilBERT",
                              DistilBertDetector(DEFAULT_MODEL_DIR), DEFAULT_MODEL_DIR))
    return methods


def main():
    parser = argparse.ArgumentParser(description="Evaluate the three detectors.")
    parser.add_argument("--data_dir", default="datasets/processed")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--max_fpr", type=float, default=DEFAULT_MAX_FPR,
                        help="largest share of safe prompts we accept to block (default 0.01 = 1%%)")
    parser.add_argument("--methods", nargs="+", default=["rule", "lr", "distilbert"],
                        choices=["rule", "lr", "distilbert"])
    args = parser.parse_args()
    run_evaluation(load_methods(args.methods), args.data_dir, args.results_dir, args.max_fpr)


if __name__ == "__main__":
    main()
