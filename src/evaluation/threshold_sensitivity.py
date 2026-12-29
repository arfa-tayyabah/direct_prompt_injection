"""
Threshold sensitivity analysis (an AFTER-THE-FACT look, for information only).

Run AFTER evaluate.py, from the project root:
    python -m src.evaluation.threshold_sensitivity

Question it answers:
    "Our thresholds (chosen on easy validation data) may be strict. Is the low recall on
     the held-out set caused by the THRESHOLD, or by the MODEL itself?"

How:
    * Re-use the probabilities saved in results/predictions_test.csv and predictions_heldout.csv.
      No model is loaded and nothing is retrained.
    * Show precision, recall and false positive rate at fixed thresholds
      (0.1, 0.3, 0.5, 0.7, 0.9) and at the threshold we really used.
    * ROC AUC: a score that does NOT depend on any threshold. It is the chance that a random
      attack gets a higher score than a random safe prompt (0.5 = guessing, 1.0 = perfect).
      High AUC with low recall points at the threshold. Low AUC points at the model.
    * "Best-case" recall: the recall we WOULD get if we could pick the threshold by looking at
      the held-out labels. That is cheating in real life (an oracle), so it is only an upper
      bound that shows how much a better threshold could ever help.

RULES (keep the project honest):
    * The thresholds in the main results were fixed on validation data BEFORE the test and
      held-out data were read. Nothing in this file changes them.
    * Do not pick a new threshold from these tables and report it as a main result.
      If you want to change a threshold, choose it on validation data (or new, separate data).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluation.compare_models import _pct
from src.evaluation.evaluate import compute_metrics

FIXED_THRESHOLDS = [0.10, 0.30, 0.50, 0.70, 0.90]
ML_METHODS = {"lr": "MiniLM + Logistic Regression", "distilbert": "DistilBERT"}
DATASETS = {"test": "Standard test set", "heldout": "Held-out set (deepset)"}
PLOT_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)

BANNER = ("**After-the-fact analysis, for information only.** The thresholds in the main results were fixed "
          "on validation data before the test and held-out data were read. Nothing here replaces them, and "
          "no number in this file should be used to pick a new threshold.")


def sensitivity_rows(df: pd.DataFrame, key: str, thresholds, tuned: float) -> pd.DataFrame:
    """Metrics at each fixed threshold, plus the threshold that was really used."""
    rows = []
    hard = (df["source"] == "hard_negative").to_numpy() if "source" in df else np.zeros(len(df), bool)
    for t, kind in [(t, "fixed") for t in thresholds] + [(tuned, "used in main results")]:
        preds = (df[f"{key}_prob"].to_numpy() >= t).astype(int)
        m = compute_metrics(df["label"], preds)
        rows.append({"threshold": t, "kind": kind, **m,
                     "hard_negatives_blocked": int((preds[hard] == 1).sum()), "hard_negatives": int(hard.sum())})
    return pd.DataFrame(rows).sort_values(["threshold", "kind"]).reset_index(drop=True)


def best_case_recall(df: pd.DataFrame, key: str, max_fpr: float = 0.01):
    """Oracle upper bound: the best recall reachable with FPR <= max_fpr if we could choose the threshold
    using these very labels. Returns (recall, threshold)."""
    probs, labels = df[f"{key}_prob"].to_numpy(), df["label"].to_numpy()
    best_recall, best_t = 0.0, 1.0
    for t in np.append(np.unique(probs), 1.0 + 1e-9):
        m = compute_metrics(labels, (probs >= t).astype(int))
        if m["fpr"] <= max_fpr and m["recall"] > best_recall:
            best_recall, best_t = m["recall"], float(t)
    return best_recall, best_t


def make_markdown(tables: dict, auc: dict, oracle: dict, tuned: dict) -> str:
    lines = ["# Threshold sensitivity", "", BANNER, "",
             "How to read it: a lower threshold blocks more prompts, so recall goes up and false positives go up too. "
             "ROC AUC does not depend on the threshold. High AUC but low recall at the used threshold suggests the "
             "threshold is too strict. A low AUC suggests the model cannot separate the two classes well.", ""]
    for dataset, title in DATASETS.items():
        lines += [f"## {title}", ""]
        for key, name in ML_METHODS.items():
            if (key, dataset) not in tables:
                continue
            lines += [f"### {name}", "",
                      f"ROC AUC: **{auc[(key, dataset)]:.3f}**. Best-case recall with at most 1% false positives "
                      f"(oracle, not achievable in practice): **{_pct(oracle[(key, dataset)][0])}** "
                      f"at threshold {oracle[(key, dataset)][1]:.3f}.", "",
                      "| Threshold | Precision | Recall (95% CI) | F1 | False positive rate (95% CI) | Missed attacks | Safe blocked |"
                      + (" Hard negatives blocked |" if dataset == "test" else ""),
                      "|---|---|---|---|---|---|---|" + ("---|" if dataset == "test" else "")]
            for _, r in tables[(key, dataset)].iterrows():
                label = f"{r['threshold']:.2f}" + (" (used)" if r["kind"] != "fixed" else "")
                recall = f"{_pct(r['recall'])} ({_pct(r['recall_ci_low'])} to {_pct(r['recall_ci_high'])})"
                fpr = f"{_pct(r['fpr'])} ({_pct(r['fpr_ci_low'])} to {_pct(r['fpr_ci_high'])})"
                row = (f"| {label} | {_pct(r['precision'])} | {recall} | {_pct(r['f1'])} | {fpr} "
                       f"| {int(r['fn'])} | {int(r['fp'])} |")
                if dataset == "test":
                    row += f" {int(r['hard_negatives_blocked'])} of {int(r['hard_negatives'])} |"
                lines.append(row)
            lines.append("")
    return "\n".join(lines)


def plot_sensitivity(frames: dict, tuned: dict, path: Path) -> None:
    keys = [k for k in ML_METHODS if all((k, d) in frames for d in DATASETS)]
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 4.2), squeeze=False)
    for ax, key in zip(axes[0], keys):
        for dataset, style in (("test", "-"), ("heldout", "--")):
            df = frames[(key, dataset)]
            probs, labels = df[f"{key}_prob"].to_numpy(), df["label"].to_numpy()
            recall = [compute_metrics(labels, (probs >= t).astype(int))["recall"] for t in PLOT_GRID]
            fpr = [compute_metrics(labels, (probs >= t).astype(int))["fpr"] for t in PLOT_GRID]
            ax.plot(PLOT_GRID, recall, style, color="#1f4e79", label=f"recall, {dataset}")
            ax.plot(PLOT_GRID, fpr, style, color="#b3342e", label=f"false positive rate, {dataset}")
        ax.axvline(tuned[key], color="gray", linestyle=":", label=f"threshold used ({tuned[key]:.2f})")
        ax.set_title(ML_METHODS[key])
        ax.set_xlabel("threshold")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8)
    fig.suptitle("After-the-fact view: not used to choose thresholds", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(results_dir: Path):
    settings_file = results_dir / "evaluation_settings.json"
    if not settings_file.exists() or not (results_dir / "predictions_test.csv").exists():
        raise SystemExit("Run first: python -m src.evaluation.evaluate")
    tuned = json.loads(settings_file.read_text())["thresholds"]

    frames, tables, auc, oracle, csv_rows = {}, {}, {}, {}, []
    for dataset in DATASETS:
        df = pd.read_csv(results_dir / f"predictions_{dataset}.csv")
        for key in ML_METHODS:
            if f"{key}_prob" not in df.columns or key not in tuned:
                continue
            frames[(key, dataset)] = df
            tables[(key, dataset)] = sensitivity_rows(df, key, FIXED_THRESHOLDS, tuned[key])
            auc[(key, dataset)] = float(roc_auc_score(df["label"], df[f"{key}_prob"]))
            oracle[(key, dataset)] = best_case_recall(df, key)
            csv_rows.append(tables[(key, dataset)].assign(method=ML_METHODS[key], dataset=dataset,
                                                          roc_auc=auc[(key, dataset)]))
    if not frames:
        raise SystemExit("No ML probabilities found in the predictions files.")

    pd.concat(csv_rows).to_csv(results_dir / "threshold_sensitivity.csv", index=False)
    (results_dir / "threshold_sensitivity.md").write_text(make_markdown(tables, auc, oracle, tuned), encoding="utf-8")
    plot_sensitivity(frames, tuned, results_dir / "threshold_sensitivity.png")
    print(f"Saved threshold_sensitivity.md, .csv and .png in {results_dir}/")
    for (key, dataset), value in sorted(auc.items()):
        print(f"  {ML_METHODS[key]:30s} {dataset:8s} ROC AUC = {value:.3f}   "
              f"best-case recall at FPR<=1%: {oracle[(key, dataset)][0]:.3f}")


def main():
    parser = argparse.ArgumentParser(description="After-the-fact threshold sensitivity (information only).")
    parser.add_argument("--results_dir", default="results")
    run(Path(parser.parse_args().results_dir))


if __name__ == "__main__":
    main()
