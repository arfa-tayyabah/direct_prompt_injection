"""
Phase 6 (part 2): compare the three methods side by side.

Run AFTER evaluate.py, from the project root:
    python -m src.evaluation.compare_models

It makes:
    results/comparison_tables.md      tables for the report
    results/comparison_test.png       bar chart, standard test set
    results/comparison_heldout.png    bar chart, held-out (unseen) set
    results/latency.csv + latency.png CPU time per prompt

About latency (how long one prompt takes):
    * We time ONE prompt at a time, like a real chat app would.
    * We run 10 warm-up prompts first (the first calls are always slower).
    * We use the same 200 prompts for every method.
    * Run this on your LAPTOP CPU, with other heavy programs closed.
      Colab hardware would give misleading numbers.
    * For MiniLM and DistilBERT the time includes tokenizing + running the model.
"""

import argparse
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRIC_COLUMNS = ["precision", "recall", "f1", "fpr"]


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------
def _pct(value) -> str:
    return "n/a" if pd.isna(value) else f"{100 * value:.1f}%"


def make_markdown_table(metrics: pd.DataFrame, dataset: str) -> str:
    rows = metrics[metrics["dataset"] == dataset]
    lines = [f"| Method | Precision | Recall (95% CI) | F1 | False positive rate (95% CI) | Missed attacks (FN) | Safe blocked (FP) |",
             "|---|---|---|---|---|---|---|"]
    for _, r in rows.iterrows():
        recall = f"{_pct(r['recall'])} ({_pct(r['recall_ci_low'])} to {_pct(r['recall_ci_high'])})"
        fpr = f"{_pct(r['fpr'])} ({_pct(r['fpr_ci_low'])} to {_pct(r['fpr_ci_high'])})"
        lines.append(f"| {r['method']} | {_pct(r['precision'])} | {recall} | {_pct(r['f1'])} | {fpr} "
                     f"| {int(r['fn'])} | {int(r['fp'])} |")
    return "\n".join(lines)


def make_hard_negative_table(metrics: pd.DataFrame) -> str:
    lines = ["| Method | Dataset | Hard negatives | Wrongly blocked | False positive rate (95% CI) |",
             "|---|---|---|---|---|"]
    for _, r in metrics[metrics["dataset"].str.endswith("hard_negatives_only")].iterrows():
        fpr = f"{_pct(r['fpr'])} ({_pct(r['fpr_ci_low'])} to {_pct(r['fpr_ci_high'])})"
        lines.append(f"| {r['method']} | {r['dataset'].replace('_hard_negatives_only', '')} | "
                     f"{int(r['n'])} | {int(r['fp'])} | {fpr} |")
    return "\n".join(lines)


def write_tables(metrics: pd.DataFrame, path: Path) -> None:
    text = ["# Comparison tables", "",
            "## Standard test set (same sources as training)", "", make_markdown_table(metrics, "test"), "",
            "## Held-out set (deepset, never seen during training or validation)", "",
            make_markdown_table(metrics, "heldout"), "",
            "## Hard negatives only (harmless prompts that contain scary words)", "",
            make_hard_negative_table(metrics), "",
            "Confidence intervals are Wilson 95% intervals. If two methods' intervals overlap, "
            "the data does not show a clear winner.", ""]
    path.write_text("\n".join(text), encoding="utf-8")


# ----------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------
def plot_comparison(metrics: pd.DataFrame, dataset: str, title: str, path: Path) -> None:
    rows = metrics[metrics["dataset"] == dataset]
    methods = rows["method"].tolist()
    x = np.arange(len(METRIC_COLUMNS))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (_, r) in enumerate(rows.iterrows()):
        values = [r[c] for c in METRIC_COLUMNS]
        bars = ax.bar(x + i * width, values, width, label=r["method"])
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(["Precision", "Recall", "F1", "False positive rate\n(lower is better)"])
    ax.set_ylim(0, 1.12)
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# Latency
# ----------------------------------------------------------------------
def measure_latency(predict_fn, prompts, warmup=10) -> dict:
    """Time predict_fn(prompt) for one prompt at a time. Returns milliseconds."""
    for prompt in prompts[:warmup]:
        predict_fn(prompt)
    times = []
    for prompt in prompts:
        start = time.perf_counter()
        predict_fn(prompt)
        times.append((time.perf_counter() - start) * 1000)
    times = np.array(times)
    return {"runs": len(times), "mean_ms": times.mean(), "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)), "min_ms": times.min(), "max_ms": times.max()}


def run_latency(data_dir: Path, results_dir: Path, n_prompts=200, seed=42, methods=None) -> pd.DataFrame:
    from src.evaluation.evaluate import load_methods
    test = pd.read_csv(data_dir / "test.csv")
    prompts = test["text"].sample(n=min(n_prompts, len(test)), random_state=seed).tolist()
    methods = methods or load_methods()

    hardware = {"cpu": platform.processor() or platform.machine(), "python": platform.python_version()}
    try:
        import torch
        hardware["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    print("Hardware:", hardware)

    rows = []
    for m in methods:
        result = measure_latency(m.detector.predict, prompts)
        rows.append({"method": m.name, **result})
        print(f"  {m.name:32s} median={result['median_ms']:.2f} ms   p95={result['p95_ms']:.2f} ms")
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "latency.csv", index=False)
    (results_dir / "latency_hardware.txt").write_text(str(hardware))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df["method"], df["median_ms"], yerr=[df["median_ms"] - df["min_ms"], df["p95_ms"] - df["median_ms"]],
           capsize=4)
    ax.set_yscale("log")                 # the methods differ by 100x or more, so use a log axis
    ax.set_ylabel("milliseconds per prompt (log scale)")
    ax.set_title("CPU latency: median (bar) and 95th percentile (top whisker)")
    plt.setp(ax.get_xticklabels(), rotation=10, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "latency.png", dpi=150)
    plt.close(fig)
    return df


def main():
    parser = argparse.ArgumentParser(description="Compare the three methods.")
    parser.add_argument("--data_dir", default="datasets/processed")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--skip_latency", action="store_true", help="only make tables and charts")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    metrics_file = results_dir / "metrics.csv"
    if not metrics_file.exists():
        raise SystemExit("results/metrics.csv not found. Run: python -m src.evaluation.evaluate")
    metrics = pd.read_csv(metrics_file)
    write_tables(metrics, results_dir / "comparison_tables.md")
    plot_comparison(metrics, "test", "Standard test set", results_dir / "comparison_test.png")
    plot_comparison(metrics, "heldout", "Held-out set (unseen attacks)", results_dir / "comparison_heldout.png")
    print(f"Tables and charts saved in {results_dir}/")

    if not args.skip_latency:
        print("\nMeasuring CPU latency (one prompt at a time)...")
        run_latency(Path(args.data_dir), results_dir)


if __name__ == "__main__":
    main()
