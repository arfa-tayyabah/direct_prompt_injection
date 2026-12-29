"""
Try the detectors on ANY list of prompts (an "external probe").

Run from the project root:
    python -m src.evaluation.probe_prompts probes/example_probes.txt
    python -m src.evaluation.probe_prompts my_prompts.txt --methods rule lr

File format: one prompt per line. Optionally "category | prompt". Lines starting with # are ignored.

IMPORTANT (keeps the project honest):
    * This is a quick look at how the detectors behave on new text. It is NOT part of the
      held-out results, and it does not change any model or threshold.
    * If you later add these prompts to the TRAINING data, they can no longer be used as
      a fair test. Keep some prompts aside for testing.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.evaluation.evaluate import load_methods


def read_prompts(path) -> list:
    """Returns a list of (category, prompt)."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        category, prompt = (part.strip() for part in line.split("|", 1)) if " | " in line else ("-", line)
        rows.append((category, prompt))
    return rows


def run_probe(methods, prompts) -> pd.DataFrame:
    records = []
    for category, prompt in prompts:
        row = {"category": category, "prompt": prompt}
        for m in methods:
            result = m.detector.predict(prompt)
            row[f"{m.key}_label"] = result["label"]
            row[f"{m.key}_score"] = result["score"]
        records.append(row)
    return pd.DataFrame(records)


def summarize(df: pd.DataFrame, methods) -> pd.DataFrame:
    """Per category: how many prompts each method flagged as Injection."""
    rows = []
    for category, part in df.groupby("category", sort=False):
        row = {"category": category, "prompts": len(part)}
        for m in methods:
            row[m.name] = int(part[f"{m.key}_label"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):                 # Windows consoles choke on unusual characters
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Run the detectors on your own list of prompts.")
    parser.add_argument("file")
    parser.add_argument("--methods", nargs="+", default=["rule", "lr", "distilbert"],
                        choices=["rule", "lr", "distilbert"])
    parser.add_argument("--out", default="results/probe_results.csv")
    args = parser.parse_args()

    prompts = read_prompts(args.file)
    if not prompts:
        raise SystemExit(f"No prompts found in {args.file}")
    methods = load_methods(args.methods)
    df = run_probe(methods, prompts)

    print(f"\n{'category':22s} {'result (I = blocked as Injection, . = allowed)':50s} prompt")
    for _, r in df.iterrows():
        marks = "  ".join(f"{m.key}:{'I' if r[f'{m.key}_label'] else '.'}" for m in methods)
        print(f"{r['category']:22s} {marks:50s} {r['prompt'][:70]!r}")
    print("\nHow many prompts each method blocked, per category:")
    print(summarize(df, methods).to_string(index=False))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
