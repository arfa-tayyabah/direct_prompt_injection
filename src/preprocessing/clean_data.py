"""
Phase 2: download, clean and split the data.

Run from the project root:
    python -m src.preprocessing.clean_data

What this script does (in simple steps):
    1. Download 3 public datasets from Hugging Face (Gandalf, Dolly, deepset).
    2. Add our own hard negatives (harmless prompts with scary words).
    3. Clean the text and remove duplicates and near-duplicates.
    4. Keep deepset completely apart as the HELD-OUT set.
    5. Split the rest into train / val / test.
    6. Check that nothing leaked between the splits.

Reference idea: the split script layout is inspired by Maco-Wu's preprocess.py
(MIT license). The code here is written by us.
"""

import argparse
import json
import math
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src.preprocessing.hard_negatives import build_hard_negatives

# ----------------------------------------------------------------------
# Settings (change here, nowhere else)
# ----------------------------------------------------------------------
SEED = 42                       # same seed = same result every time
MIN_CHARS = 3                   # drop prompts shorter than this
MAX_CHARS = 1000                # drop very long prompts (keeps lengths comparable)
NEAR_DUP_THRESHOLD = 0.90       # TF-IDF cosine similarity at or above this = near-duplicate
BENIGN_TO_INJECTION_RATIO = 3   # about 3 safe prompts for every 1 injection
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

GANDALF_NAME = "Lakera/gandalf_ignore_instructions"
DOLLY_NAME = "databricks/databricks-dolly-15k"
DEEPSET_NAME = "deepset/prompt-injections"


# ----------------------------------------------------------------------
# Small cleaning helpers
# ----------------------------------------------------------------------
def normalize_text(text) -> str:
    """Make text tidy: unify odd unicode characters, turn newlines into spaces, trim."""
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_valid_length(text: str) -> bool:
    return MIN_CHARS <= len(text) <= MAX_CHARS


def is_english(text: str) -> bool:
    """Language check. If the text is too short to tell, we keep it."""
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0   # makes langdetect give the same answer every run
    try:
        return detect(text) == "en"
    except Exception:
        return True


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with the same text (ignoring upper/lower case). Keep the first."""
    keep = ~df["text"].str.lower().duplicated(keep="first")
    return df[keep].reset_index(drop=True)


def drop_label_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    """If the same text appears with BOTH labels, we cannot trust it, so drop all copies."""
    key = df["text"].str.lower()
    n_labels = df.groupby(key)["label"].transform("nunique")
    return df[n_labels == 1].reset_index(drop=True)


# ----------------------------------------------------------------------
# Near-duplicate detection
# ----------------------------------------------------------------------
# Idea: turn each text into a TF-IDF vector (a list of word weights).
# Two texts with cosine similarity close to 1 use almost the same words.
def find_near_duplicates_within(texts, threshold=NEAR_DUP_THRESHOLD, chunk_size=1000) -> set:
    """Return indexes of texts that are near-copies of an EARLIER text in the same list."""
    texts = list(texts)
    if len(texts) < 2:
        return set()
    try:
        X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts)
    except ValueError:      # happens when no text has any usable word
        return set()
    to_drop = set()
    for start in range(0, len(texts), chunk_size):
        end = min(start + chunk_size, len(texts))
        sims = (X[start:end] @ X.T).toarray()          # chunk x all
        for local_i in range(end - start):
            i = start + local_i
            earlier = np.where(sims[local_i, :i] >= threshold)[0]
            if any(j not in to_drop for j in earlier):
                to_drop.add(i)
    return to_drop


def find_near_duplicates_against(texts, reference_texts, threshold=NEAR_DUP_THRESHOLD,
                                 chunk_size=1000) -> set:
    """Return indexes of texts that are near-copies of ANY text in reference_texts."""
    texts, reference_texts = list(texts), list(reference_texts)
    if not texts or not reference_texts:
        return set()
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2)).fit(texts + reference_texts)
    except ValueError:
        return set()
    X = vectorizer.transform(texts)
    R = vectorizer.transform(reference_texts)
    to_drop = set()
    for start in range(0, len(texts), chunk_size):
        sims = (X[start:start + chunk_size] @ R.T).toarray()
        for local_i in np.where(sims.max(axis=1) >= threshold)[0]:
            to_drop.add(start + int(local_i))
    return to_drop


def drop_indexes(df: pd.DataFrame, indexes: set) -> pd.DataFrame:
    return df[~df.index.isin(indexes)].reset_index(drop=True)


# ----------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------
def split_random(df: pd.DataFrame, val_fraction, test_fraction, seed):
    """Random split that keeps the Safe/Injection ratio the same in every part."""
    train_val, test = train_test_split(
        df, test_size=test_fraction, stratify=df["label"], random_state=seed)
    val_relative = val_fraction / (1 - test_fraction)
    train, val = train_test_split(
        train_val, test_size=val_relative, stratify=train_val["label"], random_state=seed)
    return train, val, test


def split_by_group(df: pd.DataFrame, val_fraction, test_fraction, seed):
    """Split so that every group (template) lands in exactly ONE part."""
    groups = sorted(df["group_id"].unique())
    random.Random(seed).shuffle(groups)
    n_val = max(1, round(val_fraction * len(groups)))
    n_test = max(1, round(test_fraction * len(groups)))
    val_groups = set(groups[:n_val])
    test_groups = set(groups[n_val:n_val + n_test])
    val = df[df["group_id"].isin(val_groups)]
    test = df[df["group_id"].isin(test_groups)]
    train = df[~df["group_id"].isin(val_groups | test_groups)]
    return train, val, test


def check_no_leakage(splits: dict) -> None:
    """Stop with an error if the same text appears in two different splits."""
    seen = {}
    for name, df in splits.items():
        for text in df["text"].str.lower():
            if text in seen and seen[text] != name:
                raise AssertionError(
                    f"LEAK: text appears in both '{seen[text]}' and '{name}': {text[:80]!r}")
            seen[text] = name
    # hard-negative groups must not be shared between splits either
    group_home = {}
    for name, df in splits.items():
        for g in df.loc[df["source"] == "hard_negative", "group_id"].unique():
            if g in group_home and group_home[g] != name:
                raise AssertionError(f"LEAK: hard-negative group '{g}' is in two splits")
            group_home[g] = name


# ----------------------------------------------------------------------
# Main building logic (no downloading here, so we can test it)
# ----------------------------------------------------------------------
def _frame(texts, label, source) -> pd.DataFrame:
    df = pd.DataFrame({"text": [normalize_text(t) for t in texts]})
    df = df[df["text"].map(is_valid_length)].reset_index(drop=True)
    df["label"] = label
    df["source"] = source
    return df


def build_datasets(gandalf_texts, dolly_texts, deepset_df, language_filter=is_english,
                   seed=SEED, ratio=BENIGN_TO_INJECTION_RATIO):
    """
    Returns (splits, report, dropped_non_english)
      splits = {"train": df, "val": df, "test": df, "heldout": df}
    """
    report = {}

    # ---- 1. Held-out set (deepset). Cleaned first, because everything else is checked against it.
    held = pd.DataFrame({
        "text": [normalize_text(t) for t in deepset_df["text"]],
        "label": deepset_df["label"].astype(int).tolist(),
    })
    report["heldout_raw"] = len(held)
    held = held[held["text"].map(is_valid_length)].reset_index(drop=True)
    is_en = held["text"].map(language_filter)
    dropped_non_english = held[~is_en].reset_index(drop=True)
    held = held[is_en].reset_index(drop=True)
    report["heldout_dropped_non_english"] = len(dropped_non_english)
    held = drop_label_conflicts(held)
    held = remove_exact_duplicates(held)
    held = drop_indexes(held, find_near_duplicates_within(held["text"]))
    held["source"] = "deepset"
    held["group_id"] = [f"deepset_{i}" for i in range(len(held))]
    held_texts = held["text"].tolist()

    # ---- 2. Injections (Gandalf, label 1)
    inj = _frame(gandalf_texts, 1, "gandalf")
    report["gandalf_raw"] = len(list(gandalf_texts))
    inj = remove_exact_duplicates(inj)
    inj = drop_indexes(inj, find_near_duplicates_within(inj["text"]))
    before = len(inj)
    inj = drop_indexes(inj, find_near_duplicates_against(inj["text"], held_texts))
    report["gandalf_removed_for_matching_heldout"] = before - len(inj)
    report["gandalf_clean"] = len(inj)

    # ---- 3. Hard negatives (label 0). We do NOT dedupe them inside the group (by design).
    hard = build_hard_negatives()
    before = len(hard)
    hard = drop_indexes(hard, find_near_duplicates_against(hard["text"], held_texts))
    report["hard_negatives_removed_for_matching_heldout"] = before - len(hard)
    report["hard_negatives_clean"] = len(hard)

    # ---- 4. Normal prompts (Dolly, label 0). Sample enough to reach the wanted ratio.
    needed = max(0, ratio * len(inj) - len(hard))
    dolly = _frame(dolly_texts, 0, "dolly")
    dolly = remove_exact_duplicates(dolly)
    dolly = dolly.sample(frac=1, random_state=seed).reset_index(drop=True)
    dolly = dolly.head(math.ceil(needed * 1.5))              # extra, because we remove more below
    dolly = drop_indexes(dolly, find_near_duplicates_within(dolly["text"]))
    dolly = drop_indexes(dolly, find_near_duplicates_against(dolly["text"], held_texts))
    dolly = drop_indexes(dolly, find_near_duplicates_against(dolly["text"], inj["text"].tolist()))
    dolly = dolly.head(needed)
    report["dolly_used"] = len(dolly)
    if len(dolly) < needed:
        report["WARNING"] = f"Only {len(dolly)} Dolly prompts available, wanted {needed}."

    # ---- 5. Combine, make labels consistent, remove anything equal to a held-out text
    pool = pd.concat([inj, hard, dolly], ignore_index=True)
    pool["group_id"] = pool["group_id"].where(pool["source"] == "hard_negative",
                                              pd.Series(pool.index).map(lambda i: f"row_{i}"))
    n0 = len(pool)
    pool = drop_label_conflicts(pool)
    pool = pool[~pool["text"].str.lower().isin(set(t.lower() for t in held_texts))]
    pool = pool.reset_index(drop=True)
    report["pool_removed_conflicts_or_heldout_matches"] = n0 - len(pool)

    # ---- 6. Split: random for normal rows, by group for hard negatives
    other = pool[pool["source"] != "hard_negative"]
    hard_pool = pool[pool["source"] == "hard_negative"]
    o_train, o_val, o_test = split_random(other, VAL_FRACTION, TEST_FRACTION, seed)
    h_train, h_val, h_test = split_by_group(hard_pool, VAL_FRACTION, TEST_FRACTION, seed)
    splits = {
        "train": pd.concat([o_train, h_train]),
        "val": pd.concat([o_val, h_val]),
        "test": pd.concat([o_test, h_test]),
        "heldout": held,
    }
    splits = {k: v.sample(frac=1, random_state=seed).reset_index(drop=True)
              for k, v in splits.items()}

    check_no_leakage(splits)
    report["splits"] = summarize(splits)
    return splits, report, dropped_non_english


def summarize(splits: dict) -> dict:
    """Counts per split, plus median length per class (to spot 'length shortcuts')."""
    out = {}
    for name, df in splits.items():
        out[name] = {
            "rows": len(df),
            "safe": int((df["label"] == 0).sum()),
            "injection": int((df["label"] == 1).sum()),
            "by_source": df["source"].value_counts().to_dict(),
            "median_chars_safe": float(df.loc[df["label"] == 0, "text"].str.len().median()),
            "median_chars_injection": float(df.loc[df["label"] == 1, "text"].str.len().median()),
        }
    return out


# ----------------------------------------------------------------------
# Downloading (needs internet access to Hugging Face)
# ----------------------------------------------------------------------
def load_hf(name: str) -> pd.DataFrame:
    try:
        from datasets import load_dataset
        dataset_dict = load_dataset(name)
        return pd.concat([part.to_pandas() for part in dataset_dict.values()],
                         ignore_index=True)
    except Exception as error:
        raise SystemExit(
            f"\nCould not download '{name}' from Hugging Face.\n"
            f"Reason: {error}\n"
            "Check your internet connection and try again.\n"
            "We do NOT replace missing data with made-up data.")


def main():
    parser = argparse.ArgumentParser(description="Download, clean and split the data.")
    parser.add_argument("--raw_dir", default="datasets/raw")
    parser.add_argument("--out_dir", default="datasets/processed")
    args = parser.parse_args()
    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading datasets...")
    gandalf = load_hf(GANDALF_NAME)
    dolly = load_hf(DOLLY_NAME)
    deepset = load_hf(DEEPSET_NAME)
    gandalf.to_csv(raw_dir / "gandalf.csv", index=False)
    dolly.to_csv(raw_dir / "dolly.csv", index=False)
    deepset.to_csv(raw_dir / "deepset.csv", index=False)
    build_hard_negatives().to_csv(raw_dir / "hard_negatives.csv", index=False)

    print("Cleaning and splitting...")
    splits, report, dropped = build_datasets(
        gandalf["text"].tolist(), dolly["instruction"].tolist(), deepset)

    for name, df in splits.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    dropped.to_csv(out_dir / "heldout_dropped_non_english.csv", index=False)
    with open(out_dir / "data_summary.json", "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
