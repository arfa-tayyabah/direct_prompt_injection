"""
Phase 4: train the from-scratch Logistic Regression on MiniLM embeddings.

Run from the project root (needs internet the first time, to download MiniLM):
    python -m src.training.train_logistic

It only touches TRAIN and VAL data. The test and held-out sets are not used here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.detectors.logistic_regression import (
    LogisticRegressionScratch, load_embedder, load_or_compute_embeddings)


def train_from_embeddings(X_train, y_train, X_val, y_val, learning_rate=0.1, epochs=2000,
                          class_weight="balanced", patience=100, seed=42, verbose_every=100):
    """Training only (no embedding). Separate from main() so we can test it without MiniLM."""
    model = LogisticRegressionScratch(learning_rate=learning_rate, epochs=epochs,
                                      class_weight=class_weight, patience=patience, seed=seed)
    return model.fit(X_train, y_train, X_val, y_val, verbose_every=verbose_every)


def quick_metrics(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum()); fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum()); tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="datasets/processed")
    parser.add_argument("--model_dir", default="models/logistic_regression")
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--class_weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data_dir, model_dir = Path(args.data_dir), Path(args.model_dir)

    train = pd.read_csv(data_dir / "train.csv")
    val = pd.read_csv(data_dir / "val.csv")

    print("Loading MiniLM and creating embeddings (first run takes a few minutes)...")
    embedder = load_embedder()
    X_train = load_or_compute_embeddings(embedder, train["text"], data_dir / "emb_train.npz")
    X_val = load_or_compute_embeddings(embedder, val["text"], data_dir / "emb_val.npz")
    y_train, y_val = train["label"].to_numpy(), val["label"].to_numpy()
    print(f"Embeddings: train {X_train.shape}, val {X_val.shape}")

    model = train_from_embeddings(
        X_train, y_train, X_val, y_val, args.learning_rate, args.epochs,
        None if args.class_weight == "none" else "balanced", args.patience, args.seed)

    model.save(model_dir / "lr_weights.npz")
    metrics = quick_metrics(y_val, model.predict(X_val, threshold=0.5))
    log = {"settings": vars(args), "best_epoch": model.best_epoch_,
           "class_weights": {str(k): v for k, v in model.class_weights_.items()},
           "history": model.history_,
           "val_metrics_at_threshold_0.5 (preliminary, threshold not tuned yet)": metrics}
    (model_dir / "training_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nSaved weights to {model_dir / 'lr_weights.npz'}")
    print("Validation metrics at threshold 0.5 (preliminary):")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
