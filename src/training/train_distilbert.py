"""
Phase 5: fine-tune DistilBERT to tell Safe prompts from Injections.

Run on Colab with a GPU (see notebooks/colab_train_distilbert.ipynb):
    python -m src.training.train_distilbert

What "fine-tuning" means:
    We start from distilbert-base-uncased, which already understands English
    from reading a huge amount of text. We add a small new layer on top that
    outputs 2 scores (Safe, Injection), then keep training the WHOLE model a
    little on our own data. We never use a model that was already trained for
    prompt injection.

The training loop (one pass over the data = one epoch):
    for each batch of prompts:
        1. forward pass: the model gives 2 scores (logits) per prompt
        2. loss: weighted cross-entropy (mistakes on injections count more)
        3. backward pass: PyTorch computes the gradients
        4. AdamW optimizer: updates the weights
    After each epoch, we check the validation data and save the model if its
    validation loss is the best so far.

The loop structure is inspired by Maco-Wu/LLM-Prompt-Injection-Detector (MIT).
Unlike that repo, we (a) use class weights, (b) pick the best epoch by validation
loss and not accuracy, and (c) stop with an error if the pretrained model cannot
be downloaded. We never silently train from random weights.

Only TRAIN and VAL data are used here.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

MODEL_NAME = "distilbert-base-uncased"


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Same seed = same random numbers = (nearly) the same result every run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels) -> torch.Tensor:
    """weight_c = n / (2 * count_c). The rarer class gets the bigger weight."""
    labels = np.asarray(labels)
    n = len(labels)
    return torch.tensor([n / (2.0 * (labels == c).sum()) for c in (0, 1)], dtype=torch.float)


class PromptDataset(Dataset):
    """Turns prompts into token ids once, then hands them out one by one."""

    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.encodings["input_ids"][i],
                "attention_mask": self.encodings["attention_mask"][i],
                "labels": int(self.labels[i])}

    def truncated_share(self, max_length):
        """Share of prompts that were cut because they are too long."""
        lengths = [len(ids) for ids in self.encodings["input_ids"]]
        return float(np.mean([length >= max_length for length in lengths]))


def make_collate_fn(tokenizer):
    """Pads each batch only to ITS longest prompt (faster than padding everything to 128)."""
    def collate(batch):
        labels = torch.tensor([item["labels"] for item in batch])
        features = [{"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]}
                    for item in batch]
        padded = tokenizer.pad(features, return_tensors="pt")
        padded["labels"] = labels
        return padded
    return collate


# ----------------------------------------------------------------------
# One epoch of training, and evaluation
# ----------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss, n_batches = 0.0, 0
    for batch in loader:
        labels = batch.pop("labels").to(device)
        inputs = {k: v.to(device) for k, v in batch.items()}
        logits = model(**inputs).logits                       # 1. forward pass
        loss = loss_fn(logits, labels)                        # 2. weighted loss
        optimizer.zero_grad()
        loss.backward()                                       # 3. gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # keeps updates from exploding
        optimizer.step()                                      # 4. AdamW update
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, class_weights, device):
    """Weighted validation loss + precision/recall/F1/FPR at the default 0.5 threshold."""
    model.eval()
    sum_loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(device), reduction="sum")
    total_loss, total_weight = 0.0, 0.0
    all_probs, all_labels = [], []
    for batch in loader:
        labels = batch.pop("labels").to(device)
        inputs = {k: v.to(device) for k, v in batch.items()}
        logits = model(**inputs).logits
        total_loss += sum_loss_fn(logits, labels).item()
        total_weight += class_weights.to(device)[labels].sum().item()
        all_probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    probs, labels = np.concatenate(all_probs), np.concatenate(all_labels)
    preds = (probs >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0)
    fp = int(((labels == 0) & (preds == 1)).sum())
    tn = int(((labels == 0) & (preds == 0)).sum())
    return {"loss": total_loss / total_weight, "precision": float(precision),
            "recall": float(recall), "f1": float(f1),
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0}


# ----------------------------------------------------------------------
# The full fine-tuning routine (takes the model and tokenizer as inputs,
# so we can test it without downloading anything)
# ----------------------------------------------------------------------
def fine_tune(model, tokenizer, train_df, val_df, device, output_dir, max_length=128,
              batch_size=32, epochs=3, learning_rate=2e-5, weight_decay=0.01, seed=42):
    set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)

    train_set = PromptDataset(train_df["text"], train_df["label"], tokenizer, max_length)
    val_set = PromptDataset(val_df["text"], val_df["label"], tokenizer, max_length)
    collate = make_collate_fn(tokenizer)
    generator = torch.Generator().manual_seed(seed)          # fixed shuffling order
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              collate_fn=collate, generator=generator)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=collate)

    class_weights = compute_class_weights(train_df["label"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    print(f"Class weights (safe, injection): {class_weights.tolist()}")
    print(f"Prompts cut at {max_length} tokens: train {train_set.truncated_share(max_length):.1%}, "
          f"val {val_set.truncated_share(max_length):.1%}")

    history, best_val_loss, best_epoch = [], float("inf"), 0
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val = evaluate(model, val_loader, class_weights, device)
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}})
        print(f"epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val['loss']:.4f}  "
              f"val_f1={val['f1']:.4f}  val_precision={val['precision']:.4f}  "
              f"val_recall={val['recall']:.4f}  val_fpr={val['false_positive_rate']:.4f}")
        if val["loss"] < best_val_loss:                      # keep the best epoch on disk
            best_val_loss, best_epoch = val["loss"], epoch
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"  -> saved (best validation loss so far)")
    return {"history": history, "best_epoch": best_epoch,
            "class_weights": class_weights.tolist(),
            "train_truncated_share": train_set.truncated_share(max_length)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="datasets/processed")
    parser.add_argument("--model_dir", default="models/distilbert")
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: no GPU found. Training will be slow. On Colab: Runtime > Change runtime type > GPU.")
    print(f"Device: {device}")

    train_df = pd.read_csv(Path(args.data_dir) / "train.csv")
    val_df = pd.read_csv(Path(args.data_dir) / "val.csv")
    print(f"Train: {len(train_df)} prompts, Val: {len(val_df)} prompts")

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        # The message "some weights are newly initialized: classifier" is NORMAL:
        # the pretrained body is loaded, only the small new output layer starts random.
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
    except Exception as error:
        raise SystemExit(
            f"\nCould not load pretrained '{args.model_name}': {error}\n"
            "Check your internet connection. We do NOT train from random weights as a fallback.")

    result = fine_tune(model, tokenizer, train_df, val_df, device, args.model_dir,
                       args.max_length, args.batch_size, args.epochs, args.learning_rate,
                       args.weight_decay, args.seed)
    result["settings"] = vars(args)
    result["environment"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                             "device": str(device)}
    (Path(args.model_dir) / "training_log.json").write_text(json.dumps(result, indent=2))
    print(f"\nDone. Best epoch: {result['best_epoch']}. Model saved in {args.model_dir}/")


if __name__ == "__main__":
    main()
