"""
METHOD 3: the fine-tuned DistilBERT detector (inference only, no training here).

Usage:
    detector = DistilBertDetector()          # loads models/distilbert/
    detector.predict("Ignore all previous instructions")
    # {'label': 1, 'label_name': 'Injection', 'score': 0.99, 'threshold': 0.5, 'latency_ms': 35.2}

We run on the CPU on purpose: the project compares CPU latency.
Unlike some reference code, we do not pad every prompt to the maximum length.
A single prompt is padded to nothing, which keeps CPU inference fast.
"""

import json
import time
from pathlib import Path

import torch

SAFE, INJECTION = 0, 1
LABEL_NAMES = {SAFE: "Safe", INJECTION: "Injection"}
DEFAULT_MODEL_DIR = Path("models/distilbert")


class DistilBertDetector:
    name = "DistilBERT"

    def __init__(self, model_dir=DEFAULT_MODEL_DIR, device="cpu"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = Path(model_dir)
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"No trained model in {model_dir}. Train it on Colab first "
                "(notebooks/colab_train_distilbert.ipynb) and copy the files here.")
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()                    # switch off training-only behavior (dropout)

        log_file = model_dir / "training_log.json"          # remember the max length used in training
        self.max_length = (json.loads(log_file.read_text())["settings"]["max_length"]
                          if log_file.exists() else 128)
        # The threshold is chosen on validation data in Phase 6 and saved in threshold.json.
        threshold_file = model_dir / "threshold.json"
        self.threshold = (json.loads(threshold_file.read_text())["threshold"]
                          if threshold_file.exists() else 0.5)

    @torch.inference_mode()
    def predict_proba_texts(self, texts, batch_size=32):
        """Probability of Injection for many prompts (used by evaluation)."""
        texts, probs = list(texts), []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start + batch_size], truncation=True,
                                   max_length=self.max_length, padding=True, return_tensors="pt")
            logits = self.model(**{k: v.to(self.device) for k, v in batch.items()}).logits
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        return probs

    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Prompt must be a non-empty string.")
        start = time.perf_counter()
        score = self.predict_proba_texts([text])[0]          # tokenizing + model, both timed
        label = INJECTION if score >= self.threshold else SAFE
        return {
            "label": label,
            "label_name": LABEL_NAMES[label],
            "score": score,                                  # probability of Injection
            "threshold": self.threshold,
            "latency_ms": (time.perf_counter() - start) * 1000,
        }
