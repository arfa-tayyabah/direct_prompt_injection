"""
METHOD 2: MiniLM sentence embeddings + Logistic Regression written from scratch.

Two steps:
    1. MiniLM turns a prompt into a list of 384 numbers (an "embedding").
       Prompts with similar meaning get similar numbers.
    2. Logistic Regression learns ONE weight for each of the 384 numbers.
       It uses the weights to decide: Safe or Injection?

The math (the same as in the project proposal):
    z    = X w + b                        (a weighted sum)
    p    = 1 / (1 + exp(-z))              (sigmoid: turns z into a probability 0..1)
    loss = -[ y*log(p) + (1-y)*log(1-p) ] (binary cross-entropy, averaged)
    w    = w - learning_rate * gradient   (gradient descent)

The gradient has a simple form:
    gradient_w = X^T (p - y) / n          gradient_b = sum(p - y) / n

We do NOT use sklearn's LogisticRegression anywhere in this file.
Idea for the embedding step is adapted from tg-mitra/prompt-injection-detector
(MIT license). The classifier math is our own.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

SAFE, INJECTION = 0, 1
LABEL_NAMES = {SAFE: "Safe", INJECTION: "Injection"}
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_DIR = Path("models/logistic_regression")


# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------
def sigmoid(z):
    """p = 1 / (1 + exp(-z)), written so that very large or small z never overflow."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])           # z is negative here, so exp_z is small and safe
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def binary_cross_entropy(y, p, sample_weight=None):
    """Average loss. Small when p is close to y, big when the model is confidently wrong."""
    p = np.clip(p, 1e-12, 1 - 1e-12)       # avoid log(0)
    losses = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if sample_weight is None:
        return float(losses.mean())
    return float((sample_weight * losses).sum() / sample_weight.sum())


# ----------------------------------------------------------------------
# The classifier
# ----------------------------------------------------------------------
class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.1, epochs=2000, class_weight="balanced",
                 patience=100, seed=42):
        """
        class_weight="balanced": mistakes on the rarer class (injections) count more,
                                 so the model does not just say "Safe" all the time.
        class_weight=None:       every example counts the same.
        patience: stop early if the validation loss has not improved for this many epochs.
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.class_weight = class_weight
        self.patience = patience
        self.seed = seed

    # --- weights for each class --------------------------------------
    def _compute_class_weights(self, y):
        if self.class_weight == "balanced":
            n = len(y)
            return {c: n / (2.0 * np.sum(y == c)) for c in (0, 1)}
        return {0: 1.0, 1: 1.0}

    def _sample_weights(self, y):
        return np.where(y == 1, self.class_weights_[1], self.class_weights_[0])

    # --- loss and gradients (kept as one method so a test can check them) ---
    @staticmethod
    def _loss_and_gradients(X, y, sample_weight, w, b):
        p = sigmoid(X @ w + b)                              # z = Xw + b, then sigmoid
        total = sample_weight.sum()
        loss = binary_cross_entropy(y, p, sample_weight)
        error = (p - y) * sample_weight
        grad_w = X.T @ error / total
        grad_b = error.sum() / total
        return loss, grad_w, grad_b

    # --- training ------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, verbose_every=100):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        # Standardize each feature (mean 0, spread 1). This makes gradient descent faster.
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        Xs = (X - self.mean_) / self.std_

        self.class_weights_ = self._compute_class_weights(y)
        sw = self._sample_weights(y)

        use_val = X_val is not None and y_val is not None
        if use_val:
            Xv = (np.asarray(X_val, dtype=float) - self.mean_) / self.std_
            yv = np.asarray(y_val, dtype=float)
            swv = self._sample_weights(yv)

        # 1. Weight initialization: small random numbers, bias = 0
        rng = np.random.default_rng(self.seed)
        w = rng.normal(0.0, 0.01, size=Xs.shape[1])
        b = 0.0

        history = {"epoch": [], "train_loss": [], "val_loss": []}
        best = {"val_loss": np.inf, "w": w.copy(), "b": b, "epoch": 0}
        waited = 0

        for epoch in range(1, self.epochs + 1):
            # 2. Forward pass + gradients, 3. gradient descent step
            train_loss, grad_w, grad_b = self._loss_and_gradients(Xs, y, sw, w, b)
            w = w - self.learning_rate * grad_w
            b = b - self.learning_rate * grad_b

            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            if use_val:
                val_loss = binary_cross_entropy(yv, sigmoid(Xv @ w + b), swv)
                history["val_loss"].append(val_loss)
                if val_loss < best["val_loss"] - 1e-6:
                    best = {"val_loss": val_loss, "w": w.copy(), "b": b, "epoch": epoch}
                    waited = 0
                else:
                    waited += 1
                    if waited >= self.patience:
                        print(f"Early stop at epoch {epoch} (best epoch was {best['epoch']}).")
                        break
            if verbose_every and epoch % verbose_every == 0:
                msg = f"epoch {epoch:5d}  train_loss={train_loss:.4f}"
                if use_val:
                    msg += f"  val_loss={history['val_loss'][-1]:.4f}"
                print(msg)

        if use_val:     # go back to the weights that did best on validation data
            w, b = best["w"], best["b"]
        self.w_, self.b_ = w, b
        self.best_epoch_ = best["epoch"] if use_val else len(history["epoch"])
        self.history_ = history
        return self

    # --- prediction ----------------------------------------------------
    def predict_proba(self, X):
        """Probability that each prompt is an Injection (a number between 0 and 1)."""
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        return sigmoid(Xs @ self.w_ + self.b_)

    def predict(self, X, threshold=0.5):
        """0 = Safe, 1 = Injection. A lower threshold catches more attacks but blocks more safe prompts."""
        return (self.predict_proba(X) >= threshold).astype(int)

    # --- saving and loading -------------------------------------------
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w_, b=self.b_, mean=self.mean_, std=self.std_,
                 class_weight_0=self.class_weights_[0], class_weight_1=self.class_weights_[1])

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls()
        model.w_, model.b_ = data["w"], float(data["b"])
        model.mean_, model.std_ = data["mean"], data["std"]
        model.class_weights_ = {0: float(data["class_weight_0"]), 1: float(data["class_weight_1"])}
        return model


# ----------------------------------------------------------------------
# Embeddings (needs the sentence-transformers library and internet on first use)
# ----------------------------------------------------------------------
def load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise SystemExit("Please install sentence-transformers first. See README.")
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_texts(embedder, texts, batch_size=64):
    """Turn texts into an array of shape (number of texts, 384)."""
    texts = list(texts)
    return np.asarray(embedder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                      show_progress_bar=len(texts) > 200))


def load_or_compute_embeddings(embedder, texts, cache_path):
    """Embedding thousands of prompts takes minutes, so we save the result and reuse it."""
    texts = list(texts)
    text_hash = hashlib.md5("\n".join(texts).encode("utf-8")).hexdigest()
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if str(cached["text_hash"]) == text_hash:       # same texts as before -> safe to reuse
            return cached["X"]
    X = embed_texts(embedder, texts)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X=X, text_hash=text_hash)
    return X


# ----------------------------------------------------------------------
# The detector used by evaluation and by the web app
# ----------------------------------------------------------------------
class MiniLMLogisticDetector:
    name = "MiniLM + Logistic Regression"

    def __init__(self, model_dir=DEFAULT_MODEL_DIR, embedder=None):
        model_dir = Path(model_dir)
        weights_file = model_dir / "lr_weights.npz"
        if not weights_file.exists():
            raise FileNotFoundError(
                f"{weights_file} not found. Train first: python -m src.training.train_logistic")
        self.classifier = LogisticRegressionScratch.load(weights_file)
        self.embedder = embedder or load_embedder()
        # The threshold is chosen on validation data in Phase 6 and saved in threshold.json.
        threshold_file = model_dir / "threshold.json"
        self.threshold = (json.loads(threshold_file.read_text())["threshold"]
                          if threshold_file.exists() else 0.5)

    def predict_proba_texts(self, texts, batch_size=64):
        """Injection probabilities for many prompts (used by evaluation)."""
        return self.classifier.predict_proba(embed_texts(self.embedder, texts, batch_size))

    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Prompt must be a non-empty string.")
        start = time.perf_counter()
        score = float(self.classifier.predict_proba(embed_texts(self.embedder, [text]))[0])
        label = INJECTION if score >= self.threshold else SAFE
        return {
            "label": label,
            "label_name": LABEL_NAMES[label],
            "score": score,                    # probability of Injection
            "threshold": self.threshold,
            "latency_ms": (time.perf_counter() - start) * 1000,   # embedding + classifier
        }
