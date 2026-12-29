"""Tests for the from-scratch Logistic Regression. Only NumPy is needed.
Run: python -m pytest tests -v
"""
import warnings

import numpy as np
import pytest

from src.detectors.logistic_regression import (
    LogisticRegressionScratch, binary_cross_entropy, sigmoid)
from src.training.train_logistic import quick_metrics, train_from_embeddings


def make_blobs(n=400, d=10, gap=2.0, seed=0, injection_share=0.5):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < injection_share).astype(int)
    X = rng.normal(size=(n, d)) + gap * y[:, None] * np.ones(d) / np.sqrt(d)
    return X, y


def test_sigmoid_known_values_and_no_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # any overflow warning = failure
        out = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert out[0] == pytest.approx(0.0) and out[1] == 0.5 and out[2] == pytest.approx(1.0)


def test_binary_cross_entropy_known_value():
    loss = binary_cross_entropy(np.array([1, 0]), np.array([0.9, 0.1]))
    assert loss == pytest.approx(-np.log(0.9))              # both examples give the same loss
    assert binary_cross_entropy(np.array([1]), np.array([0.01])) > 4   # confidently wrong = big loss


def test_gradients_match_numerical_gradients():
    """The most important test: our formula for the gradient must match a brute-force estimate."""
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(30, 5)), (rng.random(30) < 0.4).astype(float)
    sw = np.where(y == 1, 1.8, 0.7)                         # use uneven class weights too
    w, b = rng.normal(size=5), 0.3
    _, grad_w, grad_b = LogisticRegressionScratch._loss_and_gradients(X, y, sw, w, b)

    eps = 1e-6
    for i in range(5):
        w_up, w_down = w.copy(), w.copy()
        w_up[i] += eps; w_down[i] -= eps
        numeric = (LogisticRegressionScratch._loss_and_gradients(X, y, sw, w_up, b)[0]
                   - LogisticRegressionScratch._loss_and_gradients(X, y, sw, w_down, b)[0]) / (2 * eps)
        assert grad_w[i] == pytest.approx(numeric, abs=1e-6)
    numeric_b = (LogisticRegressionScratch._loss_and_gradients(X, y, sw, w, b + eps)[0]
                 - LogisticRegressionScratch._loss_and_gradients(X, y, sw, w, b - eps)[0]) / (2 * eps)
    assert grad_b == pytest.approx(numeric_b, abs=1e-6)


def test_loss_goes_down_and_model_learns():
    X, y = make_blobs(gap=3.0)
    model = LogisticRegressionScratch(epochs=300, patience=0).fit(X, y, verbose_every=0)
    losses = model.history_["train_loss"]
    assert losses[-1] < losses[0]
    assert all(b <= a + 1e-12 for a, b in zip(losses, losses[1:]))   # never goes up (small step size)
    assert (model.predict(X) == y).mean() > 0.9


def test_balanced_class_weights():
    model = LogisticRegressionScratch()
    weights = model._compute_class_weights(np.array([0] * 75 + [1] * 25))
    assert weights[0] == pytest.approx(100 / (2 * 75)) and weights[1] == pytest.approx(2.0)
    assert LogisticRegressionScratch(class_weight=None)._compute_class_weights(np.array([0, 1, 1])) == {0: 1.0, 1: 1.0}


def test_balanced_weights_improve_recall_on_imbalanced_data():
    X, y = make_blobs(n=1500, gap=1.5, injection_share=0.15, seed=3)
    Xt, yt = make_blobs(n=1500, gap=1.5, injection_share=0.15, seed=4)
    plain = LogisticRegressionScratch(class_weight=None, epochs=500, patience=0).fit(X, y, verbose_every=0)
    balanced = LogisticRegressionScratch(class_weight="balanced", epochs=500, patience=0).fit(X, y, verbose_every=0)
    assert quick_metrics(yt, balanced.predict(Xt))["recall"] > quick_metrics(yt, plain.predict(Xt))["recall"]


def test_threshold_changes_predictions():
    X, y = make_blobs(gap=1.0)
    model = LogisticRegressionScratch(epochs=200, patience=0).fit(X, y, verbose_every=0)
    assert model.predict(X, 0.1).sum() >= model.predict(X, 0.5).sum() >= model.predict(X, 0.9).sum()
    p = model.predict_proba(X)
    assert ((p >= 0) & (p <= 1)).all()


def test_save_and_load_give_same_probabilities(tmp_path):
    X, y = make_blobs()
    model = LogisticRegressionScratch(epochs=100, patience=0).fit(X, y, verbose_every=0)
    model.save(tmp_path / "w.npz")
    loaded = LogisticRegressionScratch.load(tmp_path / "w.npz")
    assert np.allclose(model.predict_proba(X), loaded.predict_proba(X))


def test_early_stopping_keeps_best_weights():
    X, y = make_blobs(n=300, d=40, gap=1.0, seed=5)
    Xv, yv = make_blobs(n=300, d=40, gap=1.0, seed=6)
    model = LogisticRegressionScratch(learning_rate=0.5, epochs=1000, patience=20).fit(X, y, Xv, yv, verbose_every=0)
    assert model.best_epoch_ < 1000 and len(model.history_["epoch"]) < 1000
    assert min(model.history_["val_loss"]) == pytest.approx(model.history_["val_loss"][model.best_epoch_ - 1])


def test_same_seed_same_result():
    X, y = make_blobs()
    a = LogisticRegressionScratch(epochs=50, patience=0, seed=7).fit(X, y, verbose_every=0)
    b = LogisticRegressionScratch(epochs=50, patience=0, seed=7).fit(X, y, verbose_every=0)
    assert np.array_equal(a.w_, b.w_)


def test_training_function_with_fake_embeddings():
    X, y = make_blobs(n=500, d=384, gap=4.0)
    model = train_from_embeddings(X[:350], y[:350], X[350:], y[350:], epochs=300, verbose_every=0)
    assert quick_metrics(y[350:], model.predict(X[350:]))["f1"] > 0.9


def test_agrees_with_sklearn_as_a_sanity_check():
    """sklearn is used ONLY here, to double-check our math. The real model never uses it."""
    sk = pytest.importorskip("sklearn.linear_model")
    X, y = make_blobs(n=600, gap=1.2, seed=9)
    ours = LogisticRegressionScratch(class_weight=None, epochs=5000, learning_rate=0.5, patience=0).fit(X, y, verbose_every=0)
    theirs = sk.LogisticRegression(C=1e6, max_iter=5000).fit((X - X.mean(0)) / X.std(0), y)
    agreement = (ours.predict(X) == theirs.predict((X - X.mean(0)) / X.std(0))).mean()
    assert agreement > 0.98
