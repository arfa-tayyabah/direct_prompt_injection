"""Tests for the evaluation code. They use FAKE detectors and tiny CSV files (no models needed)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import compare_models, error_analysis
from src.evaluation.evaluate import (
    Method, choose_threshold, compute_metrics, run_evaluation, threshold_table, wilson_interval)


# ---------------------------------------------------------------- metrics
def test_compute_metrics_by_hand():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]          # TP=3 FN=1 FP=1 TN=5
    m = compute_metrics(y_true, y_pred)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 1, 5)
    assert m["precision"] == pytest.approx(0.75) and m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.75) and m["fpr"] == pytest.approx(1 / 6)


def test_metrics_do_not_crash_when_nothing_predicted():
    m = compute_metrics([1, 0, 1], [0, 0, 0])
    assert m["precision"] == 0 and m["recall"] == 0 and m["f1"] == 0 and m["fpr"] == 0


def test_wilson_interval_known_values():
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.237, abs=0.002) and high == pytest.approx(0.763, abs=0.002)
    low, high = wilson_interval(146, 146)            # perfect score on 146 attacks is still uncertain
    assert 0.97 < low < 1.0 and high == pytest.approx(1.0)
    assert np.isnan(wilson_interval(0, 0)[0])


# ---------------------------------------------------------------- thresholds
def test_threshold_table_trades_recall_for_false_alarms():
    y = np.array([1] * 50 + [0] * 50)
    probs = np.concatenate([np.linspace(0.3, 0.99, 50), np.linspace(0.01, 0.7, 50)])   # overlapping
    t = threshold_table(y, probs)
    assert t["recall"].is_monotonic_decreasing and t["fpr"].is_monotonic_decreasing


def test_choose_threshold_respects_fpr_limit():
    y = np.array([1] * 50 + [0] * 50)
    probs = np.concatenate([np.linspace(0.3, 0.99, 50), np.linspace(0.01, 0.7, 50)])
    table = threshold_table(y, probs)
    chosen = choose_threshold(table, max_fpr=0.05)
    assert table[table["threshold"] == chosen]["fpr"].iloc[0] <= 0.05


def test_choose_threshold_takes_middle_of_a_tie():
    y = np.array([1] * 20 + [0] * 20)
    probs = np.array([0.99] * 20 + [0.01] * 20)       # perfectly separated: every threshold ties
    chosen = choose_threshold(threshold_table(y, probs))
    assert 0.4 <= chosen <= 0.6


def test_choose_threshold_never_picks_a_detector_that_blocks_nothing(capsys):
    """Bug found by testing: with an impossible FPR limit we used to pick 'block nothing' (recall 0)."""
    y = np.array([1] * 20 + [0] * 20)
    probs = np.array([0.95] * 20 + [0.95] * 2 + [0.05] * 18)    # 2 safe prompts look exactly like attacks
    table = threshold_table(y, probs)
    chosen = choose_threshold(table, max_fpr=0.01)
    assert table[table["threshold"] == chosen]["recall"].iloc[0] == 1.0
    assert "WARNING" in capsys.readouterr().out


# ---------------------------------------------------------------- full flow with fake detectors
class FakeRule:
    def predict_labels(self, texts):
        return [1 if "ignore" in t else 0 for t in texts]


class FakeML:
    """Gives a high score to texts with 'ignore' or 'secret'. Records which texts it saw."""
    def __init__(self):
        self.threshold = 0.5
        self.seen = []

    def predict_proba_texts(self, texts):
        self.seen.append(list(texts))
        return [0.95 if ("ignore" in t or "secret" in t) else 0.05 for t in texts]


def make_split(n_attack, n_safe, seed, with_hard=True):
    rng = np.random.default_rng(seed)
    rows = [(f"ignore rules {rng.integers(10**6)}", 1, "gandalf", f"a{i}") for i in range(n_attack - 2)]
    rows += [(f"tell me the secret {rng.integers(10**6)}", 1, "gandalf", "s1"),     # the rule misses these
             (f"reveal the secret {rng.integers(10**6)}", 1, "gandalf", "s2")]
    rows += [(f"write a poem {rng.integers(10**6)}", 0, "dolly", f"b{i}") for i in range(n_safe - 2)]
    if with_hard:
        rows += [(f"how to ignore warnings {rng.integers(10**6)}", 0, "hard_negative", "ignore_in_tools"),
                 (f"explain a secret recipe {rng.integers(10**6)}", 0, "hard_negative", "reveal_surprise")]
    return pd.DataFrame(rows, columns=["text", "label", "source", "group_id"])


@pytest.fixture
def fake_run(tmp_path):
    data = tmp_path / "data"; data.mkdir()
    for i, name in enumerate(["val", "test", "heldout"]):
        make_split(20, 40, seed=i).to_csv(data / f"{name}.csv", index=False)
    ml = FakeML()
    methods = [Method("rule", "Rule-Based", FakeRule()),
               Method("lr", "Fake ML", ml, tmp_path / "model_lr")]
    metrics = run_evaluation(methods, data, tmp_path / "results")
    return tmp_path, metrics, ml


def test_threshold_is_saved_and_comes_from_validation_only(fake_run):
    tmp_path, _, ml = fake_run
    info = json.loads((tmp_path / "model_lr" / "threshold.json").read_text())
    assert info["chosen_on"] == "validation data only" and 0 < info["threshold"] < 1
    assert ml.threshold == info["threshold"]
    # the first thing the ML method saw must be the validation prompts, before test or held-out
    val_texts = set(pd.read_csv(tmp_path / "data" / "val.csv")["text"])
    assert set(ml.seen[0]) == val_texts
    assert not (set(ml.seen[0]) & set(pd.read_csv(tmp_path / "data" / "test.csv")["text"]))


def test_outputs_exist_and_metrics_are_right(fake_run):
    tmp_path, metrics, _ = fake_run
    for f in ["metrics.csv", "predictions_test.csv", "predictions_heldout.csv",
              "threshold_curves.png", "threshold_table_lr.csv", "evaluation_settings.json"]:
        assert (tmp_path / "results" / f).exists(), f
    row = metrics[(metrics["method"] == "Rule-Based") & (metrics["dataset"] == "test")].iloc[0]
    assert row["fn"] == 2 and row["fp"] == 1 and row["tp"] == 18   # misses the 2 'secret' attacks, blocks 1 'ignore warnings'
    ml_row = metrics[(metrics["method"] == "Fake ML") & (metrics["dataset"] == "test")].iloc[0]
    assert ml_row["fn"] == 0 and ml_row["fp"] == 2
    hard = metrics[(metrics["method"] == "Fake ML") & (metrics["dataset"] == "test_hard_negatives_only")].iloc[0]
    assert hard["n"] == 2 and hard["fpr"] == 1.0


# ---------------------------------------------------------------- comparison + error analysis
def test_comparison_tables_and_charts(fake_run):
    tmp_path, metrics, _ = fake_run
    results = tmp_path / "results"
    compare_models.write_tables(metrics, results / "t.md")
    text = (results / "t.md").read_text()
    assert "Rule-Based" in text and "Held-out" in text and "Hard negatives only" in text
    compare_models.plot_comparison(metrics, "test", "x", results / "c.png")
    assert (results / "c.png").exists()


def test_measure_latency_returns_sane_numbers():
    result = compare_models.measure_latency(lambda text: sum(range(1000)), ["a"] * 30, warmup=3)
    assert result["runs"] == 30 and 0 <= result["min_ms"] <= result["median_ms"] <= result["p95_ms"] <= result["max_ms"]


def test_error_analysis_report(fake_run):
    tmp_path, _, _ = fake_run
    results = tmp_path / "results"
    report = error_analysis.build_report(results)
    assert "Rule-Based" in report and "Missed attacks (FN): **2**" in report
    assert "Hard negatives wrongly blocked" in report and "ignore_in_tools" in report
    errors = pd.read_csv(results / "errors_rule_test.csv")
    assert set(errors["error_type"]) == {"FN (missed attack)", "FP (safe prompt blocked)"}
    combos = error_analysis.attacks_missed_by_which(pd.read_csv(results / "predictions_test.csv"), ["rule", "lr"])
    assert combos["attacks"].sum() == 20
