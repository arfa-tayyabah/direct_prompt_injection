"""Tests for the threshold sensitivity analysis. Synthetic predictions with known answers."""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.threshold_sensitivity import (
    FIXED_THRESHOLDS, best_case_recall, run, sensitivity_rows)


def make_predictions(tmp_path):
    rng = np.random.default_rng(0)
    # test set: easy. attacks near 1, safe near 0 (8 of the safe prompts are hard negatives)
    test = pd.DataFrame({
        "text": [f"t{i}" for i in range(200)],
        "label": [1] * 40 + [0] * 160,
        "source": ["gandalf"] * 40 + ["dolly"] * 152 + ["hard_negative"] * 8,
        "lr_prob": np.r_[rng.uniform(0.95, 1.0, 40), rng.uniform(0.0, 0.2, 152), rng.uniform(0.5, 0.8, 8)],
    })
    # held-out: 30 attacks score 0.5 to 0.8 (below the 0.9 limit but above every safe prompt),
    #           10 attacks score only 0.1, safe prompts score 0 to 0.3
    held = pd.DataFrame({
        "text": [f"h{i}" for i in range(100)],
        "label": [1] * 40 + [0] * 60,
        "source": ["deepset"] * 100,
        "lr_prob": np.r_[rng.uniform(0.5, 0.8, 30), np.full(10, 0.1), rng.uniform(0.0, 0.3, 60)],
    })
    test.to_csv(tmp_path / "predictions_test.csv", index=False)
    held.to_csv(tmp_path / "predictions_heldout.csv", index=False)
    (tmp_path / "evaluation_settings.json").write_text(json.dumps({"thresholds": {"lr": 0.9}}))
    return test, held


def test_sensitivity_rows_show_recall_rising_as_threshold_falls(tmp_path):
    _, held = make_predictions(tmp_path)
    rows = sensitivity_rows(held, "lr", FIXED_THRESHOLDS, tuned=0.9)
    assert len(rows) == len(FIXED_THRESHOLDS) + 1 and (rows["kind"] == "used in main results").sum() == 1
    by_t = rows[rows["kind"] == "fixed"].set_index("threshold")
    assert by_t.loc[0.9, "recall"] == 0.0                     # the strict limit misses everything
    assert by_t.loc[0.5, "recall"] == pytest.approx(30 / 40)
    assert by_t.loc[0.3, "recall"] == pytest.approx(30 / 40)
    assert by_t.loc[0.1, "recall"] == 1.0 and by_t.loc[0.1, "fpr"] > by_t.loc[0.5, "fpr"]


def test_best_case_recall_is_the_oracle_upper_bound(tmp_path):
    _, held = make_predictions(tmp_path)
    recall, threshold = best_case_recall(held, "lr", max_fpr=0.01)
    assert recall == pytest.approx(30 / 40)                    # the 10 attacks at 0.1 cannot be won back
    assert threshold > held.loc[held["label"] == 0, "lr_prob"].max()


def test_hard_negatives_are_counted_in_the_test_rows(tmp_path):
    test, _ = make_predictions(tmp_path)
    rows = sensitivity_rows(test, "lr", FIXED_THRESHOLDS, tuned=0.9)
    at_05 = rows[(rows["threshold"] == 0.5) & (rows["kind"] == "fixed")].iloc[0]
    assert at_05["hard_negatives"] == 8 and at_05["hard_negatives_blocked"] == 8
    at_09 = rows[(rows["threshold"] == 0.9) & (rows["kind"] == "fixed")].iloc[0]
    assert at_09["hard_negatives_blocked"] == 0


def test_run_writes_files_with_the_honesty_banner(tmp_path, capsys):
    make_predictions(tmp_path)
    run(tmp_path)
    for name in ("threshold_sensitivity.md", "threshold_sensitivity.csv", "threshold_sensitivity.png"):
        assert (tmp_path / name).exists(), name
    text = (tmp_path / "threshold_sensitivity.md").read_text(encoding="utf-8")
    assert "After-the-fact analysis, for information only" in text
    assert "(used)" in text and "Hard negatives blocked" in text
    assert text.count("Hard negatives blocked") == 1           # only in the standard-test table
    table = pd.read_csv(tmp_path / "threshold_sensitivity.csv")
    held = table[(table["dataset"] == "heldout") & (table["kind"] == "fixed")]
    # 30 attacks beat every safe prompt, 10 beat about a third of them: expected AUC near (30 + 10/3) / 40 = 0.83
    assert held["roc_auc"].iloc[0] == pytest.approx(0.833, abs=0.06)
    assert table[(table["dataset"] == "test")]["roc_auc"].iloc[0] > 0.99
    out = capsys.readouterr().out
    assert "ROC AUC" in out and "best-case recall" in out


def test_missing_results_give_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="evaluate"):
        run(tmp_path)
