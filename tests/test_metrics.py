import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import pct_changed, robustness_gain, summarize


def rec(rtype, orig, pert, truth, q=10, pct=None):
    return {"result_type": rtype, "original_output": orig, "perturbed_output": pert,
            "ground_truth_output": truth, "num_queries": q, "pct_words_changed": pct}


def test_pct_changed_counts_substituted_words():
    assert pct_changed("the movie was dull", "the film was drab") == 50.0


def test_pct_changed_identical_and_missing():
    assert pct_changed("a b c", "a b c") == 0.0
    assert pct_changed("a b c", None) is None
    assert pct_changed("", "x") == 0.0


def test_summarize_matches_textattack_definitions():
    records = [
        rec("successful", "1", "0", "1", q=20, pct=10.0),  # fooled
        rec("successful", "1", "0", "1", q=30, pct=20.0),  # fooled
        rec("failed", "1", "1", "1", q=40),                # resisted
        rec("skipped", "0", None, "1", q=0),               # already wrong
    ]
    m = summarize(records, ["a b", "a b c d", "a", "a b c"])
    assert (m["num_success"], m["num_fail"], m["num_skip"], m["N"]) == (2, 1, 1, 4)
    assert m["original_accuracy"] == 0.75
    assert m["accuracy_under_attack"] == 0.25
    assert m["attack_success_rate"] == round(2 / 3, 4)  # skipped excluded
    assert m["avg_perturbed_word_pct"] == 15.0
    assert m["avg_words_per_input"] == 2.5
    assert m["avg_num_queries"] == 22.5


def test_summarize_no_attackable_examples():
    m = summarize([rec("skipped", "0", None, "1")])
    assert m["attack_success_rate"] == 0.0


def test_summarize_rejects_bad_input():
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([rec("weird", "1", "1", "1")])


def test_robustness_gain_signs():
    clean = {"attack_success_rate": 0.62, "accuracy_under_attack": 0.33,
             "original_accuracy": 0.875, "avg_num_queries": 89.0}
    robust = {"attack_success_rate": 0.30, "accuracy_under_attack": 0.60,
              "original_accuracy": 0.86, "avg_num_queries": 140.0}
    g = robustness_gain(clean, robust)
    assert g["attack_success_rate_drop"] == 0.32
    assert g["accuracy_under_attack_gain"] == 0.27
    assert g["clean_accuracy_change"] == -0.015
    assert g["avg_queries_change"] == 51.0
