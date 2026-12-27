import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advattack.config import deep_merge, select_targets, validate  # noqa: E402
from advattack.constraints import protected_word_indices  # noqa: E402
from advattack.data import sample_indices  # noqa: E402
from advattack.metrics import pct_words_changed, summarize  # noqa: E402
from advattack.targets import build_prompt, letter_distribution  # noqa: E402

# ------------------------------------------------------------------ sampling


def test_sample_is_reproducible_and_not_first_n():
    labels = ["A"] * 500 + ["B"] * 300 + ["C"] * 200
    a = sample_indices(labels, 100, seed=1)
    assert a == sample_indices(labels, 100, seed=1)
    assert a != list(range(100))
    assert len(a) == len(set(a)) == 100


def test_stratified_sample_keeps_class_shares():
    labels = ["A"] * 500 + ["B"] * 300 + ["C"] * 190 + ["D"] * 10
    counts = Counter(labels[i] for i in sample_indices(labels, 100, seed=0))
    assert sum(counts.values()) == 100
    assert counts["A"] == 50 and counts["B"] == 30 and counts["D"] >= 1


def test_sample_none_returns_everything():
    assert sample_indices(["A", "B", "A"], None, seed=0) == [0, 1, 2]


# ------------------------------------------------------------------ metrics


def _rec(rt, gt="AFTER", text="a b c d", pct=None, q=10):
    return {"result_type": rt, "ground_truth_output": gt, "original_text": text, "pct_words_changed": pct, "num_queries": q}


def test_summary_matches_textattack_definitions():
    recs = [_rec("successful", pct=25.0), _rec("successful", pct=50.0), _rec("failed"), _rec("skipped", q=0)]
    s = summarize(recs)
    assert s["original_accuracy"] == 0.75
    assert s["accuracy_under_attack"] == 0.25
    assert s["attack_success_rate"] == round(2 / 3, 4)
    assert s["avg_perturbed_word_pct"] == 37.5  # successful only
    assert s["avg_num_queries"] == 10  # skipped not counted


def test_per_class_breakdown():
    s = summarize([_rec("successful", gt="AFTER"), _rec("failed", gt="BEFORE")])
    assert s["per_class"]["AFTER"]["attack_success_rate"] == 1.0
    assert s["per_class"]["BEFORE"]["accuracy_under_attack"] == 1.0


def test_pct_words_changed():
    assert pct_words_changed("a b c d", "a x c d") == 25.0
    assert pct_words_changed("a b c d", None) is None


# ---------------------------------------------------------- marker constraint


def test_marked_words_and_tags_are_protected():
    text = "Ties have <e1>dipped</e1> to a new low since <t1>late September</t1>."
    words = ["Ties", "have", "e1", "dipped", "e1", "to", "a", "new", "low", "since", "t1", "late", "September", "t1"]
    prot = protected_word_indices(text, words)
    assert {words[i] for i in prot} == {"e1", "dipped", "t1", "late", "September"}
    assert words.index("Ties") not in prot and words.index("low") not in prot


def test_constraint_with_real_textattack_tokenizer():
    pytest.importorskip("textattack")
    from textattack.shared import AttackedText

    from advattack.constraints import ProtectEntityMarkers

    t = AttackedText("I <e1>expect</e1> more clarity after this <e2>meeting</e2> today.")
    allowed = {t.words[i] for i in ProtectEntityMarkers()._get_modifiable_indices(t)}
    assert "expect" not in allowed and "meeting" not in allowed
    assert {"clarity", "today"} <= allowed


# ------------------------------------------------------------------- config


def test_config_validation_and_selection():
    cfg = deep_merge({"targets": []}, {"targets": [
        {"name": "bert", "type": "hf", "checkpoint": "x"},
        {"name": "q", "type": "ollama", "model": "qwen3:1.7b", "enabled": False},
    ], "dataset": {"sample_size": 10}})
    validate(cfg)
    assert [t["name"] for t in select_targets(cfg, None)] == ["bert"]
    assert [t["name"] for t in select_targets(cfg, ["q"])] == ["q"]
    with pytest.raises(ValueError):
        select_targets(cfg, ["nope"])
    with pytest.raises(ValueError):
        validate({"targets": [{"name": "x", "type": "openai"}], "dataset": {"sample_size": 1}})


# ------------------------------------------------------------------- ollama


def test_letter_distribution_from_logprobs():
    top = [{"token": "B", "logprob": np.log(0.7)}, {"token": " A", "logprob": np.log(0.2)},
           {"token": "Z", "logprob": np.log(0.1)}, {"token": "hello", "logprob": -1}]
    d = letter_distribution(top, 3)
    assert d.argmax() == 1 and abs(d.sum() - 1) < 1e-9
    assert d[1] > d[0] > d[2]


def test_prompt_lists_every_label_and_examples():
    from advattack.targets import build_messages

    m = build_messages("X <e1>y</e1>", ["AFTER", "BEFORE"], [("ex <e1>a</e1>", "BEFORE")])
    assert "A) AFTER" in m[0]["content"] and "B) BEFORE" in m[0]["content"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert m[2]["content"] == "B" and m[-1]["content"].endswith("<e1>y</e1>")


def test_letter_parsing_tolerates_prefixes():
    d = letter_distribution([{"token": "/E", "logprob": 0.0}], 8)
    assert d.argmax() == 4


def test_every_registered_attack_recipe_exists():
    import textattack.attack_recipes as recipes

    from advattack.attacks import ATTACK_REGISTRY

    missing = {k: v for k, v in ATTACK_REGISTRY.items() if not hasattr(recipes, v)}
    assert not missing, missing


def test_dashboard_diff_marks_changes_and_escapes_markers():
    from advattack.dashboard import diff_html

    h = diff_html("He <e1>spoke</e1> highly <b>", "He <e1>spoke</e1> warmly <b>")
    assert '<del class="rm">highly</del>' in h and '<ins class="add">warmly</ins>' in h
    assert 'class="mk mk-e"' in h and "&lt;b&gt;" in h and "<b>" not in h


def test_dashboard_run_summary_counts_partial_runs(tmp_path):
    import json

    from advattack.dashboard import run_summary

    run = tmp_path / "ds" / "pwws" / "bert"
    run.mkdir(parents=True)
    rows = [
        {"id": "1", "original_text": "a b", "ground_truth_output": "X", "result_type": "successful",
         "num_queries": 3, "pct_words_changed": 50.0},
        {"id": "2", "original_text": "a b", "ground_truth_output": "X", "result_type": "failed", "num_queries": 9},
        {"id": "3", "original_text": "a b", "ground_truth_output": "X", "result_type": "error"},
    ]
    (run / "attacks.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{partial", encoding="utf-8")
    s = run_summary(run, default_n=10)
    assert (s["done"], s["num_error"], s["complete"], s["attack_success_rate"]) == (3, 1, False, 0.5)
