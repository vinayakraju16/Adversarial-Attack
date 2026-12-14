"""
metrics.py: pure-Python attack metrics, shared by run.py and the defense scripts.

Kept free of torch / transformers imports so it can be unit-tested in CI
without installing the heavy ML stack.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from statistics import mean
from typing import Iterable

RESULT_TYPES = ("successful", "failed", "skipped")


def pct_changed(orig: str, pert: str | None) -> float | None:
    """Percentage of words in `orig` that were changed to produce `pert`."""
    if not pert:
        return None
    a, b = orig.split(), pert.split()
    if not a:
        return 0.0
    m = SequenceMatcher(a=a, b=b)
    changed = sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in m.get_opcodes()
        if tag != "equal"
    )
    return 100.0 * changed / len(a)


def summarize(records: Iterable[dict], texts: Iterable[str] | None = None) -> dict:
    """
    Aggregate per-example attack records into headline metrics.

    Each record needs: result_type, original_output, perturbed_output,
    ground_truth_output, num_queries, pct_words_changed.

    Definitions (same as TextAttack's summary box):
      original_accuracy     = correct before attack / total
      accuracy_under_attack = still correct after attack / total
      attack_success_rate   = successful / (successful + failed)
                              (skipped = model was already wrong, so excluded)
    """
    records = list(records)
    total = len(records)
    if total == 0:
        raise ValueError("No attack records to summarize.")

    for r in records:
        if r["result_type"] not in RESULT_TYPES:
            raise ValueError(f"Unknown result_type: {r['result_type']!r}")

    s = sum(r["result_type"] == "successful" for r in records)
    f = sum(r["result_type"] == "failed" for r in records)
    sk = sum(r["result_type"] == "skipped" for r in records)

    orig_correct = sum(r["original_output"] == r["ground_truth_output"] for r in records)
    still_correct = sum(
        (r["perturbed_output"] or r["original_output"]) == r["ground_truth_output"]
        for r in records
    )
    pcts = [r["pct_words_changed"] for r in records if r.get("pct_words_changed") is not None]
    word_counts = [len(t.split()) for t in texts] if texts is not None else []

    return {
        "N": total,
        "num_success": s,
        "num_fail": f,
        "num_skip": sk,
        "original_accuracy": round(orig_correct / total, 4),
        "accuracy_under_attack": round(still_correct / total, 4),
        "attack_success_rate": round(s / (s + f), 4) if (s + f) else 0.0,
        "avg_perturbed_word_pct": round(mean(pcts), 4) if pcts else 0.0,
        "avg_words_per_input": round(mean(word_counts), 2) if word_counts else 0.0,
        "avg_num_queries": round(mean(r["num_queries"] for r in records), 2),
    }


def robustness_gain(clean: dict, robust: dict) -> dict:
    """Compare two summaries (same attack, same data): clean model vs defended model."""
    return {
        "attack_success_rate_drop": round(
            clean["attack_success_rate"] - robust["attack_success_rate"], 4
        ),
        "accuracy_under_attack_gain": round(
            robust["accuracy_under_attack"] - clean["accuracy_under_attack"], 4
        ),
        "clean_accuracy_change": round(
            robust["original_accuracy"] - clean["original_accuracy"], 4
        ),
        "avg_queries_change": round(
            robust["avg_num_queries"] - clean["avg_num_queries"], 2
        ),
    }
