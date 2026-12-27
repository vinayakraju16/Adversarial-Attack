"""Summary metrics for an attack run (pure functions, unit-tested)."""

from __future__ import annotations

from difflib import SequenceMatcher
from statistics import mean
from typing import Any


def pct_words_changed(original: str, perturbed: str | None) -> float | None:
    if perturbed is None:
        return None
    a, b = original.split(), perturbed.split()
    if not a:
        return 0.0
    ops = SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
    changed = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in ops if tag != "equal")
    return 100.0 * changed / len(a)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Standard TextAttack metrics plus per-class robustness.

    - original_accuracy: correct before attack / all
    - accuracy_under_attack: correct after attack / all (skipped = already wrong)
    - attack_success_rate: successful / (successful + failed)
    - avg_perturbed_word_pct: over successful attacks only (matches TextAttack)
    """
    total = len(records)
    if total == 0:
        return {"N": 0}
    succ = [r for r in records if r["result_type"] == "successful"]
    fail = [r for r in records if r["result_type"] == "failed"]
    skip = [r for r in records if r["result_type"] == "skipped"]
    attacked = len(succ) + len(fail)
    pcts = [r["pct_words_changed"] for r in succ if r.get("pct_words_changed") is not None]
    queries = [r["num_queries"] for r in records if r["result_type"] != "skipped"]

    per_class: dict[str, dict[str, Any]] = {}
    for lab in sorted({r["ground_truth_output"] for r in records}):
        rows = [r for r in records if r["ground_truth_output"] == lab]
        s = sum(r["result_type"] == "successful" for r in rows)
        f = sum(r["result_type"] == "failed" for r in rows)
        per_class[lab] = {
            "n": len(rows),
            "original_accuracy": round((s + f) / len(rows), 4),
            "accuracy_under_attack": round(f / len(rows), 4),
            "attack_success_rate": round(s / (s + f), 4) if s + f else None,
        }

    return {
        "N": total,
        "num_success": len(succ),
        "num_fail": len(fail),
        "num_skip": len(skip),
        "original_accuracy": round(attacked / total, 4),
        "accuracy_under_attack": round(len(fail) / total, 4),
        "attack_success_rate": round(len(succ) / attacked, 4) if attacked else 0.0,
        "avg_perturbed_word_pct": round(mean(pcts), 4) if pcts else 0.0,
        "avg_words_per_input": round(mean(len(r["original_text"].split()) for r in records), 2),
        "avg_num_queries": round(mean(queries), 2) if queries else 0.0,
        "per_class": per_class,
    }
