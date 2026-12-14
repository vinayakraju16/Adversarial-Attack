"""
08_compare_defense.py: before/after table for the adversarial-training defense.

Reads results/{dataset}/{attack}/{model}/stats.json written by run.py and pairs
each clean model (e.g. `bert`) with its hardened twin (`bert_robust`).

Writes:
  results/defense_comparison.csv
  results/defense_comparison.md   (paste-ready table for the README)

Usage:  python codes/08_compare_defense.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics import robustness_gain

RESULTS_DIR = ROOT / "results"
ROBUST_SUFFIX = "_robust"


def load_stats(results_dir: Path = RESULTS_DIR) -> dict[tuple[str, str, str], dict]:
    stats = {}
    for path in results_dir.glob("*/*/*/stats.json"):
        dataset, attack, model = path.parts[-4], path.parts[-3], path.parts[-2]
        stats[(dataset, attack, model)] = json.loads(path.read_text(encoding="utf-8"))
    return stats


def pair_rows(stats: dict) -> list[dict]:
    rows = []
    for (dataset, attack, model), robust in sorted(stats.items()):
        if not model.endswith(ROBUST_SUFFIX):
            continue
        base = model[: -len(ROBUST_SUFFIX)]
        clean = stats.get((dataset, attack, base))
        if clean is None:
            print(f"[WARN] No clean run for {base} / {attack} / {dataset}; skipping.")
            continue
        gain = robustness_gain(clean, robust)
        rows.append({
            "dataset": dataset, "attack": attack, "model": base,
            "clean_acc_before": clean["original_accuracy"],
            "clean_acc_after": robust["original_accuracy"],
            "asr_before": clean["attack_success_rate"],
            "asr_after": robust["attack_success_rate"],
            "acc_under_attack_before": clean["accuracy_under_attack"],
            "acc_under_attack_after": robust["accuracy_under_attack"],
            **gain,
        })
    return rows


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def to_markdown(rows: list[dict]) -> str:
    lines = [
        "| Model | Attack | Clean acc (before → after) | Attack success rate (before → after) | Acc. under attack (before → after) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['attack']} "
            f"| {pct(r['clean_acc_before'])} → {pct(r['clean_acc_after'])} "
            f"| {pct(r['asr_before'])} → **{pct(r['asr_after'])}** "
            f"| {pct(r['acc_under_attack_before'])} → **{pct(r['acc_under_attack_after'])}** |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = pair_rows(load_stats())
    if not rows:
        print("[INFO] No clean/robust pairs found. Run run.py with both `bert` and `bert_robust` "
              "(or roberta / roberta_robust) listed under `models:` first.")
        return
    with (RESULTS_DIR / "defense_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = to_markdown(rows)
    (RESULTS_DIR / "defense_comparison.md").write_text(md, encoding="utf-8")
    print(md)
    print("[INFO] Saved results/defense_comparison.csv and results/defense_comparison.md")


if __name__ == "__main__":
    main()
