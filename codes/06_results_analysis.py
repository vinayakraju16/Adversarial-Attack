"""Combine every results/<dataset>/<attack>/<model>/summary.csv into one table.

    python codes/06_results_analysis.py

Writes results/combined_summary.csv and results/combined_summary.md (a model x attack
grid of attack success rate and accuracy under attack, ready to paste into a report).
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

COLS = ["model", "attack", "N", "original_accuracy", "accuracy_under_attack", "attack_success_rate",
        "avg_perturbed_word_pct", "avg_num_queries", "num_success", "num_fail", "num_skip", "num_error"]


def load_all_summaries():
    rows = []
    for path in sorted(RESULTS_DIR.glob("*/*/*/summary.csv")):
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["dataset"] = path.parts[-4]
                row["run"] = path.parts[-3]
                rows.append(row)
    return rows


def pct(x, digits=1):
    try:
        return f"{float(x) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return ""


def print_table(rows):
    display = []
    for r in rows:
        d = {c: r.get(c, "") for c in COLS}
        d["attack"] = r.get("run", d["attack"])
        for c in ("original_accuracy", "accuracy_under_attack", "attack_success_rate"):
            d[c] = pct(r.get(c))
        d["avg_perturbed_word_pct"] = f"{float(r.get('avg_perturbed_word_pct') or 0):.2f}%"
        display.append(d)
    widths = {c: max(len(c), *(len(str(d[c])) for d in display)) for c in COLS}
    sep = "+-" + "-+-".join("-" * widths[c] for c in COLS) + "-+"
    print(sep)
    print("| " + " | ".join(f"{c:<{widths[c]}}" for c in COLS) + " |")
    print(sep)
    for d in display:
        print("| " + " | ".join(f"{str(d[c]):<{widths[c]}}" for c in COLS) + " |")
    print(sep)


def markdown_grid(rows):
    models = sorted({r["model"] for r in rows})
    attacks = sorted({r["run"] for r in rows})
    cell = {(r["model"], r["run"]): r for r in rows}
    out = ["Attack success rate (accuracy under attack in brackets)\n",
           "| attack | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for a in attacks:
        vals = []
        for m in models:
            r = cell.get((m, a))
            vals.append(f"{pct(r['attack_success_rate'])} ({pct(r['accuracy_under_attack'])})" if r else "")
        out.append(f"| {a} | " + " | ".join(vals) + " |")
    clean = {m: next((r["original_accuracy"] for r in rows if r["model"] == m), "") for m in models}
    out.append("| *clean accuracy (attack sample)* | " + " | ".join(pct(clean[m]) for m in models) + " |")
    return "\n".join(out) + "\n"


def main():
    rows = load_all_summaries()
    if not rows:
        print("No results yet. Run: python run.py")
        return
    print_table(rows)
    fields = ["dataset", "run"] + [k for k in rows[0] if k not in ("dataset", "run")]
    with (RESULTS_DIR / "combined_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (RESULTS_DIR / "combined_summary.md").write_text(markdown_grid(rows), encoding="utf-8")
    print(f"\n{len(rows)} runs. Wrote results/combined_summary.csv and results/combined_summary.md")


if __name__ == "__main__":
    main()
