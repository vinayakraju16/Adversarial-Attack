"""Data helpers for the Streamlit dashboard (kept free of Streamlit so they can be tested)."""

from __future__ import annotations

import html
import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import summarize

# Attacks we have run end to end on this dataset, with rough per-example cost on an RTX 4050.
ATTACK_SPEED = {
    "deepwordbug": "fast (~1 s/example)",
    "pwws": "fast (~1 s/example)",
    "textfooler": "fast (~1–2 s/example)",
    "textbugger": "fast (~1–2 s/example)",
    "a2t": "fast (~1–2 s/example)",
    "bae": "medium (~2–4 s/example)",
    "bertattack": "medium (~2–4 s/example)",
    "clare": "slow (~13 s/example)",
    "pso": "slow (budget-bound)",
    "genetic": "very slow (~70 s/example)",
    "faster_genetic": "very slow (~90 s/example)",
}
LIVE_ATTACKS = list(ATTACK_SPEED)

_MARKER = re.compile(r"&lt;(e\d+|t\d+)&gt;(.*?)&lt;/\1&gt;")


# ------------------------------------------------------------------ rendering


def _style_markers(escaped: str) -> str:
    return _MARKER.sub(lambda m: f'<span class="mk mk-{m.group(1)[0]}">{m.group(2)}<sub>{m.group(1)}</sub></span>', escaped)


def render_text(text: str) -> str:
    """HTML for one sentence, with <e1>/<t1> spans shown as coloured chips."""
    return _style_markers(html.escape(text))


def diff_html(original: str, perturbed: str | None) -> str:
    """Word-level diff: removed words struck through in red, inserted words in green."""
    if not perturbed:
        return render_text(original)
    a, b = original.split(), perturbed.split()
    out: list[str] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        old = html.escape(" ".join(a[i1:i2]))
        new = html.escape(" ".join(b[j1:j2]))
        if tag == "equal":
            out.append(old)
        else:
            if old:
                out.append(f'<del class="rm">{old}</del>')
            if new:
                out.append(f'<ins class="add">{new}</ins>')
    return _style_markers(" ".join(out))


# ------------------------------------------------------------------ results on disk


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # a line being written right now
                pass
    return rows


def expected_n(run_dir: Path, default: int = 200) -> int:
    stats = run_dir / "stats.json"
    if stats.exists():
        try:
            ids = json.loads(stats.read_text(encoding="utf-8")).get("run", {}).get("sample_ids")
            if ids:
                return len(ids)
        except (json.JSONDecodeError, OSError):
            pass
    return default


def run_summary(run_dir: Path, default_n: int = 200) -> dict[str, Any] | None:
    """Summary recomputed from attacks.jsonl, so partial (still running) runs are shown too."""
    jsonl = run_dir / "attacks.jsonl"
    records = read_records(jsonl)
    if not records:
        return None
    ok = [r for r in records if r.get("result_type") != "error"]
    s = summarize(ok) if ok else {"N": 0}
    n_expected = expected_n(run_dir, default_n)
    errors = len(records) - len(ok)
    s.update({
        "dataset": run_dir.parent.parent.name,
        "attack": run_dir.parent.name,
        "model": run_dir.name,
        "done": len(records),
        "expected": n_expected,
        "complete": len(records) >= n_expected,
        "num_error": errors,
        "valid": errors <= 0.05 * max(len(records), 1),
        "updated": jsonl.stat().st_mtime,
        "path": str(run_dir),
    })
    return s


def all_runs(results_dir: Path) -> list[dict[str, Any]]:
    out = []
    for jsonl in sorted(results_dir.glob("*/*/*/attacks.jsonl")):
        s = run_summary(jsonl.parent)
        if s:
            out.append(s)
    return out


def active_runs(results_dir: Path, within_s: float = 30 * 60) -> list[dict[str, Any]]:
    now = time.time()
    return [r for r in all_runs(results_dir) if not r["complete"] and now - r["updated"] < within_s]


# ------------------------------------------------------------------ live attacks


def probs_of(goal_result) -> np.ndarray:
    raw = goal_result.raw_output
    arr = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
    return arr.astype(float).ravel()


def live_record(text: str, label: str, result, id2label: dict[int, str], seconds: float) -> dict[str, Any]:
    from .runner import _result_type
    from .metrics import pct_words_changed

    rtype = _result_type(result)
    orig, pert = result.original_result, result.perturbed_result
    pert_text = pert.attacked_text.text if rtype != "skipped" else None
    return {
        "text": text,
        "label": label,
        "result_type": rtype,
        "perturbed_text": pert_text,
        "original_output": id2label[int(orig.output)],
        "perturbed_output": id2label[int(pert.output)],
        "original_probs": probs_of(orig).tolist(),
        "perturbed_probs": probs_of(pert).tolist(),
        "num_queries": int(pert.num_queries or 0),
        "pct_words_changed": pct_words_changed(text, pert_text) if rtype == "successful" else None,
        "seconds": round(seconds, 2),
    }
