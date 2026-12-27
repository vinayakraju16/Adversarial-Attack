"""Run one attack against one target, with resumable per-example output."""

from __future__ import annotations

import csv
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import pct_words_changed, summarize

log = logging.getLogger("advattack")


def setup_logging(log_path: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, mode="a", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)


def _result_type(result) -> str:
    from textattack.attack_results import FailedAttackResult, SkippedAttackResult, SuccessfulAttackResult

    if isinstance(result, SuccessfulAttackResult):
        return "successful"
    if isinstance(result, SkippedAttackResult):
        return "skipped"
    if isinstance(result, FailedAttackResult):
        return "failed"
    return "error"


def _probs(goal_result) -> np.ndarray:
    raw = goal_result.raw_output
    return raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)


def result_record(example: dict[str, Any], result, id2label: dict[int, str], seconds: float) -> dict[str, Any]:
    orig, pert = result.original_result, result.perturbed_result
    rtype = _result_type(result)
    p_orig, p_pert = _probs(orig), _probs(pert)
    pert_text = pert.attacked_text.text if rtype != "skipped" else None
    return {
        "id": example["id"],
        "original_text": example["text"],
        "perturbed_text": pert_text,
        "ground_truth_output": example["label"],
        "original_output": id2label[int(orig.output)],
        "original_confidence": round(float(p_orig.max()), 6),
        "perturbed_output": id2label[int(pert.output)] if rtype != "skipped" else None,
        "perturbed_confidence": round(float(p_pert.max()), 6) if rtype != "skipped" else None,
        "num_queries": int(pert.num_queries or 0),
        "result_type": rtype,
        "pct_words_changed": pct_words_changed(example["text"], pert_text) if rtype == "successful" else None,
        "seconds": round(seconds, 3),
    }


def _read_done(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    return done


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("torch", "transformers", "textattack", "datasets"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    try:
        import torch

        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        info["gpu"] = None
    return info


def run_attack(
    *,
    target_name: str,
    target,
    attack,
    attack_name: str,
    examples: list[dict[str, Any]],
    out_dir: Path,
    run_meta: dict[str, Any],
    resume: bool = True,
) -> dict[str, Any]:
    from textattack.shared import AttackedText

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "attacks.jsonl"
    done = _read_done(jsonl) if resume else {}
    if not resume and jsonl.exists():
        jsonl.unlink()
    label2id = {v: k for k, v in target.id2label.items()}
    unknown = sorted({e["label"] for e in examples} - set(label2id))
    if unknown:
        raise ValueError(f"Labels {unknown} are not known to target {target_name} ({sorted(label2id)}).")

    todo = [e for e in examples if e["id"] not in done]
    log.info("[%s | %s] %d examples (%d already done, %d to run) -> %s",
             target_name, attack_name, len(examples), len(examples) - len(todo), len(todo), out_dir)
    start = time.time()
    with jsonl.open("a", encoding="utf-8") as fh:
        for i, ex in enumerate(todo, 1):
            t0 = time.time()
            try:
                result = attack.attack(AttackedText(ex["text"]), label2id[ex["label"]])
                rec = result_record(ex, result, target.id2label, time.time() - t0)
            except Exception as e:  # noqa: BLE001 - keep going, record the failure
                log.exception("Example %s failed", ex["id"])
                rec = {"id": ex["id"], "original_text": ex["text"], "ground_truth_output": ex["label"],
                       "result_type": "error", "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 3)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done[ex["id"]] = rec
            if i % 10 == 0 or i == len(todo):
                rate = (time.time() - start) / i
                log.info("  %d/%d  (%.1fs/example, ~%.0f min left)", i, len(todo), rate, rate * (len(todo) - i) / 60)

    wanted = {e["id"] for e in examples}
    records = [r for r in done.values() if r["id"] in wanted]
    errors = [r for r in records if r["result_type"] == "error"]
    summary = summarize([r for r in records if r["result_type"] != "error"])
    summary.update({"model": target_name, "attack": attack_name, "num_error": len(errors)})

    flat = {k: v for k, v in summary.items() if k != "per_class"}
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat))
        w.writeheader()
        w.writerow(flat)
    stats = {**summary, "run": run_meta, "environment": environment_info(),
             "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log.info(format_summary(summary))
    return summary


def format_summary(s: dict[str, Any]) -> str:
    rows = [
        ("Successful / failed / skipped", f"{s['num_success']} / {s['num_fail']} / {s['num_skip']}"),
        ("Errors", str(s.get("num_error", 0))),
        ("Original accuracy", f"{s['original_accuracy'] * 100:.1f}%"),
        ("Accuracy under attack", f"{s['accuracy_under_attack'] * 100:.1f}%"),
        ("Attack success rate", f"{s['attack_success_rate'] * 100:.2f}%"),
        ("Avg perturbed words (successful)", f"{s['avg_perturbed_word_pct']:.2f}%"),
        ("Avg words per input", f"{s['avg_words_per_input']:.2f}"),
        ("Avg queries", f"{s['avg_num_queries']:.1f}"),
    ]
    w1 = max(len(a) for a, _ in rows)
    w2 = max(len(b) for _, b in rows)
    sep = f"+{'-' * (w1 + 2)}+{'-' * (w2 + 2)}+"
    body = "\n".join(f"| {a:<{w1}} | {b:<{w2}} |" for a, b in rows)
    return f"\n{s.get('model')} / {s.get('attack')}  (N={s['N']})\n{sep}\n{body}\n{sep}"
