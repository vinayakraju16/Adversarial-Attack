"""Experiment configuration: YAML file + command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULTS: dict[str, Any] = {
    "dataset": {
        "name": "mdg-nlp/tlink-extr-classification-sentence",
        "text_field": "text",
        "label_field": "label",
        "split": "test",
        "sample_size": 200,
        "stratify": True,
    },
    "attack": {
        "name": "pwws",
        "protect_entity_markers": True,
        "query_budget": None,
    },
    "targets": [],
    "runtime": {
        "device": "auto",
        "max_length": 256,
        "batch_size": 32,
        "seed": 42,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = resolve_path(path) if path else DEFAULT_CONFIG
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} must be a mapping.")
    cfg = deep_merge(DEFAULTS, data)
    validate(cfg)
    return cfg


def validate(cfg: dict[str, Any]) -> None:
    targets = cfg.get("targets") or []
    if not isinstance(targets, list):
        raise ValueError("`targets` must be a list.")
    names = set()
    for t in targets:
        if "name" not in t or "type" not in t:
            raise ValueError(f"Each target needs `name` and `type`: {t}")
        if t["type"] not in {"hf", "ollama"}:
            raise ValueError(f"Unknown target type {t['type']!r} for {t['name']} (use hf or ollama).")
        if t["type"] == "hf" and "checkpoint" not in t:
            raise ValueError(f"hf target {t['name']} needs `checkpoint`.")
        if t["type"] == "ollama" and "model" not in t:
            raise ValueError(f"ollama target {t['name']} needs `model`.")
        if t["name"] in names:
            raise ValueError(f"Duplicate target name {t['name']!r}.")
        names.add(t["name"])
    n = cfg["dataset"]["sample_size"]
    if n is not None and int(n) <= 0:
        raise ValueError("dataset.sample_size must be positive (or null for the whole split).")


def select_targets(cfg: dict[str, Any], names: list[str] | None) -> list[dict[str, Any]]:
    """Targets named on the command line, or every target not marked `enabled: false`."""
    targets = cfg["targets"]
    if names:
        by_name = {t["name"]: t for t in targets}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise ValueError(f"Unknown target(s) {missing}. Known: {sorted(by_name)}")
        return [by_name[n] for n in names]
    return [t for t in targets if t.get("enabled", True)]
