import importlib.util
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attacks import ATTACK_REGISTRY, FAST_ATTACKS_FOR_TRAINING, validate_attack_name


def load_compare_module():
    spec = importlib.util.spec_from_file_location("compare", ROOT / "codes" / "08_compare_defense.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_experiment_yaml_is_valid():
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    validate_attack_name(cfg["attack"]["name"])
    validate_attack_name(cfg["defense"]["attack"])
    assert cfg["defense"]["arch"] in {"bert", "roberta"}
    assert cfg["defense"]["num_adv_examples"] > 0
    assert all({"arch", "checkpoint"} <= set(m) for m in cfg["models"])


def test_every_registered_attack_is_documented():
    doc = (ROOT / "ATTACKS.md").read_text()
    documented = set(re.findall(r"`([a-z0-9_]+)`", doc))
    assert set(ATTACK_REGISTRY) <= documented


def test_fast_training_attacks_are_registered():
    assert set(FAST_ATTACKS_FOR_TRAINING) <= set(ATTACK_REGISTRY)


def test_compare_pairs_clean_with_robust(tmp_path):
    compare = load_compare_module()

    def write(model, asr, aua, oa):
        d = tmp_path / "tlink" / "a2t" / model
        d.mkdir(parents=True)
        (d / "stats.json").write_text(json.dumps({
            "attack_success_rate": asr, "accuracy_under_attack": aua,
            "original_accuracy": oa, "avg_num_queries": 100.0}))

    write("bert", 0.62, 0.33, 0.875)
    write("bert_robust", 0.30, 0.60, 0.86)
    write("roberta", 0.52, 0.45, 0.92)   # no robust twin -> not paired

    rows = compare.pair_rows(compare.load_stats(tmp_path))
    assert len(rows) == 1
    assert rows[0]["model"] == "bert"
    assert rows[0]["attack_success_rate_drop"] == 0.32
    md = compare.to_markdown(rows)
    assert "62.0% → **30.0%**" in md
