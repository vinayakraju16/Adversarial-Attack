"""Run an adversarial attack against one or more targets.

    python run.py                                   # everything from configs/experiment.yaml
    python run.py --attack textfooler --n 50        # override attack / sample size
    python run.py --attack pwws textfooler bae      # several attacks in one go
    python run.py --targets bert qwen3-1.7b         # pick targets by name
    python run.py --list                            # show attacks and targets

Results: results/<dataset>/<attack>/<target>/{attacks.jsonl, summary.csv, stats.json, run.log}
Runs resume automatically: rerun the same command to continue after a crash.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys

import numpy as np

from advattack.config import RESULTS_DIR, load_config, select_targets

log = logging.getLogger("advattack")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML config (default configs/experiment.yaml)")
    p.add_argument("--attack", nargs="+", help="one or more attack names (default: attack.name)")
    p.add_argument("--targets", nargs="+", help="target names to run (default: all enabled)")
    p.add_argument("--n", type=int, help="number of examples, overrides dataset.sample_size")
    p.add_argument("--seed", type=int, help="sampling/attack seed, overrides runtime.seed")
    p.add_argument("--query-budget", type=int, help="max model queries per example")
    p.add_argument("--no-protect-markers", action="store_true", help="allow edits to <e1>/<t1> marked words")
    p.add_argument("--fresh", action="store_true", help="discard previous results for this run instead of resuming")
    p.add_argument("--list", action="store_true", help="list attacks and targets, then exit")
    return p.parse_args(argv)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    from advattack.attacks import ATTACK_REGISTRY, WHITE_BOX, WORD_LEVEL_MODELS_ONLY

    if args.n:
        cfg["dataset"]["sample_size"] = args.n
    if args.seed is not None:
        cfg["runtime"]["seed"] = args.seed
    if args.query_budget:
        cfg["attack"]["query_budget"] = args.query_budget
    if args.no_protect_markers:
        cfg["attack"]["protect_entity_markers"] = False

    if args.list:
        print("Attacks:", ", ".join(sorted(ATTACK_REGISTRY)))
        for t in cfg["targets"]:
            where = t.get("checkpoint") or t.get("model")
            print(f"Target: {t['name']:<16} type={t['type']:<7} {where}  enabled={t.get('enabled', True)}")
        return 0

    from advattack.attacks import build_attack
    from advattack.data import fewshot_examples, load_split, sample_indices
    from advattack.runner import run_attack, setup_logging
    from advattack.targets import build_target

    d, a, rt = cfg["dataset"], cfg["attack"], cfg["runtime"]
    seed = int(rt["seed"])
    attack_names = args.attack or [a["name"]]
    unknown = [x for x in attack_names if x not in ATTACK_REGISTRY]
    if unknown:
        print(f"Unknown attack(s) {unknown}. Options: {sorted(ATTACK_REGISTRY)}", file=sys.stderr)
        return 2
    targets = select_targets(cfg, args.targets)
    if not targets:
        print("No targets selected. Add targets in the config or pass --targets.", file=sys.stderr)
        return 2

    ds = load_split(d["name"], d["split"])
    labels_all = [str(x) for x in ds[d["label_field"]]]
    idx = sample_indices(labels_all, d["sample_size"], seed, d.get("stratify", True))
    has_id = "id" in ds.column_names
    examples = [
        {"id": str(ds[i]["id"]) if has_id else str(i), "text": str(ds[i][d["text_field"]]), "label": labels_all[i]}
        for i in idx
    ]
    label_names = sorted(set(labels_all))
    fewshot = None
    protect = a.get("protect_entity_markers", True)
    dataset_slug = d["name"].split("/")[-1]
    failures = []

    # Targets outer, attacks inner: each model is loaded once per invocation.
    for spec in targets:
        name = spec["name"]
        target = None
        try:
            if spec["type"] == "ollama" and int(spec.get("fewshot", 0)) and fewshot is None:
                fewshot = fewshot_examples(d["name"], d["text_field"], d["label_field"], seed)
            target = build_target(spec, rt, label_names, fewshot or [])
        except Exception as e:  # noqa: BLE001
            setup_logging()
            log.error("Could not load target %s: %s", name, e)
            failures.append(f"{name} (load)")
            continue

        for attack_name in attack_names:
            if attack_name in WHITE_BOX and spec["type"] != "hf":
                log.warning("Skipping %s/%s: needs gradients, target is black-box.", name, attack_name)
                continue
            if attack_name in WORD_LEVEL_MODELS_ONLY:
                log.warning(
                    "Skipping %s/%s: TextAttack only supports it on word-level LSTM models, "
                    "not subword transformers.", name, attack_name)
                continue
            run_dir = attack_name if protect else f"{attack_name}_unprotected"
            out_dir = RESULTS_DIR / dataset_slug / run_dir / name
            setup_logging(out_dir / "run.log")
            set_seed(seed)
            try:
                budget = spec.get("query_budget", a.get("query_budget"))
                attack = build_attack(attack_name, target, protect, budget)
                run_meta = {"config": cfg, "attack": attack_name, "target": spec,
                            "sample_ids": [e["id"] for e in examples], "query_budget": budget}
                run_attack(target_name=name, target=target, attack=attack, attack_name=attack_name,
                           examples=examples, out_dir=out_dir, run_meta=run_meta, resume=not args.fresh)
            except Exception:  # noqa: BLE001
                log.exception("%s / %s failed", name, attack_name)
                failures.append(f"{name}/{attack_name}")

        del target
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    log.info("Done. Results under %s", RESULTS_DIR / dataset_slug)
    if failures:
        log.error("Failed: %s", failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
