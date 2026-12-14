"""
07_adversarial_training.py: DEFENSE. Harden a fine-tuned model with adversarial training.

Pipeline
  1. Load the clean fine-tuned checkpoint (e.g. models/tlink_bert_final).
  2. Attack a sample of TRAINING examples with a fast attack (A2T by default)
     and keep every successful adversarial example, labelled with its TRUE label.
  3. Continue fine-tuning on  clean train set + adversarial examples.
  4. Save the hardened model to  models/tlink_<arch>_robust  with stats.

Then measure the effect: add the robust checkpoint to configs/experiment.yaml,
run `python run.py`, and compare with `python codes/08_compare_defense.py`.

Only the TRAIN split is ever attacked here, so the test-set evaluation in run.py
stays clean (no leakage of test examples into training).

Usage
  python codes/07_adversarial_training.py                 # uses the `defense:` block in the YAML
  python codes/07_adversarial_training.py --arch roberta  # override the model
  python codes/07_adversarial_training.py --num-adv 200   # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evaluate
from datasets import Dataset, DatasetDict, concatenate_datasets
from textattack.attack_results import SuccessfulAttackResult
from textattack.models.wrappers import HuggingFaceModelWrapper
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from attacks import FAST_ATTACKS_FOR_TRAINING, build_attack, validate_attack_name
from config import MODELS_DIR
from project_utils import (
    DEFAULT_LABEL_FIELD,
    DEFAULT_TEXT_FIELD,
    load_tlink_dataset,
    load_yaml_config,
    resolve_device,
    set_seed,
)

DEFAULTS = {
    "arch": "bert",
    "attack": "a2t",
    "num_adv_examples": 2000,   # training examples to attack
    "epochs": 2,
    "learning_rate": 2e-5,
    "batch_size": 16,
    "max_length": 256,
    "seed": 42,
}


def parse_args() -> dict:
    cfg = dict(DEFAULTS)
    try:
        cfg.update(load_yaml_config("configs/experiment.yaml").get("defense") or {})
    except FileNotFoundError:
        pass

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=["bert", "roberta"])
    p.add_argument("--attack")
    p.add_argument("--num-adv", type=int, dest="num_adv_examples")
    p.add_argument("--epochs", type=float)
    args = {k: v for k, v in vars(p.parse_args()).items() if v is not None}
    cfg.update(args)

    validate_attack_name(cfg["attack"])
    if cfg["attack"] not in FAST_ATTACKS_FOR_TRAINING:
        print(f"[WARN] '{cfg['attack']}' is slow; generating thousands of examples may take many hours. "
              f"Fast options: {FAST_ATTACKS_FOR_TRAINING}")
    return cfg


def generate_adversarial_examples(model, tokenizer, train: Dataset, label2id: dict,
                                  attack_name: str, n: int, seed: int) -> tuple[list[dict], dict]:
    """Attack `n` random training examples; return successful perturbations with TRUE labels."""
    attack = build_attack(attack_name, HuggingFaceModelWrapper(model, tokenizer))
    idx = random.Random(seed).sample(range(len(train)), k=min(n, len(train)))

    adv, counts, t0 = [], {"successful": 0, "failed": 0, "skipped": 0}, time.time()
    for i, j in enumerate(idx, 1):
        text = str(train[j][DEFAULT_TEXT_FIELD])
        label = str(train[j][DEFAULT_LABEL_FIELD])
        result = attack.attack(text, label2id[label])
        if isinstance(result, SuccessfulAttackResult):
            counts["successful"] += 1
            adv.append({DEFAULT_TEXT_FIELD: result.perturbed_result.attacked_text.text,
                        DEFAULT_LABEL_FIELD: label})
        elif type(result).__name__ == "SkippedAttackResult":
            counts["skipped"] += 1
        else:
            counts["failed"] += 1
        if i % 100 == 0 or i == len(idx):
            print(f"  attacked {i}/{len(idx)}  | adversarial kept: {len(adv)} "
                  f"| {time.time() - t0:.0f}s elapsed")
    return adv, counts


def main() -> None:
    cfg = parse_args()
    set_seed(cfg["seed"])
    device = resolve_device()

    clean_ckpt = MODELS_DIR / f"tlink_{cfg['arch']}_final"
    out_dir = MODELS_DIR / f"tlink_{cfg['arch']}_robust"
    if not clean_ckpt.exists():
        sys.exit(f"[ERROR] Clean checkpoint not found: {clean_ckpt}\n"
                 f"        Train it first with codes/0{2 if cfg['arch'] == 'bert' else 3}_finetune_{cfg['arch']}.py")

    print(f"[defense] arch={cfg['arch']} attack={cfg['attack']} "
          f"num_adv={cfg['num_adv_examples']} epochs={cfg['epochs']} device={device}")

    tokenizer = AutoTokenizer.from_pretrained(clean_ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(clean_ckpt).to(device).eval()
    label2id = {str(k): int(v) for k, v in model.config.label2id.items()}

    dataset = load_tlink_dataset()
    train, test = dataset["train"], dataset["test"]

    # ── 1. Generate adversarial training data ────────────────────────────────
    print(f"\n[1/3] Generating adversarial examples from the TRAIN split with '{cfg['attack']}' ...")
    adv_rows, counts = generate_adversarial_examples(
        model, tokenizer, train, label2id, cfg["attack"], cfg["num_adv_examples"], cfg["seed"])
    if not adv_rows:
        sys.exit("[ERROR] The attack produced no successful adversarial examples; nothing to train on.")

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "adversarial_train_examples.jsonl").open("w", encoding="utf-8") as f:
        for r in adv_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ── 2. Build augmented training set ──────────────────────────────────────
    print(f"\n[2/3] Augmenting {len(train)} clean examples with {len(adv_rows)} adversarial ones ...")
    # Rebuild the clean rows with string labels so they share a schema with adv_rows.
    clean_rows = [{DEFAULT_TEXT_FIELD: str(r[DEFAULT_TEXT_FIELD]),
                   DEFAULT_LABEL_FIELD: str(r[DEFAULT_LABEL_FIELD])} for r in train]
    augmented = concatenate_datasets(
        [Dataset.from_list(clean_rows), Dataset.from_list(adv_rows)]
    ).shuffle(seed=cfg["seed"])

    def encode(batch):
        enc = tokenizer(batch[DEFAULT_TEXT_FIELD], truncation=True,
                        padding="max_length", max_length=cfg["max_length"])
        enc["labels"] = [label2id[str(l)] for l in batch[DEFAULT_LABEL_FIELD]]
        return enc

    tok = DatasetDict({
        "train": augmented.map(encode, batched=True, remove_columns=augmented.column_names),
        "test": test.map(encode, batched=True, remove_columns=test.column_names),
    })

    # ── 3. Continue fine-tuning from the clean checkpoint ────────────────────
    print(f"\n[3/3] Adversarial fine-tuning for {cfg['epochs']} epoch(s) ...")
    model.train()
    metric = evaluate.load("accuracy")
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(MODELS_DIR / f"tlink_{cfg['arch']}_robust_checkpoints"),
            num_train_epochs=cfg["epochs"],
            learning_rate=cfg["learning_rate"],
            per_device_train_batch_size=cfg["batch_size"],
            per_device_eval_batch_size=cfg["batch_size"],
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            logging_steps=50,
            seed=cfg["seed"],
            report_to="none",
        ),
        train_dataset=tok["train"],
        eval_dataset=tok["test"],
        tokenizer=tokenizer,
        compute_metrics=lambda p: metric.compute(predictions=p[0].argmax(-1), references=p[1]),
    )
    train_result = trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    eval_result = trainer.evaluate()

    stats = {
        "defense": "adversarial_training",
        "base_checkpoint": str(clean_ckpt.relative_to(ROOT)),
        "arch": cfg["arch"],
        "augmentation_attack": cfg["attack"],
        "train_examples_attacked": sum(counts.values()),
        "augmentation_attack_results": counts,
        "adversarial_examples_added": len(adv_rows),
        "clean_train_examples": len(train),
        "epochs": cfg["epochs"],
        "learning_rate": cfg["learning_rate"],
        "seed": cfg["seed"],
        "final_train_loss": round(train_result.training_loss, 4),
        "clean_test_accuracy": round(eval_result.get("eval_accuracy", 0.0), 4),
    }
    with (out_dir / "training_stats.json").open("w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n[defense] Saved hardened model to {out_dir}")
    print(f"[defense] Clean test accuracy: {stats['clean_test_accuracy'] * 100:.2f}%")
    print("\nNext: add this to `models:` in configs/experiment.yaml and run `python run.py`:")
    print(f"  - arch: {cfg['arch']}_robust\n    checkpoint: models/tlink_{cfg['arch']}_robust")
    print("Then compare:  python codes/08_compare_defense.py")


if __name__ == "__main__":
    main()
