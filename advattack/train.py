"""Fine-tune a sequence classifier on TLINK.

    python train.py --arch bert
    python train.py --arch roberta --epochs 3
    python train.py --base-model distilbert-base-uncased --name distilbert

Model selection uses the validation split; the test split is only scored once at
the end (the old scripts picked the best epoch on test and then attacked test).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from .config import MODELS_DIR

PRESETS = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "distilbert": "distilbert-base-uncased",
    "deberta": "microsoft/deberta-v3-base",
    "electra": "google/electra-base-discriminator",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",
}

# Decoder LLMs are fine-tuned with LoRA by default (full fine-tuning does not fit in 6 GB).
LORA_BY_DEFAULT = {"qwen3-0.6b", "qwen2.5-0.5b"}

DATASET = "mdg-nlp/tlink-extr-classification-sentence"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=sorted(PRESETS), help="preset base model")
    p.add_argument("--base-model", help="any Hugging Face model id (overrides --arch)")
    p.add_argument("--name", help="output folder suffix: models/tlink_<name>_final")
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-samples", type=int, help="subsample train set (quick experiments)")
    p.add_argument("--lora", action=argparse.BooleanOptionalAction, default=None,
                   help="LoRA fine-tuning (default: on for decoder LLM presets); merged into the saved model")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--grad-checkpointing", action="store_true", help="trade speed for memory")
    args = p.parse_args(argv)
    if not (args.arch or args.base_model):
        p.error("give --arch or --base-model")
    return args


def main(argv=None) -> None:
    import torch
    from datasets import load_dataset
    from sklearn.metrics import classification_report, f1_score
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    from .data import label_mappings

    args = parse_args(argv)
    base = args.base_model or PRESETS[args.arch]
    name = args.name or args.arch or base.split("/")[-1]
    out_dir = MODELS_DIR / f"tlink_{name}_final"
    ckpt_dir = MODELS_DIR / f"tlink_{name}_checkpoints"
    set_seed(args.seed)

    ds = load_dataset(args.dataset)
    if "validation" not in ds:
        split = ds["train"].train_test_split(test_size=0.1, seed=args.seed)
        ds["train"], ds["validation"] = split["train"], split["test"]
    if args.max_train_samples:
        ds["train"] = ds["train"].shuffle(seed=args.seed).select(range(min(args.max_train_samples, len(ds["train"]))))

    label2id, id2label = label_mappings(ds["train"]["label"])
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    use_lora = args.lora if args.lora is not None else (args.arch in LORA_BY_DEFAULT)

    def prep(batch):
        enc = tok(batch["text"], truncation=True, max_length=args.max_length)
        enc["labels"] = [label2id[str(y)] for y in batch["label"]]
        return enc

    keep = {"input_ids", "attention_mask", "token_type_ids", "labels"}
    tokenized = ds.map(prep, batched=True)
    tokenized = tokenized.remove_columns([c for c in tokenized["train"].column_names if c not in keep])

    # LoRA: load the frozen base in bf16 to halve memory (fp32 Qwen3-0.6B overflowed 6 GB and crawled).
    lora_dtype = torch.bfloat16 if (use_lora and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else None
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(label2id), label2id=label2id, id2label=id2label,
        **({"torch_dtype": lora_dtype} if lora_dtype else {}),
    )
    model.config.pad_token_id = tok.pad_token_id
    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ))
        # Keep every trainable tensor (LoRA adapters + classification head) in fp32;
        # only the frozen base stays bf16. A bf16 head learned very slowly.
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        model.print_trainable_parameters()

    def compute_metrics(pred):
        logits, labels = pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float((preds == labels).mean()),
            "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        }

    fp16 = torch.cuda.is_available()
    targs = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size if use_lora else args.batch_size * 2,
        gradient_checkpointing=args.grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.grad_checkpointing else None,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.06,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=fp16 and not (use_lora and torch.cuda.is_bf16_supported()),
        bf16=use_lora and torch.cuda.is_bf16_supported(),
        seed=args.seed,
        report_to="none",
        dataloader_num_workers=0,
        disable_tqdm=not sys.stdout.isatty(),  # plain log lines when writing to a file
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    t0 = time.time()
    train_result = trainer.train()
    val = trainer.evaluate(tokenized["validation"], metric_key_prefix="val")
    test_pred = trainer.predict(tokenized["test"], metric_key_prefix="test")
    preds = np.argmax(test_pred.predictions, axis=-1)
    names = [id2label[i] for i in range(len(id2label))]
    report = classification_report(test_pred.label_ids, preds, labels=list(range(len(names))),
                                   target_names=names, zero_division=0, output_dict=True)

    if use_lora:
        merged = trainer.model.merge_and_unload()
        merged.config.pad_token_id = tok.pad_token_id
        merged.save_pretrained(str(out_dir))
    else:
        trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))


    stats = {
        "name": name,
        "base_model": base,
        "dataset": args.dataset,
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "lora": bool(use_lora),
        "train_samples": len(tokenized["train"]),
        "val_samples": len(tokenized["validation"]),
        "test_samples": len(tokenized["test"]),
        "final_train_loss": round(train_result.training_loss, 4),
        "val_accuracy": round(val["val_accuracy"], 4),
        "val_macro_f1": round(val["val_macro_f1"], 4),
        "test_accuracy": round(test_pred.metrics["test_accuracy"], 4),
        "test_macro_f1": round(test_pred.metrics["test_macro_f1"], 4),
        "test_per_class": report,
        "train_minutes": round((time.time() - t0) / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (out_dir / "training_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved {out_dir}")
    print(f"val acc {stats['val_accuracy']:.4f} / macro-F1 {stats['val_macro_f1']:.4f} | "
          f"test acc {stats['test_accuracy']:.4f} / macro-F1 {stats['test_macro_f1']:.4f} | "
          f"{stats['train_minutes']} min")


if __name__ == "__main__":
    main()
