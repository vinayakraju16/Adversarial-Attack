"""Quick sanity check of a trained model or an Ollama target on a few test examples.

    python codes/predict.py --target bert --n 10
    python codes/predict.py --target qwen3-1.7b --n 20
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advattack.config import load_config  # noqa: E402
from advattack.data import fewshot_examples, load_split, sample_indices  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="bert", help="target name from configs/experiment.yaml")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = load_config()
    spec = next((t for t in cfg["targets"] if t["name"] == args.target), None)
    if spec is None:
        sys.exit(f"Unknown target {args.target!r}: {[t['name'] for t in cfg['targets']]}")
    d = cfg["dataset"]
    ds = load_split(d["name"], d["split"])
    labels = [str(x) for x in ds[d["label_field"]]]
    fewshot = []
    if spec["type"] == "ollama" and int(spec.get("fewshot", 0)):
        fewshot = fewshot_examples(d["name"], d["text_field"], d["label_field"], args.seed)

    from advattack.targets import build_target

    target = build_target(spec, cfg["runtime"], sorted(set(labels)), fewshot)
    idx = sample_indices(labels, args.n, args.seed, stratify=True)
    texts = [ds[i][d["text_field"]] for i in idx]
    probs = target(texts)
    probs = probs.cpu().numpy() if hasattr(probs, "cpu") else probs
    correct = 0
    for i, t, pr in zip(idx, texts, probs):
        pred = target.id2label[int(pr.argmax())]
        ok = pred == labels[i]
        correct += ok
        print(f"{'OK   ' if ok else 'WRONG'} true={labels[i]:<13} pred={pred:<13} ({pr.max():.3f})  {t[:100]!r}")
    print(f"\nAccuracy: {correct}/{len(idx)} ({100 * correct / len(idx):.1f}%)")


if __name__ == "__main__":
    main()
