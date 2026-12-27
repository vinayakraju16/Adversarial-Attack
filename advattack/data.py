"""Dataset loading, label mappings and reproducible sampling."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from datasets import Dataset, load_dataset


def load_split(name: str, split: str) -> Dataset:
    return load_dataset(name, split=split)


def label_mappings(labels: list[Any]) -> tuple[dict[str, int], dict[int, str]]:
    names = sorted({str(x) for x in labels})
    label2id = {n: i for i, n in enumerate(names)}
    return label2id, {i: n for n, i in label2id.items()}


def sample_indices(labels: list[Any], n: int | None, seed: int, stratify: bool = True) -> list[int]:
    """Pick `n` row indices reproducibly.

    Taking the first n rows (the old behaviour) gives a biased sample whenever a
    split is sorted or grouped by document. With `stratify`, each class keeps its
    share of the split (at least one example per class when n allows).
    """
    total = len(labels)
    if n is None or n >= total:
        return list(range(total))
    rng = random.Random(seed)
    if not stratify:
        return sorted(rng.sample(range(total), n))

    by_class: dict[str, list[int]] = defaultdict(list)
    for i, y in enumerate(labels):
        by_class[str(y)].append(i)
    classes = sorted(by_class)
    quota = {c: max(1, round(n * len(by_class[c]) / total)) if n >= len(classes) else 0 for c in classes}
    # Fix rounding so the quotas sum to exactly n, adjusting the largest classes.
    order = sorted(classes, key=lambda c: -len(by_class[c]))
    diff = n - sum(quota.values())
    k = 0
    while diff != 0:
        c = order[k % len(order)]
        if diff > 0 and quota[c] < len(by_class[c]):
            quota[c] += 1
            diff -= 1
        elif diff < 0 and quota[c] > 1:
            quota[c] -= 1
            diff += 1
        k += 1
        if k > 10 * n + 10:
            break
    picked: list[int] = []
    for c in classes:
        picked.extend(rng.sample(by_class[c], min(quota[c], len(by_class[c]))))
    return sorted(picked)


def fewshot_examples(ds_name: str, text_field: str, label_field: str, seed: int) -> list[tuple[str, str]]:
    """One short training example per class, most frequent classes first."""
    from collections import Counter

    train = load_split(ds_name, "train")
    labels = [str(x) for x in train[label_field]]
    rng = random.Random(seed)
    order = [c for c, _ in Counter(labels).most_common()]
    out = []
    for c in order:
        idx = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(idx)
        best = min(idx[:50], key=lambda i: len(train[i][text_field]))
        out.append((train[best][text_field], c))
    return out
