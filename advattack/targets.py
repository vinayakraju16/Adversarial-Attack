"""Models that can be attacked: fine-tuned Hugging Face classifiers and local LLMs via Ollama.

Every target exposes the TextAttack ``ModelWrapper`` interface (a callable that maps
a list of strings to an (n, num_labels) array of probabilities) plus ``id2label``.
"""

from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
from textattack.models.wrappers import HuggingFaceModelWrapper, ModelWrapper

from .config import resolve_path


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# --------------------------------------------------------------------------- HF


class HFTarget(HuggingFaceModelWrapper):
    """Fine-tuned sequence classifier. Truncates at the configured max_length
    (the stock wrapper silently used the tokenizer's own limit, e.g. 512)."""

    def __init__(self, checkpoint: str, device: torch.device, max_length: int, batch_size: int = 32):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = resolve_path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}. Train it first: python train.py --arch <arch>")
        tokenizer = AutoTokenizer.from_pretrained(path)
        tokenizer.model_max_length = max_length
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        super().__init__(model, tokenizer)
        self.device = device
        self.batch_size = batch_size
        self.id2label = {int(k): str(v) for k, v in model.config.id2label.items()}

    def __call__(self, text_input_list):
        outs = []
        for i in range(0, len(text_input_list), self.batch_size):
            batch = list(text_input_list[i : i + self.batch_size])
            enc = self.tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outs.append(torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu())
        return torch.cat(outs, dim=0)


# ----------------------------------------------------------------------- Ollama

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

LABEL_DESCRIPTIONS = {
    "AFTER": "the <e1> event happens after the other marked item",
    "BEFORE": "the <e1> event happens before the other marked item",
    "DURING": "the <e1> event happens during the other marked item",
    "IDENTITY": "both marked items refer to the same event",
    "INCLUDES": "the <e1> event's time span contains the other marked item",
    "IS_INCLUDED": "the <e1> event happens within the other marked item's time span",
    "NONE": "no temporal relation is stated",
    "SIMULTANEOUS": "both happen at the same time",
}


def system_prompt(labels: list[str]) -> str:
    opts = "\n".join(f"{LETTERS[i]}) {lab}: {LABEL_DESCRIPTIONS.get(lab, lab)}" for i, lab in enumerate(labels))
    return (
        "Classify the temporal relation between two marked items in a sentence. "
        "The first item is marked <e1>...</e1>; the other is marked <e2>...</e2> (an event) "
        "or <t1>...</t1> (a time expression). Give the relation of <e1> relative to the other item.\n\n"
        f"Options:\n{opts}\n\n"
        "Reply with the option letter only."
    )


def build_messages(text: str, labels: list[str], examples: list[tuple[str, str]]) -> list[dict[str, str]]:
    """Chat messages: instructions, then each few-shot example as its own user/assistant turn."""
    msgs = [{"role": "system", "content": system_prompt(labels)}]
    for t, y in examples:
        if y in labels:
            msgs += [{"role": "user", "content": f"Sentence: {t}"},
                     {"role": "assistant", "content": LETTERS[labels.index(y)]}]
    msgs.append({"role": "user", "content": f"Sentence: {text}"})
    return msgs


def build_prompt(text: str, labels: list[str], examples: list[tuple[str, str]]) -> str:
    """Plain-text rendering of build_messages (for logging and tests)."""
    return "\n\n".join(f"[{m['role']}] {m['content']}" for m in build_messages(text, labels, examples))


def letter_distribution(top_logprobs: list[dict[str, Any]], n_labels: int, floor: float = 1e-6) -> np.ndarray:
    """Turn the first generated token's top log-probabilities into a distribution over option letters."""
    probs = np.full(n_labels, 0.0)
    for item in top_logprobs or []:
        tok = "".join(ch for ch in item.get("token", "") if ch.isalpha()).upper()
        if len(tok) == 1 and tok in LETTERS[:n_labels]:
            probs[LETTERS.index(tok)] += math.exp(item.get("logprob", -100.0))
    probs = probs + floor
    return probs / probs.sum()


class OllamaTarget(ModelWrapper):
    """Zero/few-shot LLM classifier served by a local Ollama instance.

    Scores come from the log-probability of each option letter in the first
    output token, so score-based attacks (PWWS, TextFooler, ...) work against it.
    Responses are cached: attacks re-query the same strings often.
    """

    def __init__(
        self,
        model: str,
        labels: list[str],
        examples: list[tuple[str, str]] | None = None,
        host: str = "http://localhost:11434",
        workers: int = 4,
        timeout: float = 120.0,
        top_logprobs: int = 20,
    ):
        import requests

        self.model_name = model
        self.labels = list(labels)
        self.examples = examples or []
        self.host = host.rstrip("/")
        self.workers = workers
        self.timeout = timeout
        self.top_logprobs = top_logprobs
        self.id2label = dict(enumerate(self.labels))
        self.model = self  # TextAttack inspects .model for some recipes
        self._session = requests.Session()
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self.num_calls = 0
        self._check_server()

    def _check_server(self) -> None:
        try:
            tags = self._session.get(f"{self.host}/api/tags", timeout=10).json()
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Ollama is not reachable at {self.host}. Start it with `ollama serve`.") from e
        names = {m["name"] for m in tags.get("models", [])}
        if self.model_name not in names and f"{self.model_name}:latest" not in names:
            raise RuntimeError(f"Ollama model {self.model_name!r} not pulled. Run: ollama pull {self.model_name}")

    def _query(self, text: str) -> np.ndarray:
        with self._lock:
            hit = self._cache.get(text)
        if hit is not None:
            return hit
        payload = {
            "model": self.model_name,
            "messages": build_messages(text, self.labels, self.examples),
            "stream": False,
            "think": False,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "keep_alive": "30m",
            "options": {"temperature": 0, "num_predict": 1, "seed": 0},
        }
        resp = self._session.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        lp = data.get("logprobs") or []
        dist = letter_distribution(lp[0].get("top_logprobs", []) if lp else [], len(self.labels))
        with self._lock:
            self._cache[text] = dist
            self.num_calls += 1
        return dist

    def __call__(self, text_input_list):
        texts = list(text_input_list)
        if len(texts) == 1 or self.workers <= 1:
            return np.stack([self._query(t) for t in texts])
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return np.stack(list(pool.map(self._query, texts)))

    def get_grad(self, text_input):
        raise NotImplementedError("Ollama targets are black-box: gradient attacks (hotflip) are not supported.")


# ---------------------------------------------------------------------- factory


def build_target(spec: dict[str, Any], runtime: dict[str, Any], labels: list[str], fewshot: list[tuple[str, str]]):
    if spec["type"] == "hf":
        return HFTarget(
            spec["checkpoint"],
            resolve_device(runtime.get("device", "auto")),
            int(spec.get("max_length", runtime.get("max_length", 256))),
            int(runtime.get("batch_size", 32)),
        )
    if spec["type"] == "ollama":
        k = int(spec.get("fewshot", 0))
        return OllamaTarget(
            spec["model"],
            labels,
            examples=fewshot[:k] if k else [],
            host=spec.get("host", "http://localhost:11434"),
            workers=int(spec.get("workers", 4)),
        )
    raise ValueError(f"Unknown target type: {spec['type']}")
