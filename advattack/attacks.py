"""Attack recipe registry and builder."""

from __future__ import annotations

import importlib

ATTACK_REGISTRY: dict[str, str] = {
    "textfooler": "TextFoolerJin2019",
    "textbugger": "TextBuggerLi2018",
    "bertattack": "BERTAttackLi2020",
    "bae": "BAEGarg2019",
    "pwws": "PWWSRen2019",
    "a2t": "A2TYoo2021",
    "clare": "CLARE2020",
    "genetic": "GeneticAlgorithmAlzantot2018",
    "faster_genetic": "FasterGeneticAlgorithmJia2019",
    "pso": "PSOZang2020",
    "hotflip": "HotFlipEbrahimi2017",
    "deepwordbug": "DeepWordBugGao2018",
    "pruthi": "Pruthi2019",
    "morpheus": "MorpheusTan2020",
    "input_reduction": "InputReductionFeng2018",
}

# Attacks that need gradients (white-box) and so cannot run against API/LLM targets.
WHITE_BOX = {"hotflip"}

# TextAttack's gradient word swap (HotFlip) only accepts its own word-level LSTM models
# (textattack.shared.validators.validate_model_gradient_word_swap_compatibility), so it
# cannot run on subword-tokenised transformers such as BERT, RoBERTa or Qwen.
WORD_LEVEL_MODELS_ONLY = {"hotflip"}


def _patch_textattack() -> None:
    """Some TextAttack releases pass `truncate_words_to`, which newer GreedyWordSwapWIR rejects."""
    import textattack

    _patch_bert_attack_subwords()
    _patch_torchfile()
    cls = textattack.search_methods.GreedyWordSwapWIR
    if getattr(cls, "_advattack_patched", False):
        return
    orig = cls.__init__

    def patched(self, *a, **kw):
        kw.pop("truncate_words_to", None)
        orig(self, *a, **kw)

    cls.__init__ = patched
    cls._advattack_patched = True


def _patch_torchfile() -> None:
    """Torch7 files (used by the Learning-to-Write LM in faster_genetic) store 8-byte longs.
    torchfile reads them with array('l'), which is 4 bytes on Windows, so word_freq loads
    empty and every query fails. Force 8-byte longs and supply the py2 `xrange` that
    branch still uses."""
    import struct

    if struct.calcsize("l") == 8:
        return
    try:
        import torchfile
    except ImportError:
        return
    if getattr(torchfile, "_advattack_patched", False):
        return
    torchfile.xrange = range
    orig = torchfile.load

    def load(path, **kw):
        kw.setdefault("force_8bytes_long", True)
        return orig(path, **kw)

    torchfile.load = load
    torchfile._advattack_patched = True


# BERT-Attack scores every combination of top-K subword predictions (K**n for a word
# split into n subwords), which hangs for hours on long tokens. The reference
# implementation (LinyangLee/BERT-Attack) skips words with more than 4 subwords.
MAX_BERT_ATTACK_SUBWORDS = 4


def _patch_bert_attack_subwords() -> None:
    """Cap subword combinations in WordSwapMaskedLM(method="bert-attack") and sort
    candidates by perplexity (upstream calls sorted() but discards the result)."""
    import itertools

    import torch
    from textattack.shared import utils
    from textattack.transformations import WordSwapMaskedLM

    if getattr(WordSwapMaskedLM, "_advattack_patched", False):
        return

    def replacement_words(self, current_text, index, id_preds, masked_lm_logits):
        masked_text = current_text.replace_word_at_index(index, self._lm_tokenizer.mask_token)
        current_ids = self._encode_text(masked_text.text)["input_ids"].tolist()[0]
        word_tokens = self._lm_tokenizer.encode(current_text.words[index], add_special_tokens=False)
        try:
            masked_index = current_ids.index(self._lm_tokenizer.mask_token_id)
        except ValueError:
            return []
        target_ids_pos = list(range(masked_index, min(masked_index + len(word_tokens), self.max_length)))
        if not target_ids_pos or len(target_ids_pos) > MAX_BERT_ATTACK_SUBWORDS:
            return []
        if len(target_ids_pos) == 1:
            out = []
            for tok_id in id_preds[target_ids_pos[0]].tolist():
                token = self._lm_tokenizer.convert_ids_to_tokens(tok_id)
                if utils.is_one_word(token) and not utils.check_if_subword(
                    token, self._language_model.config.model_type, index == 0
                ):
                    out.append(token)
            return out
        pos = torch.tensor(target_ids_pos)
        logits = torch.index_select(masked_lm_logits, 0, pos)
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        results = []
        for bpe_tokens in itertools.product(*[id_preds[i].tolist() for i in target_ids_pos]):
            ids = torch.tensor(bpe_tokens, dtype=torch.long)
            perplexity = torch.exp(loss_fn(logits, ids).mean()).item()
            word = "".join(self._lm_tokenizer.convert_ids_to_tokens(list(bpe_tokens))).replace("##", "")
            if utils.is_one_word(word):
                results.append((word, perplexity))
        results.sort(key=lambda x: x[1])
        return [w for w, _ in results[: self.max_candidates]]

    WordSwapMaskedLM._bert_attack_replacement_words = replacement_words
    WordSwapMaskedLM._advattack_patched = True


def build_attack(name: str, model_wrapper, protect_entity_markers: bool = True, query_budget: int | None = None):
    if name not in ATTACK_REGISTRY:
        raise ValueError(f"Unknown attack {name!r}. Options: {sorted(ATTACK_REGISTRY)}")
    _patch_textattack()
    from textattack import Attack

    recipe = getattr(importlib.import_module("textattack.attack_recipes"), ATTACK_REGISTRY[name])
    attack = recipe.build(model_wrapper)
    if query_budget:
        attack.goal_function.query_budget = int(query_budget)
    if protect_entity_markers:
        from .constraints import ProtectEntityMarkers

        attack = Attack(
            attack.goal_function,
            list(attack.constraints) + list(attack.pre_transformation_constraints) + [ProtectEntityMarkers()],
            attack.transformation,
            attack.search_method,
        )
    return attack
