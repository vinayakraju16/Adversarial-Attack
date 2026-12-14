"""
attacks.py: single source of truth for the supported TextAttack recipes.

The registry is plain data (no textattack import at module load) so tests and
config validation can run without the ML stack installed.
"""

from __future__ import annotations

import importlib

ATTACK_REGISTRY: dict[str, tuple[str, str]] = {
    "textfooler":      ("textattack.attack_recipes", "TextFoolerJin2019"),
    "textbugger":      ("textattack.attack_recipes", "TextBuggerLi2018"),
    "bertattack":      ("textattack.attack_recipes", "BERTAttackLi2020"),
    "bae":             ("textattack.attack_recipes", "BAEGarg2019"),
    "pwws":            ("textattack.attack_recipes", "PWWSRen2019"),
    "a2t":             ("textattack.attack_recipes", "A2TYoo2021"),
    "clare":           ("textattack.attack_recipes", "CLARELi2020"),
    "genetic":         ("textattack.attack_recipes", "GeneticAlgorithmAlzantot2018"),
    "faster_genetic":  ("textattack.attack_recipes", "FasterGeneticAlgorithmJia2019"),
    "pso":             ("textattack.attack_recipes", "PSOZang2020"),
    "hotflip":         ("textattack.attack_recipes", "HotFlipEbrahimi2018"),
    "deepwordbug":     ("textattack.attack_recipes", "DeepWordBugGao2018"),
    "pruthi":          ("textattack.attack_recipes", "Pruthi2019"),
    "morpheus":        ("textattack.attack_recipes", "MorpheusTan2020"),
    "input_reduction": ("textattack.attack_recipes", "InputReductionFeng2018"),
}

# Attacks that are cheap enough to run over thousands of training examples.
# A2T was designed specifically for adversarial training (Yoo & Qi, 2021).
FAST_ATTACKS_FOR_TRAINING = ("a2t", "deepwordbug", "textbugger", "pwws")


def validate_attack_name(name: str) -> None:
    if name not in ATTACK_REGISTRY:
        raise ValueError(f"Unknown attack '{name}'. Options: {sorted(ATTACK_REGISTRY)}")


def build_attack(name: str, model_wrapper):
    """Instantiate a TextAttack recipe by its short name."""
    validate_attack_name(name)
    module, cls = ATTACK_REGISTRY[name]
    return getattr(importlib.import_module(module), cls).build(model_wrapper)
