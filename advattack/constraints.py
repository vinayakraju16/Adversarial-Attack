"""Constraint that keeps TLINK entity markers and the marked words untouched.

TLINK inputs look like ``... ties have <e1>dipped</e1> to a new low ... in <t1>late September</t1>.``
The label is the temporal relation between the marked items, so an attack that
rewrites ``dipped``, ``late September`` or the tags themselves changes the
question, not just the wording. Those edits are not valid adversarial examples.
"""

from __future__ import annotations

import re

from textattack.constraints import PreTransformationConstraint

MARKER_SPAN = re.compile(r"<([et]\d+)>(.*?)</\1>", re.DOTALL)
MARKER_TAG = re.compile(r"</?[et]\d+>")


def protected_char_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges covering every marked span, tags included, plus stray tags."""
    spans = [(m.start(), m.end()) for m in MARKER_SPAN.finditer(text)]
    spans += [(m.start(), m.end()) for m in MARKER_TAG.finditer(text)]
    return spans


def word_char_offsets(text: str, words: list[str]) -> list[tuple[int, int]]:
    offsets, cursor = [], 0
    for w in words:
        start = text.find(w, cursor)
        if start < 0:  # should not happen; fall back to "unknown" position
            offsets.append((-1, -1))
            continue
        offsets.append((start, start + len(w)))
        cursor = start + len(w)
    return offsets


def protected_word_indices(text: str, words: list[str]) -> set[int]:
    spans = protected_char_spans(text)
    protected = set()
    for i, (s, e) in enumerate(word_char_offsets(text, words)):
        if s < 0 or any(s < pe and e > ps for ps, pe in spans):
            protected.add(i)
    return protected


class ProtectEntityMarkers(PreTransformationConstraint):
    """Forbid changes to words inside or forming ``<e1>…</e1>`` / ``<t1>…</t1>`` markers."""

    def _get_modifiable_indices(self, current_text):
        protected = protected_word_indices(current_text.text, current_text.words)
        return set(range(len(current_text.words))) - protected

    def check_compatibility(self, transformation):
        return True
