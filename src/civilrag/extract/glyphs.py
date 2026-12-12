"""Rebuild readable text from positioned PDF glyphs.

The Civil Code PDF stores Arabic in *visual* order: glyphs are drawn left to
right as they appear on the page. A plain text dump therefore reverses words,
splits the lam-alef ligature (لا) into "ال", reverses multi-digit numbers and
mirrors brackets. This module rebuilds *logical* text from glyph positions:

* group glyphs into lines by their baseline (not their box top, which varies
  between fonts on the same line);
* order each line right-to-left for Arabic, left-to-right for English;
* keep multi-codepoint glyphs (the lam-alef ligatures) whole;
* re-attach zero-width combining marks (tanween, shadda, ...) to the letter
  they sit on;
* flip runs of digits / Latin letters back to left-to-right and un-mirror
  brackets.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# Directional formatting characters carry no content; drop them everywhere.
_BIDI_CONTROLS = dict.fromkeys(
    map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u061c"),
    None,
)
# In visual-order RTL text, opening/closing brackets appear swapped.
_MIRROR = str.maketrans("()[]{}<>«»", ")(][}{><»«")
_DIGITS = "0-9\u0660-\u0669\u06f0-\u06f9"
# A number: digits, optionally joined by separators that sit *between* digits
# (so "١٩٤٩." keeps its sentence-final period outside the run).
_DIGIT_RUN = re.compile(rf"[{_DIGITS}]+(?:[/.,:\u066b\u066c][{_DIGITS}]+)*")
_LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_SPACES = re.compile(r"\s+")

ARABIC_LETTER = re.compile(r"[\u0621-\u064a\u0671-\u06d3\ufb50-\ufdff\ufe70-\ufeff]")
LATIN_LETTER = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class Glyph:
    """One positioned glyph, in PDF points. ``baseline`` grows upwards."""

    text: str
    x0: float
    x1: float
    baseline: float
    top: float
    bold: bool = False

    @classmethod
    def from_pdfplumber(cls, char: Mapping[str, Any]) -> Glyph:
        return cls(
            text=char["text"],
            x0=float(char["x0"]),
            x1=float(char["x1"]),
            baseline=float(char["matrix"][5]),
            top=float(char["top"]),
            bold="bold" in str(char.get("fontname", "")).lower(),
        )


def is_mark(text: str) -> bool:
    """True for a single combining mark such as tanween or shadda."""
    return len(text) == 1 and unicodedata.category(text) == "Mn"


def cluster_lines(glyphs: Iterable[Glyph], tolerance: float = 2.0) -> list[list[Glyph]]:
    """Group glyphs into lines, top of the page first, by baseline proximity."""
    lines: list[list[Glyph]] = []
    refs: list[float] = []
    for g in sorted(glyphs, key=lambda g: -g.baseline):
        if refs and abs(refs[-1] - g.baseline) <= tolerance:
            lines[-1].append(g)
        else:
            lines.append([g])
            refs.append(g.baseline)
    return lines


def _flip_ltr_runs(text: str) -> str:
    text = _DIGIT_RUN.sub(lambda m: m.group(0)[::-1], text)
    return _LATIN_RUN.sub(lambda m: m.group(0)[::-1], text)


def _attach_marks(lines: list[list[Glyph]], marks: Sequence[Glyph]) -> dict[tuple[int, int], list[Glyph]]:
    """Map each mark to (line index, glyph index) of the letter it belongs to.

    Word positions a zero-width mark just left of its letter's left edge, so
    the owner is the nearest non-space glyph whose left edge is at or right of
    the mark.
    """
    owners: dict[tuple[int, int], list[Glyph]] = {}
    if not lines:
        return owners
    line_baselines = [sum(g.baseline for g in line) / len(line) for line in lines]
    for mark in marks:
        li = min(range(len(lines)), key=lambda i: abs(line_baselines[i] - mark.baseline))
        if abs(line_baselines[li] - mark.baseline) > 8.0:
            continue  # a stray mark with no plausible line: drop it
        line = lines[li]
        candidates = [(i, g) for i, g in enumerate(line) if not g.text.isspace() and g.x0 >= mark.x0 - 0.75]
        if candidates:
            gi = min(candidates, key=lambda t: t[1].x0)[0]
        else:  # mark left of every glyph: belongs to the last letter in reading order
            gi = len(line) - 1
        owners.setdefault((li, gi), []).append(mark)
    return owners


def rebuild_rtl(glyphs: Iterable[Glyph]) -> str:
    """Rebuild logical Arabic text from visually ordered glyphs."""
    glyphs = [g for g in glyphs if g.text]
    marks = [g for g in glyphs if is_mark(g.text)]
    bases = [g for g in glyphs if not is_mark(g.text)]
    lines = [sorted(line, key=lambda g: (-g.x0, -g.x1)) for line in cluster_lines(bases)]
    owners = _attach_marks(lines, marks)
    out: list[str] = []
    for li, line in enumerate(lines):
        parts: list[str] = []
        for gi, g in enumerate(line):
            parts.append(g.text)
            parts.extend(m.text for m in owners.get((li, gi), []))
        out.append(_flip_ltr_runs("".join(parts)).translate(_MIRROR))
    return clean_spaces(" ".join(out))


def rebuild_ltr(glyphs: Iterable[Glyph]) -> str:
    """Rebuild left-to-right (English) text from glyphs."""
    lines = [sorted(line, key=lambda g: g.x0) for line in cluster_lines(g for g in glyphs if g.text)]
    return clean_spaces(" ".join("".join(g.text for g in line) for line in lines))


def clean_spaces(text: str) -> str:
    return _SPACES.sub(" ", text.translate(_BIDI_CONTROLS)).strip()


def script_counts(text: str) -> tuple[int, int]:
    """(Arabic letters, Latin letters) in ``text``."""
    return len(ARABIC_LETTER.findall(text)), len(LATIN_LETTER.findall(text))
