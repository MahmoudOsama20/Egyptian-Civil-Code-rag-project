"""Text clean-up that is safe for display, plus normalization for search only.

Display text (``text_ar``) keeps the law's wording. We only repair artefacts
of the PDF export: swapped brackets and inconsistent paragraph enumerators.
Spelling fixes come exclusively from the reviewed ``data/corrections.csv`` and
every one applied is recorded on the article.

``normalize_ar_for_search`` produces a separate field for BM25 and embeddings;
it must never be shown to a user.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_ORDINALS = "أولا|ثانيا|ثالثا|رابعا|خامسا|سادسا|سابعا|ثامنا|تاسعا|عاشرا"
# "(١)", "١)", ")١(", "(أ(", "( جـ(", "( أولا (" ... at the start of a paragraph.
_AR_ENUM = re.compile(rf"^\s*[()]?\s*([0-9\u0660-\u0669]+|[\u0621-\u064a]\u0640?|{_ORDINALS})\s*[()]\s*")
_EN_ENUM = re.compile(r"^\s*\(?\s*(\d+|[a-z])\s*\)\s*")

_TASHKEEL = re.compile(r"[ً-ٰٟ]")
_TATWEEL = "ـ"
_ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})


def to_western_digits(text: str) -> str:
    return text.translate(ARABIC_INDIC)


def parse_int(text: str) -> int:
    return int(to_western_digits(text))


def repair_brackets(text: str) -> str:
    """Pair up unmatched round brackets left behind by the visual-order export.

    ")X(" -> "(X)", "(X(" -> "(X)", ")X)" -> "(X)". Balanced text is untouched.
    """
    chars = list(text)
    stack: list[int] = []
    unmatched: list[int] = []
    for i, ch in enumerate(chars):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                stack.pop()
            else:
                unmatched.append(i)
    unmatched = sorted(unmatched + stack)
    # Pair neighbours; with an odd count the last bracket stays as it is.
    for a, b in zip(unmatched[0::2], unmatched[1::2], strict=False):
        if b - a <= 120:
            chars[a], chars[b] = "(", ")"
    return "".join(chars)


def canonical_enumerator_ar(text: str) -> str:
    """Rewrite a leading paragraph enumerator as "(١) ", "(أ) " or "(أولا) "."""
    m = _AR_ENUM.match(text)
    if not m:
        return text
    return f"({m.group(1)}) {text[m.end() :].lstrip()}"


_STRANDED_PERIOD = re.compile(r"(\s)\.([0-9\u0660-\u0669][0-9\u0660-\u0669/]*)\s*$")


def fix_stranded_period(text: str) -> str:
    """ "... سنة .١٩٤٩" -> "... سنة ١٩٤٩." (sentence-final period exported before a number)."""
    return _STRANDED_PERIOD.sub(r"\1\2.", text)


_INLINE_ITEM = re.compile(r"(?:^|(?<=\s))([0-9\u0660-\u0669]{1,2})\s*-\s*(\.?)\s*(?=[\u0621-\u064a])")


def split_inline_list_ar(text: str) -> list[str]:
    """Split "١- ... ٢- ... ٣- ..." held in one paragraph into one paragraph per item.

    Only a run numbered 1, 2, 3, ... from the start of the paragraph counts, so a
    number that merely precedes a hyphen mid-sentence is left alone. The export
    sometimes moves an item's final period to just after the next item's number
    ("الوقت ٢- .قيمة"); that period is moved back ("الوقت." / "٢- قيمة").
    """
    run: list[re.Match[str]] = []
    for m in _INLINE_ITEM.finditer(text):
        expected = len(run) + 1
        if parse_int(m.group(1)) == expected and (run or m.start() == 0):
            run.append(m)
    if len(run) < 2:
        return [text]
    items = []
    for i, m in enumerate(run):
        end = run[i + 1].start() if i + 1 < len(run) else len(text)
        body = text[m.end() : end].strip()
        items.append(f"{m.group(1)}- {body}")
        if m.group(2) and i > 0 and not re.search(r"[.:\u061b!?]$", items[i - 1]):
            items[i - 1] += "."
    return items


def clean_ar_paragraph(text: str) -> str:
    return fix_stranded_period(canonical_enumerator_ar(repair_brackets(text))).strip()


def clean_en_paragraph(text: str) -> str:
    text = text.strip()
    return re.sub(r"^\*\s*", "", text)  # "* Articles 54-80 ..." footnote marker


def normalize_ar_for_search(text: str) -> str:
    """Aggressive normalization for BM25 / embeddings. Never display this."""
    text = _TASHKEEL.sub("", text).replace(_TATWEEL, "")
    text = text.translate(_ALEF)
    text = to_western_digits(text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Correction:
    wrong: str
    right: str
    note: str

    def pattern(self) -> re.Pattern[str]:
        # Whole Arabic word only (an attached و/ف/ب/ل prefix is its own entry).
        return re.compile(rf"(?<![\u0621-\u064a]){re.escape(self.wrong)}(?![\u0621-\u064a])")


def load_corrections(path: str | Path) -> list[Correction]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("wrong") and not r["wrong"].startswith("#")]
    return [Correction(r["wrong"].strip(), r["right"].strip(), (r.get("note") or "").strip()) for r in rows]


def apply_corrections(text: str, corrections: list[Correction]) -> tuple[str, dict[str, int]]:
    """Apply word corrections; return the new text and {"wrong→right": count}."""
    applied: dict[str, int] = {}
    for c in corrections:
        text, n = c.pattern().subn(c.right, text)
        if n:
            applied[f"{c.wrong}→{c.right}"] = applied.get(f"{c.wrong}→{c.right}", 0) + n
    return text, applied
