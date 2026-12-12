"""Read the PDF's tagged table structure into rows of bilingual cells.

The Word export is a tagged PDF: every page carries a structure tree of
``Table > TR > TH/TD > P > Span`` whose marked-content ids (mcids) point at the
glyphs. One table row holds one article (or one heading), with the Arabic cell
first and the English cell second, so the tree gives us exact bilingual
alignment and real paragraph breaks without guessing columns from coordinates.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber

from .glyphs import Glyph, rebuild_ltr, rebuild_rtl, script_counts

log = logging.getLogger(__name__)


@dataclass
class Paragraph:
    text: str
    bold_ratio: float  # share of non-space glyphs set in a bold font


@dataclass
class Row:
    page: int  # 1-based page number
    index: int  # row index on the page, in reading order
    table: int  # table index on the page
    ar: list[Paragraph] = field(default_factory=list)
    en: list[Paragraph] = field(default_factory=list)
    single_cell: bool = False

    def texts(self, lang: str) -> list[str]:
        return [p.text for p in getattr(self, lang) if p.text]

    @property
    def bold_ratio(self) -> float:
        paras = [p for p in self.ar + self.en if p.text]
        if not paras:
            return 0.0
        weights = [len(p.text) for p in paras]
        return sum(p.bold_ratio * w for p, w in zip(paras, weights, strict=True)) / sum(weights)

    @property
    def is_empty(self) -> bool:
        return not self.texts("ar") and not self.texts("en")


def _mcids(node: dict[str, Any]) -> list[int]:
    ids = list(node.get("mcids") or [])
    for child in node.get("children", []):
        ids.extend(_mcids(child))
    return ids


def _paragraph(glyphs: list[Glyph], rtl: bool) -> Paragraph:
    text = rebuild_rtl(glyphs) if rtl else rebuild_ltr(glyphs)
    solid = [g for g in glyphs if g.text.strip()]
    bold = sum(g.bold for g in solid) / len(solid) if solid else 0.0
    return Paragraph(text=text, bold_ratio=bold)


def _cell_language(glyphs: list[Glyph], page_width: float) -> str:
    arabic, latin = script_counts("".join(g.text for g in glyphs))
    if arabic or latin:
        return "ar" if arabic >= latin else "en"
    # Empty cell: decide by position (the Arabic column is on the right).
    if glyphs:
        return "ar" if min(g.x0 for g in glyphs) > page_width * 0.45 else "en"
    return "unknown"


# Marker for a glyph the source PDF draws as a tiny embedded image (a broken-glyph
# box that a reader also sees on the page) instead of as text. Keeping a marker in
# the text makes the damage visible and countable, and lets data/corrections.csv
# repair each damaged word exactly instead of matching a plausible-looking word.
MISSING_GLYPH = "\ufffd"
_INLINE_IMAGE_MAX = (40.0, 20.0)  # width, height in points; larger images are figures


def _inline_image_glyphs(page: Any) -> Iterator[tuple[int, Glyph]]:
    chars = [c for c in page.chars if c.get("upright", True)]
    for im in page.images:
        if im.get("mcid") is None:
            continue
        if im["x1"] - im["x0"] > _INLINE_IMAGE_MAX[0] or im["bottom"] - im["top"] > _INLINE_IMAGE_MAX[1]:
            continue
        middle = (im["top"] + im["bottom"]) / 2
        same_line = [c for c in chars if c["top"] <= middle <= c["bottom"]]
        if same_line:  # sit on the baseline of the nearest character of that line
            nearest = min(same_line, key=lambda c: min(abs(c["x0"] - im["x1"]), abs(c["x1"] - im["x0"])))
            baseline = float(nearest["matrix"][5])
        else:
            baseline = float(im["y0"])
        yield im["mcid"], Glyph(MISSING_GLYPH, float(im["x0"]), float(im["x1"]), baseline, float(im["top"]))


def _rows_on_page(page: Any) -> Iterator[Row]:
    by_mcid: dict[int, list[Glyph]] = defaultdict(list)
    for char in page.chars:
        if char.get("mcid") is not None and char.get("upright", True):
            by_mcid[char["mcid"]].append(Glyph.from_pdfplumber(char))
    for mcid, glyph in _inline_image_glyphs(page):
        by_mcid[mcid].append(glyph)

    counters = {"row": 0, "table": -1}

    def walk(node: dict[str, Any]) -> Iterator[Row]:
        kind = node.get("type")
        if kind == "Table":
            counters["table"] += 1
        if kind == "TR":
            cells = [c for c in node.get("children", []) if c.get("type") in ("TH", "TD")]
            row = Row(
                page=page.page_number, index=counters["row"], table=counters["table"], single_cell=len(cells) == 1
            )
            counters["row"] += 1
            for cell in cells:
                paragraphs = [[g for i in _mcids(p) for g in by_mcid.get(i, [])] for p in cell.get("children", [])]
                cell_glyphs = [g for p in paragraphs for g in p]
                lang = _cell_language(cell_glyphs, float(page.width))
                if lang == "unknown":
                    continue
                target = row.ar if lang == "ar" else row.en
                target.extend(_paragraph(p, rtl=lang == "ar") for p in paragraphs if p)
            yield row
            return
        for child in node.get("children", []):
            yield from walk(child)

    for root in page.structure_tree:
        yield from walk(root)


def read_rows(pdf_path: str | Path) -> list[Row]:
    """All table rows of the document, in reading order."""
    rows: list[Row] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_rows = list(_rows_on_page(page))
            if not page_rows:
                log.warning("page %d: no table rows found in the structure tree", page.page_number)
            rows.extend(page_rows)
    return rows
