"""Record schema for the corpus: one record per article of the Civil Code."""

from __future__ import annotations

import re
from typing import ClassVar

from pydantic import BaseModel, Field


class Heading(BaseModel):
    """One level of the code's hierarchy, in both languages."""

    label_en: str | None = None  # e.g. "BOOK I", "Section II", "1."
    title_en: str | None = None  # e.g. "OBLIGATIONS GENERALLY"
    label_ar: str | None = None  # e.g. "الكتاب الأول"
    title_ar: str | None = None  # e.g. "الالتزامات بوجه عام"

    def display(self, lang: str) -> str:
        label = self.label_en if lang == "en" else self.label_ar
        title = self.title_en if lang == "en" else self.title_ar
        if label and title:
            if re.fullmatch(r"\d+\.", label):  # "1." + "Laws and Rights"
                return f"{label} {title}"
            if re.fullmatch(r"[0-9\u0660-\u0669]+", label):  # "١" + "القانون والحق"
                return f"{label}- {title}"
            return f"{label}: {title}"
        return label or title or ""


class Hierarchy(BaseModel):
    part: Heading | None = None  # Preliminary Chapter / FIRST PART / SECOND PART
    book: Heading | None = None
    chapter: Heading | None = None
    section: Heading | None = None
    subsection: Heading | None = None
    topic: Heading | None = None

    LEVELS: ClassVar[tuple[str, ...]] = ("part", "book", "chapter", "section", "subsection", "topic")

    def path(self, lang: str) -> str:
        parts = []
        for level in self.LEVELS:
            heading = getattr(self, level)
            if heading is not None and heading.display(lang):
                parts.append(heading.display(lang))
        return " › ".join(parts)


class Article(BaseModel):
    article_number: int = Field(ge=1)
    document: str = "egyptian_civil_code"
    hierarchy: Hierarchy
    path_en: str
    path_ar: str
    text_ar: str
    text_en: str
    paragraphs_ar: list[str]
    paragraphs_en: list[str]
    text_ar_norm: str  # search-only normalization; never display
    cross_refs: list[int] = []
    is_repealed: bool = False
    repeal_note_ar: str | None = None
    repeal_note_en: str | None = None
    source_page: int
    citation: str
    citation_ar: str
    corrections: dict[str, int] = {}
    extraction_warnings: list[str] = []
    # Known defects of the source PDF itself (missing or divergent text). The API can
    # surface these next to a citation so a reader knows to check an official copy.
    source_notes: list[str] = []
