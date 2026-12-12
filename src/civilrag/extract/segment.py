"""Turn table rows into article records with their place in the hierarchy.

Row types, checked in this order:

1. the issuance-law box at the top of page 1 (Arabic only, not part of the code);
2. repeal rows ("Articles 389-417 repealed", "المواد من ٥٤ إلى ٨٠") -> placeholders;
3. article rows: "Article N" in English and/or "مادة (N)" in Arabic;
4. bold heading rows -> update the hierarchy;
5. anything else continues the previous article (rows split across pages).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from .layout import Row
from .normalize import clean_ar_paragraph, clean_en_paragraph, parse_int, split_inline_list_ar
from .schema import Heading, Hierarchy

log = logging.getLogger(__name__)

_D = "0-9\u0660-\u0669"
EN_HEADER = re.compile(r"^A?rticle\s*(\d+)\s*$", re.I)  # also catches "rticle 452", "Article1022"
EN_HEADER_LOOSE = re.compile(r"^A?rticle\s*(\d+)\b\s*(.*)$", re.I | re.S)
AR_HEADER = re.compile(rf"^مادة\s*[()]?\s*([{_D}]+)\s*[()]?\s*$")
EN_REPEAL = re.compile(r"Articles?\s+(\d+)\s*[-–]\s*(\d+)\b.*repealed", re.I | re.S)
AR_REPEAL = re.compile(rf"المواد\s+من\s+([{_D}]+)\s+إلى\s+([{_D}]+)")
AR_REPEAL_ONLY = re.compile(rf"^المواد\s+من\s+[{_D}]+\s+إلى\s+[{_D}]+\s*$")
EN_TERMINAL = re.compile(r"[.;:!?)\]\"”]\s*$")
AR_TERMINAL = re.compile(r"[.:؛!?)\]»\"]\s*$")
AR_ENUM_START = re.compile(
    r"^(?:\((?:[0-9\u0660-\u0669]+|[\u0621-\u064a]\u0640?|أولا|ثانيا|ثالثا|رابعا|خامسا|سادسا|سابعا)\)"
    r"|[0-9\u0660-\u0669]{1,2}\s*-\s)"
)
EN_ENUM_START = re.compile(r"^(?:\(?[a-z0-9]{1,3}\)|\d+\.)\s")

EN_LEVEL = [
    ("part", re.compile(r"^(?:(FIRST|SECOND|THIRD)\s+PART|PART\s+[IVX]+)\b\.?\s*(.*)$", re.I)),
    ("book", re.compile(r"^(BOOK\s+[IVX]+)\b\.?\s*(.*)$", re.I)),
    ("chapter", re.compile(r"^(CHAPTER\s+[IVX]+)\b\.?\s*(.*)$", re.I)),
    ("section", re.compile(r"^(SECTION\s+[IVX]+)\b\.?\s*(.*)$", re.I)),
]
AR_LEVEL = {
    "part": re.compile(r"^(القسم\s+\S+)\s*(.*)$"),
    "book": re.compile(r"^(الكتاب\s+\S+)\s*(.*)$"),
    "chapter": re.compile(r"^(الباب\s+\S+)\s*(.*)$"),
    "section": re.compile(r"^(الفصل\s+\S+)\s*\.?\s*(.*)$"),
}
EN_NUMBERED = re.compile(r"^(\d+)\s*[.\-–]\s*(\S.*)$")
AR_NUMBERED = re.compile(rf"^([{_D}]+\s*[-–]|(?:أولا|ثانيا|ثالثا|رابعا|خامسا|سادسا|سابعا)\s*:?\s*-?)\s*(\S.*)$")
_LEVEL_ORDER = Hierarchy.LEVELS


def _strip_title(text: str | None) -> str | None:
    if text is None:
        return None
    text = text.strip().rstrip(":.").strip()
    return text or None


@dataclass
class Draft:
    """An article being assembled across one or more rows."""

    number: int
    page: int
    hierarchy: Hierarchy
    paragraphs_ar: list[str] = field(default_factory=list)
    paragraphs_en: list[str] = field(default_factory=list)
    is_repealed: bool = False
    repeal_note_ar: str | None = None
    repeal_note_en: str | None = None
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class SegmentResult:
    drafts: list[Draft]
    issuance: list[dict]
    warnings: list[str]


# Structural headings the PDF prints in English only. Their Arabic is the code's own
# division title, so the extractor supplies it and logs that it did.
SUPPLIED_AR = {("part", "SECOND PART"): ("القسم الثاني", "الحقوق العينية")}


class Segmenter:
    def __init__(self) -> None:
        self.hierarchy = Hierarchy()
        self.current: Draft | None = None
        self.drafts: list[Draft] = []
        self.issuance: list[dict] = []
        self.warnings: list[str] = []
        self.pending_title_level: str | None = None
        self.last_number = 0

    # ----------------------------------------------------------------- helpers
    def _close(self) -> None:
        if self.current is not None:
            for lang in ("ar", "en"):
                kept, dropped = _drop_repeated(getattr(self.current, f"paragraphs_{lang}"))
                setattr(self.current, f"paragraphs_{lang}", kept)
                for label in dropped:
                    self.current.warnings.append(
                        f"{'Arabic' if lang == 'ar' else 'English'} paragraph {label} "
                        "repeats the previous paragraph word for word in the source PDF; dropped"
                    )
            if not self.current.paragraphs_ar:
                self.current.warnings.append("Arabic text missing in the source PDF")
            if not self.current.paragraphs_en:
                self.current.warnings.append("English text missing in the source PDF")
            self.drafts.append(self.current)
            self.current = None

    def _set_level(self, level: str, heading: Heading) -> None:
        idx = _LEVEL_ORDER.index(level)
        updates = {lvl: None for lvl in _LEVEL_ORDER[idx + 1 :]}
        updates[level] = heading
        self.hierarchy = self.hierarchy.model_copy(update=updates)

    def _start(self, number: int, row: Row, en_body: list[str], ar_body: list[str]) -> None:
        self._close()
        if number <= self.last_number:
            self.warnings.append(f"article {number} on page {row.page} does not follow {self.last_number}")
        elif number != self.last_number + 1:
            self.warnings.append(f"gap before article {number}: last was {self.last_number}")
        self.last_number = max(self.last_number, number)
        self.current = Draft(number=number, page=row.page, hierarchy=self.hierarchy.model_copy(deep=True))
        self._add_body(en_body, ar_body)

    def _add_body(self, en: list[str], ar: list[str], continuation: bool = False) -> None:
        """Append paragraphs, re-joining lines the export split into separate paragraphs.

        ``continuation`` marks the first paragraph of a row that continues an
        article from the previous page: it is joined to the last paragraph
        whenever that one does not end a sentence.
        """
        assert self.current is not None
        _merge(self.current.paragraphs_en, [p for p in map(clean_en_paragraph, en) if p], "en", continuation)
        ar_items = [item for p in map(clean_ar_paragraph, ar) if p for item in split_inline_list_ar(p)]
        _merge(self.current.paragraphs_ar, ar_items, "ar", continuation)

    # ---------------------------------------------------------------- row kinds
    def _issuance_box(self, row: Row) -> None:
        """Page 1 header box: promulgation law (Arabic only) + preliminary heading."""
        record: dict | None = None
        closing: list[str] = []
        tail: list[str] = []
        for text in row.texts("ar"):
            m = AR_HEADER.match(text)
            if m:
                record = {"article_number": parse_int(m.group(1)), "paragraphs_ar": []}
                self.issuance.append(record)
            elif text.startswith(("نأمر", "كقانون", "صدر")):
                closing.append(text)
                record = None
            elif text.startswith(("نصوص القانون", "باب تمهيدي", "أحكام عامة")):
                tail.append(text)
            elif record is not None:
                record["paragraphs_ar"].append(text)
        if closing:
            self.issuance.append({"article_number": None, "kind": "closing", "paragraphs_ar": closing})
        if any(t.startswith("باب تمهيدي") for t in tail):
            self._set_level(
                "part",
                Heading(
                    label_en="Preliminary Chapter",
                    title_en="General Provisions",
                    label_ar="باب تمهيدي",
                    title_ar="أحكام عامة",
                ),
            )
            self.warnings.append("English label 'Preliminary Chapter: General Provisions' supplied by the extractor")

    def _repeal(self, row: Row, start: int, end: int) -> None:
        self._close()
        en = [clean_en_paragraph(t) for t in row.texts("en")]
        ar = [clean_ar_paragraph(t) for t in row.texts("ar")]
        note_en = " ".join(t for t in en if not EN_HEADER.match(t)) or None
        note_ar = " ".join(t for t in ar if not AR_HEADER.match(t) and not AR_REPEAL_ONLY.match(t)) or None
        if note_ar is None:  # the whole note is the range itself ("المواد من ٣٨٩ إلى ٤١٧ ملغاة")
            note_ar = " ".join(ar) or None
        for n in range(start, end + 1):
            self.drafts.append(
                Draft(
                    number=n,
                    page=row.page,
                    hierarchy=self.hierarchy.model_copy(deep=True),
                    is_repealed=True,
                    repeal_note_ar=note_ar,
                    repeal_note_en=note_en,
                )
            )
        self.last_number = max(self.last_number, end)

    def _heading(self, row: Row) -> None:
        self._close()
        en = row.texts("en")
        ar = row.texts("ar")
        # A label whose title fell onto the next row/page ("Section II" ... "Methods of ...").
        if self.pending_title_level and not any(rx.match(en[0]) for _, rx in EN_LEVEL if en):
            heading = getattr(self.hierarchy, self.pending_title_level)
            heading = heading.model_copy(
                update={
                    "title_en": _strip_title(en[0]) if en else None,
                    "title_ar": _strip_title(ar[0]) if ar else None,
                }
            )
            self._set_level(self.pending_title_level, heading)
            self.pending_title_level = None
            return
        self.pending_title_level = None
        level = None
        if en:
            for name, rx in EN_LEVEL:
                m = rx.match(en[0])
                if m:
                    level = name
                    label_en = " ".join(m.group(0).split()[:2]) if name == "part" else m.group(1)
                    inline = m.group(2).strip()
                    title_en = inline or (en[1] if len(en) > 1 else None)
                    break
        if level is None and ar:
            for name, rx in AR_LEVEL.items():
                if rx.match(ar[0]):
                    level, label_en, title_en = name, None, None
                    break
        if level is not None:
            label_ar = title_ar = None
            if ar:
                m = AR_LEVEL[level].match(ar[0])
                if m:
                    label_ar = m.group(1)
                    inline_ar = m.group(2).strip().strip(".").strip()
                    rest = ar[1] if len(ar) > 1 else ""
                    title_ar = (
                        " ".join(x for x in (inline_ar, rest) if x) or None
                    )  # "الباب الثالث العقود" + "الواردة على العمل"
                else:
                    title_ar = ar[0]
            elif supplied := SUPPLIED_AR.get((level, (label_en or "").upper())):
                label_ar, title_ar = supplied
                self.warnings.append(
                    f"page {row.page}: Arabic heading '{label_ar}: {title_ar}' supplied by the "
                    f"extractor (the PDF prints only '{en[0]}')"
                )
            else:
                self.warnings.append(f"page {row.page}: {level} heading '{en[0] if en else ''}' has no Arabic text")
            self._set_level(
                level,
                Heading(
                    label_en=label_en,
                    title_en=_strip_title(title_en),
                    label_ar=label_ar,
                    title_ar=_strip_title(title_ar),
                ),
            )
            if not (title_en or title_ar):
                self.pending_title_level = level
            return
        # Below section level: numbered sub-sections and unnumbered topics.
        first_en, first_ar = (en[0] if en else ""), (ar[0] if ar else "")
        numbered = bool(EN_NUMBERED.match(first_en) or AR_NUMBERED.match(first_ar))
        if not en:
            self.warnings.append(f"page {row.page}: heading '{first_ar}' has no English text")
        if numbered:
            self._set_level("subsection", _sub_heading(first_en, first_ar))
            if len(en) > 1 or len(ar) > 1:
                self._set_level(
                    "topic",
                    Heading(
                        title_en=_strip_title(en[1]) if len(en) > 1 else None,
                        title_ar=_strip_title(ar[1]) if len(ar) > 1 else None,
                    ),
                )
        else:
            title_en = " — ".join(_strip_title(t) or "" for t in en) or None
            title_ar = " — ".join(_strip_title(t) or "" for t in ar) or None
            self._set_level("topic", Heading(title_en=title_en, title_ar=title_ar))

    # ------------------------------------------------------------------- driver
    def feed(self, row: Row) -> None:
        en, ar = row.texts("en"), row.texts("ar")
        if row.is_empty:
            return
        if row.page == 1 and row.single_cell and not en:
            self._issuance_box(row)
            return
        joined_en, joined_ar = " ".join(en), " ".join(ar)
        m_rep = EN_REPEAL.search(joined_en) or AR_REPEAL.search(joined_ar)
        if m_rep and (not en or not EN_HEADER_LOOSE.match(en[0]) or "repeal" in joined_en.lower()):
            self._repeal(row, parse_int(m_rep.group(1)), parse_int(m_rep.group(2)))
            return
        m_en = EN_HEADER.match(en[0]) if en else None
        m_ar = AR_HEADER.match(ar[0]) if ar else None
        m_loose = EN_HEADER_LOOSE.match(en[0]) if en and not m_en else None
        if m_en or m_ar or (m_loose and int(m_loose.group(1)) == self.last_number + 1):
            n_en = int((m_en or m_loose).group(1)) if (m_en or m_loose) else None
            n_ar = parse_int(m_ar.group(1)) if m_ar else None
            number = n_en if n_en is not None else n_ar
            en_body = en[1:] if (m_en or m_loose) else en
            if m_loose and not m_en and m_loose.group(2).strip():
                en_body = [m_loose.group(2).strip(), *en_body]  # "Article 277 If the option ..."
            ar_body = ar[1:] if m_ar else ar
            self._start(number, row, en_body, ar_body)
            if n_en is not None and n_ar is not None and n_en != n_ar:
                self.current.warnings.append(f"English header {n_en} != Arabic header {n_ar}")
            return
        if row.bold_ratio > 0.6:
            self._heading(row)
            return
        if self.current is None:
            self.warnings.append(f"page {row.page} row {row.index}: text outside any article was skipped")
            return
        self._add_body(en, ar, continuation=True)  # an article split across a page break

    def finish(self) -> SegmentResult:
        self._close()
        return SegmentResult(drafts=self.drafts, issuance=self.issuance, warnings=self.warnings)


_ENUM_PREFIX = re.compile(r"^\(\s*[^()]{1,6}\)\s*")


def _drop_repeated(paragraphs: list[str]) -> tuple[list[str], list[str]]:
    """Drop a paragraph whose wording (ignoring its number) repeats the one before it."""
    kept: list[str] = []
    dropped: list[str] = []
    for p in paragraphs:
        body = _ENUM_PREFIX.sub("", p).strip()
        if kept and len(body) > 20 and body == _ENUM_PREFIX.sub("", kept[-1]).strip():
            m = _ENUM_PREFIX.match(p)
            dropped.append(m.group(0).strip() if m else f"#{len(kept) + len(dropped) + 1}")
            continue
        kept.append(p)
    return kept, dropped


def _merge(paragraphs: list[str], new: list[str], lang: str, continuation: bool) -> None:
    """Extend ``paragraphs`` with ``new``, joining fragments of one sentence."""
    terminal = EN_TERMINAL if lang == "en" else AR_TERMINAL
    enum = EN_ENUM_START if lang == "en" else AR_ENUM_START
    for i, p in enumerate(new):
        prev = paragraphs[-1] if paragraphs else None
        join = False
        if prev is not None and lang == "ar" and continuation and i == 0 and not enum.match(p):
            join = True  # an un-numbered fragment after a page break continues the last paragraph
        elif prev is not None and not terminal.search(prev) and not enum.match(p):
            if lang == "ar":
                join = True  # an Arabic paragraph never ends mid-sentence without punctuation
            else:
                join = p[:1].islower() or len(prev) <= 3 or (continuation and i == 0)
        if join:
            paragraphs[-1] = f"{prev} {p}"
        else:
            paragraphs.append(p)


def _sub_heading(en: str, ar: str) -> Heading:
    m_en, m_ar = EN_NUMBERED.match(en), AR_NUMBERED.match(ar)
    return Heading(
        label_en=f"{m_en.group(1)}." if m_en else None,
        title_en=_strip_title(m_en.group(2) if m_en else en) or None,
        label_ar=m_ar.group(1).strip().rstrip("-–: ").strip() if m_ar else None,
        title_ar=_strip_title(m_ar.group(2) if m_ar else ar) or None,
    )


def segment(rows: list[Row]) -> SegmentResult:
    seg = Segmenter()
    for row in rows:
        seg.feed(row)
    return seg.finish()
