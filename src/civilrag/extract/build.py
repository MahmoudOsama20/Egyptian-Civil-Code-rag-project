"""Build ``articles.jsonl`` from the Civil Code PDF.

Usage::

    python -m civilrag.extract --pdf "data/raw/Egyptian Civil Code.pdf" --out data/corpus
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path

from .layout import MISSING_GLYPH, read_rows
from .normalize import (
    apply_corrections,
    fix_stranded_period,
    load_corrections,
    normalize_ar_for_search,
    parse_int,
)
from .schema import Article
from .segment import Draft, segment

log = logging.getLogger("civilrag.extract")

EXPECTED_LAST_ARTICLE = 1149
_EN_REF = re.compile(r"\bArticles?\s+((?:\d+)(?:\s*(?:,|and|or|to|-|–)\s*\d+)*)", re.I)
_AR_REF = re.compile(
    r"(?:المادة|المادتين|المواد)\s+((?:[0-9\u0660-\u0669]+)(?:\s*(?:،|,|و|إلى|-)\s*[0-9\u0660-\u0669]+)*)"
)


def _numbers(span: str) -> list[int]:
    nums = [parse_int(x) for x in re.findall(r"[0-9\u0660-\u0669]+", span)]
    if len(nums) == 2 and re.search(r"(to|-|–|إلى)", span) and 0 < nums[1] - nums[0] <= 40:
        return list(range(nums[0], nums[1] + 1))
    return nums


def cross_refs(text_en: str, text_ar: str, self_number: int) -> list[int]:
    refs: set[int] = set()
    for m in _EN_REF.finditer(text_en):
        refs.update(_numbers(m.group(1)))
    for m in _AR_REF.finditer(text_ar):
        refs.update(_numbers(m.group(1)))
    return sorted(n for n in refs if 1 <= n <= EXPECTED_LAST_ARTICLE and n != self_number)


def to_article(draft: Draft, corrections) -> Article:
    paragraphs_ar, applied = [], {}
    for p in draft.paragraphs_ar:
        fixed, used = apply_corrections(p, corrections)
        paragraphs_ar.append(fixed)
        for k, v in used.items():
            applied[k] = applied.get(k, 0) + v
    if draft.is_repealed:
        text_ar = draft.repeal_note_ar or ""
        text_en = draft.repeal_note_en or ""
    else:
        text_ar = "\n".join(paragraphs_ar)
        text_en = "\n".join(draft.paragraphs_en)
    return Article(
        article_number=draft.number,
        hierarchy=draft.hierarchy,
        path_en=draft.hierarchy.path("en"),
        path_ar=draft.hierarchy.path("ar"),
        text_ar=text_ar,
        text_en=text_en,
        paragraphs_ar=[] if draft.is_repealed else paragraphs_ar,
        paragraphs_en=[] if draft.is_repealed else draft.paragraphs_en,
        text_ar_norm=normalize_ar_for_search(text_ar),
        cross_refs=[] if draft.is_repealed else cross_refs(text_en, text_ar, draft.number),
        is_repealed=draft.is_repealed,
        repeal_note_ar=draft.repeal_note_ar,
        repeal_note_en=draft.repeal_note_en,
        source_page=draft.page,
        citation=f"Egyptian Civil Code, Article {draft.number}",
        citation_ar=f"القانون المدني المصري، المادة {draft.number}",
        corrections=applied,
        extraction_warnings=draft.warnings,
        source_notes=draft.notes,
    )


def apply_source_issues(drafts: list[Draft], path: Path) -> list[dict]:
    """Apply the reviewed entries in ``data/source_issues.json``.

    ``move_ar_paragraphs`` moves Arabic paragraphs the PDF printed under the wrong
    article; ``flag`` attaches a note about a defect that cannot be fixed from the
    PDF alone (text missing or divergent in the source).
    """
    if not path.exists():
        return []
    by_number = {d.number: d for d in drafts}
    applied = []
    for issue in json.loads(path.read_text(encoding="utf-8")):
        action = issue.get("action")
        if action == "flag":
            draft = by_number.get(issue["article"])
            if draft is None:
                log.warning("source issue %s: article %s not found", issue["id"], issue["article"])
                continue
            draft.notes.append(issue["note"])
            applied.append({"id": issue["id"], "action": action, "article": draft.number})
        elif action == "move_ar_paragraphs":
            src, dst = by_number.get(issue["from_article"]), by_number.get(issue["to_article"])
            prefixes = tuple(issue["paragraph_prefixes"])
            moved = [p for p in (src.paragraphs_ar if src else []) if p.startswith(prefixes)]
            if not (src and dst and moved):
                log.warning("source issue %s did not apply", issue["id"])
                continue
            src.paragraphs_ar = [p for p in src.paragraphs_ar if p not in moved]
            dst.paragraphs_ar = moved + dst.paragraphs_ar
            dst.warnings = [w for w in dst.warnings if not w.startswith("Arabic text missing")]
            dst.warnings.append(
                f"Arabic paragraphs {', '.join(prefixes)} moved here from Article {src.number} ({issue['id']})"
            )
            src.warnings.append(
                f"Arabic paragraphs {', '.join(prefixes)} moved to Article {dst.number} ({issue['id']})"
            )
            if issue.get("note"):
                dst.notes.append(issue["note"])
            applied.append(
                {
                    "id": issue["id"],
                    "action": action,
                    "from": src.number,
                    "to": dst.number,
                    "paragraphs": list(prefixes),
                }
            )
        else:
            log.warning("source issue %s: unknown action %r", issue.get("id"), action)
    return applied


def build(pdf: Path, out_dir: Path, corrections_path: Path, issues_path: Path | None = None) -> dict:
    corrections = load_corrections(corrections_path)
    rows = read_rows(pdf)
    result = segment(rows)
    issues_applied = apply_source_issues(result.drafts, issues_path or corrections_path.with_name("source_issues.json"))
    markers_found = sum(p.count(MISSING_GLYPH) for d in result.drafts for p in d.paragraphs_ar + d.paragraphs_en)
    articles = [to_article(d, corrections) for d in result.drafts]
    markers_left = sum(a.text_ar.count(MISSING_GLYPH) + a.text_en.count(MISSING_GLYPH) for a in articles)

    numbers = Counter(a.article_number for a in articles)
    duplicates = sorted(n for n, c in numbers.items() if c > 1)
    missing = sorted(set(range(1, EXPECTED_LAST_ARTICLE + 1)) - set(numbers))
    if duplicates:
        log.warning("duplicate article numbers: %s", duplicates)
    if missing:
        log.warning("missing article numbers: %s", missing)

    out_dir.mkdir(parents=True, exist_ok=True)
    articles.sort(key=lambda a: a.article_number)
    with (out_dir / "articles.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for a in articles:
            fh.write(a.model_dump_json() + "\n")
    with (out_dir / "issuance_law.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for rec in result.issuance:
            rec = dict(rec)
            text, used = apply_corrections(fix_stranded_period(" ".join(rec["paragraphs_ar"])), corrections)
            rec["text_ar"], rec["corrections"] = text, used
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    applied = Counter()
    for a in articles:
        applied.update(a.corrections)
    report = {
        "source_pdf": pdf.name,
        "source_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "table_rows_read": len(rows),
        "articles": len(articles),
        "in_force": sum(not a.is_repealed for a in articles),
        "repealed": sum(a.is_repealed for a in articles),
        "missing_numbers": missing,
        "duplicate_numbers": duplicates,
        "corrections_applied": dict(applied),
        "source_issues_applied": issues_applied,
        "missing_glyph_markers": {"found": markers_found, "left_after_corrections": markers_left},
        "length_ratio_outliers": [
            {
                "article": a.article_number,
                "ar_chars": len(a.text_ar),
                "en_chars": len(a.text_en),
                "ratio": round(len(a.text_ar) / len(a.text_en), 2),
            }
            for a in articles
            if not a.is_repealed and a.text_ar and a.text_en and not 0.35 <= len(a.text_ar) / len(a.text_en) <= 1.6
        ],
        "articles_with_warnings": {a.article_number: a.extraction_warnings for a in articles if a.extraction_warnings},
        "articles_with_source_notes": {a.article_number: a.source_notes for a in articles if a.source_notes},
        "document_warnings": result.warnings,
    }
    (out_dir / "extraction_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=Path("data/raw/Egyptian Civil Code.pdf"))
    parser.add_argument("--out", type=Path, default=Path("data/corpus"))
    parser.add_argument("--corrections", type=Path, default=Path("data/corrections.csv"))
    parser.add_argument("--issues", type=Path, default=Path("data/source_issues.json"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report = build(args.pdf, args.out, args.corrections, args.issues)
    log.info(
        "%d articles (%d in force, %d repealed) -> %s",
        report["articles"],
        report["in_force"],
        report["repealed"],
        args.out / "articles.jsonl",
    )


if __name__ == "__main__":
    main()
