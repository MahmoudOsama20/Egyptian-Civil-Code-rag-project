"""Header recognition, paragraph re-joining and heading display."""

from __future__ import annotations

import pytest

from civilrag.extract.schema import Heading
from civilrag.extract.segment import AR_HEADER, EN_HEADER, EN_REPEAL, _drop_repeated, _merge


@pytest.mark.parametrize("text", ["Article 452", "rticle 452", "Article1022", "ARTICLE 7"])
def test_english_headers(text):
    assert EN_HEADER.match(text)


@pytest.mark.parametrize("text", ["Articles 54 - 80 repealed", "Article 452 shall apply"])
def test_not_english_headers(text):
    assert not EN_HEADER.match(text)


@pytest.mark.parametrize("text", ["مادة ( ١٤٧ )", "مادة ) ١٤٧ )", "مادة ١٤٧", "مادة147"])
def test_arabic_headers(text):
    assert AR_HEADER.match(text)


def test_repeal_row():
    m = EN_REPEAL.search("Articles 389 – 417 (repealed)")
    assert m and (m.group(1), m.group(2)) == ("389", "417")


def merged(existing, new, lang, continuation=False):
    paragraphs = list(existing)
    _merge(paragraphs, new, lang, continuation)
    return paragraphs


def test_english_fragment_starting_lowercase_is_joined():
    assert merged(["The lessee"], ["is bound to pay."], "en") == ["The lessee is bound to pay."]


def test_english_new_sentence_stays_separate():
    assert merged(["The lessee is bound."], ["The lessor may"], "en") == ["The lessee is bound.", "The lessor may"]


def test_english_enumerated_item_stays_separate():
    assert merged(["the purchaser may claim:"], ["ii) the value"], "en") == [
        "the purchaser may claim:",
        "ii) the value",
    ]


def test_arabic_unfinished_paragraph_is_joined():
    assert merged(["(١) يجب على المستأجر"], ["أن يدفع الأجرة."], "ar") == ["(١) يجب على المستأجر أن يدفع الأجرة."]


def test_arabic_numbered_paragraph_stays_separate():
    assert merged(["(١) نص بلا نقطة"], ["(٢) نص آخر."], "ar") == ["(١) نص بلا نقطة", "(٢) نص آخر."]
    assert merged(["البائع:"], ["١- قيمة المبيع"], "ar") == ["البائع:", "١- قيمة المبيع"]


def test_arabic_page_break_continuation_is_joined():
    # Article 148: "(٢) ... بما ورد فيه." continues on the next page with "ولكن ...".
    assert merged(["(٢) بما ورد فيه."], ["ولكن يتناول أيضا"], "ar", continuation=True) == [
        "(٢) بما ورد فيه. ولكن يتناول أيضا"
    ]


def test_repeated_paragraph_is_dropped():
    text = "ويكون لقيد الأمر الصادر بتعيين المصفى من الأثر"
    kept, dropped = _drop_repeated(["(١) أول", f"(٢) {text}", f"(٣) {text}"])
    assert kept == ["(١) أول", f"(٢) {text}"]
    assert dropped == ["(٣)"]


@pytest.mark.parametrize(
    ("heading", "lang", "shown"),
    [
        (Heading(label_en="1.", title_en="Laws and Rights"), "en", "1. Laws and Rights"),
        (Heading(label_ar="١", title_ar="القانون والحق"), "ar", "١- القانون والحق"),
        (Heading(label_en="SECTION I", title_en="Persons"), "en", "SECTION I: Persons"),
        (Heading(label_en="BOOK I"), "en", "BOOK I"),
        (Heading(title_ar="البطلان"), "ar", "البطلان"),
    ],
)
def test_heading_display(heading, lang, shown):
    assert heading.display(lang) == shown
