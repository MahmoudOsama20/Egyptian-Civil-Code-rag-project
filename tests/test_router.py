from __future__ import annotations

import pytest

from civilrag.retrieval.router import parse_article_request

VALID = set(range(1, 1150))


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("ماذا تنص المادة ١٤٧؟", [147]),
        ("مادة 147", [147]),
        ("ما هو نص المادة رقم 226", [226]),
        ("اشرح بالمادة ٢٢٦", [226]),
        ("المادتين 10 و 11", [10, 11]),
        ("المواد 147 و 148 و 150", [147, 148, 150]),
        ("المواد من 147 إلى 149", [147, 148, 149]),
        ("Article 163", [163]),
        ("what does article 163 say", [163]),
        ("Art. 163 and 164", [163, 164]),
        ("المادة 147 والمادة 148", [147, 148]),
    ],
)
def test_names_an_article(question, expected):
    assert parse_article_request(question, VALID) == expected


@pytest.mark.parametrize(
    "question",
    [
        "ما هي شروط صحة العقد؟",
        "عندي ٣ مواد في العقد",
        "السيارة موديل 2015",
        "المادة 5000",  # no such article
        "",
    ],
)
def test_names_no_article(question):
    assert parse_article_request(question, VALID) == []


def test_without_valid_set_keeps_any_number():
    assert parse_article_request("المادة 5000") == [5000]


def test_no_repeats():
    assert parse_article_request("المادة 147 ثم المادة 147", VALID) == [147]
