"""Direct article lookup: questions that name an article number need no search.

Recognises "المادة ١٤٧", "مادة 147", "المادتين 147 و 148", "Article 147" and "Art. 147".
"""

from __future__ import annotations

import re

from civilrag.extract.normalize import to_western_digits

_NUM = r"\d{1,4}"
_AR_TRIGGER = r"(?<![ء-ي])[وبلفك]?(?:ال)?(?:ماد[ةه]|مادتين|المادتين|مواد|المواد)"
_EN_TRIGGER = r"\b(?:articles?|art\.?)"
_LABEL = r"(?:\s*(?:رقم|no\.?|number|#|من|from))?"
_LIST = rf"{_NUM}(?:\s*(?:,|،|و|and|&|-|إلى|الى|to)\s*{_NUM})*"
_PATTERN = re.compile(rf"(?:{_AR_TRIGGER}|{_EN_TRIGGER}){_LABEL}\s*({_LIST})", re.IGNORECASE)
_RANGE = re.compile(rf"^({_NUM})\s*(?:-|إلى|الى|to)\s*({_NUM})$", re.IGNORECASE)
_MAX_RANGE = 10  # "المواد من 147 إلى 150" is expanded, but not "from 1 to 1000"


def parse_article_request(question: str, valid: set[int] | None = None) -> list[int]:
    """Article numbers named in the question, in order of mention, without repeats.

    ``valid`` (the set of article numbers in the corpus) drops numbers that are not articles.
    Returns an empty list when the question names no article.
    """
    text = to_western_digits(question)
    found: list[int] = []
    for match in _PATTERN.finditer(text):
        chunk = match.group(1)
        range_match = _RANGE.match(chunk.strip())
        if range_match:
            lo, hi = int(range_match.group(1)), int(range_match.group(2))
            numbers = list(range(lo, hi + 1)) if lo <= hi and hi - lo < _MAX_RANGE else [lo, hi]
        else:
            numbers = [int(n) for n in re.findall(_NUM, chunk)]
        for n in numbers:
            if n not in found and (valid is None or n in valid):
                found.append(n)
    return found
