"""Arabic tokenizers for BM25: plain words, or words with the Snowball Arabic stemmer."""

from __future__ import annotations

import re
from collections.abc import Callable

import Stemmer

from civilrag.extract.normalize import normalize_ar_for_search

_WORD = re.compile(r"[\w]+", re.UNICODE)

# Function words that carry no legal meaning. Written in normalized form (alef and ya unified, no ta marbuta).
STOPWORDS = frozenset(
    """
    في من علي الي عن ان او ما لا لم لن قد كل هذا هذه ذلك تلك هو هي هم الذي التي الذين اذا اذ ثم كان كانت
    يكون تكون به بها بهم له لها لهم عليه عليها فيه فيها منه منها كما لكن بل حتي الا اي ماذا هل كيف متي
    ايضا بين عند عندما مع دون غير بعد قبل
    """.split()  # noqa: SIM905
)


def plain_tokenizer(*, stopwords: frozenset[str] = STOPWORDS) -> Callable[[str], list[str]]:
    """Normalize, split into words, drop stopwords."""

    def tokenize(text: str) -> list[str]:
        words = _WORD.findall(normalize_ar_for_search(text))
        return [w for w in words if w not in stopwords]

    return tokenize


def stemming_tokenizer(*, stopwords: frozenset[str] = STOPWORDS) -> Callable[[str], list[str]]:
    """Like the plain tokenizer, then reduce each word to its stem with the Snowball Arabic stemmer."""
    stemmer = Stemmer.Stemmer("arabic")
    base = plain_tokenizer(stopwords=stopwords)

    def tokenize(text: str) -> list[str]:
        return stemmer.stemWords(base(text))

    return tokenize


TOKENIZERS: dict[str, Callable[..., Callable[[str], list[str]]]] = {
    "plain": plain_tokenizer,
    "stem": stemming_tokenizer,
}
