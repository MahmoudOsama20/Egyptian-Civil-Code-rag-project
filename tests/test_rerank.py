from __future__ import annotations

from civilrag.extract.schema import Article, Hierarchy
from civilrag.retrieval.rerank import RerankSearcher


def art(n: int, text: str) -> Article:
    return Article(
        article_number=n,
        hierarchy=Hierarchy(),
        path_en="",
        path_ar="",
        text_ar=text,
        text_en="",
        paragraphs_ar=[],
        paragraphs_en=[],
        text_ar_norm=text,
        source_page=1,
        citation="",
        citation_ar="",
    )


ARTICLES = [art(1, "alpha"), art(2, "beta answer"), art(3, "gamma"), art(4, "delta answer answer")]


class FixedSearcher:
    def __init__(self, order):
        self.order = order
        self.asked_k = None

    def search(self, query, k=10):
        self.asked_k = k
        return [(n, 1.0 / (i + 1)) for i, n in enumerate(self.order[:k])]


class CountScorer:
    """Scores a document by how often it contains the word 'answer'."""

    def __init__(self):
        self.calls = []

    def score(self, query, documents):
        self.calls.append(list(documents))
        return [float(d.count("answer")) for d in documents]


def test_reorders_candidates_by_score():
    searcher = RerankSearcher(FixedSearcher([1, 2, 3, 4]), CountScorer(), ARTICLES, pool=4)
    assert [n for n, _ in searcher.search("q", k=4)] == [4, 2, 1, 3]


def test_only_the_pool_is_scored():
    first, scorer = FixedSearcher([1, 2, 3, 4]), CountScorer()
    searcher = RerankSearcher(first, scorer, ARTICLES, pool=2)
    assert [n for n, _ in searcher.search("q", k=10)] == [2, 1]
    assert first.asked_k == 2
    assert len(scorer.calls[0]) == 2


def test_ties_keep_first_stage_order():
    searcher = RerankSearcher(FixedSearcher([3, 1]), CountScorer(), ARTICLES, pool=2)
    assert [n for n, _ in searcher.search("q")] == [3, 1]


def test_scorer_sees_heading_and_article_text():
    scorer = CountScorer()
    RerankSearcher(FixedSearcher([2]), scorer, ARTICLES, pool=1).search("q")
    assert scorer.calls[0] == ["\nbeta answer"]


def test_timings_recorded_per_query():
    searcher = RerankSearcher(FixedSearcher([1, 2]), CountScorer(), ARTICLES, pool=2)
    searcher.search("a")
    searcher.search("b")
    assert len(searcher.timings) == 2


def test_empty_first_stage():
    searcher = RerankSearcher(FixedSearcher([]), CountScorer(), ARTICLES)
    assert searcher.search("q") == []
