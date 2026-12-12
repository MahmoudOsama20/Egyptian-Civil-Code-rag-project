from __future__ import annotations

import json

import pytest

from civilrag.retrieval.bm25 import BM25Index
from civilrag.retrieval.evaluate import load_questions, make_pipeline, run_questions
from civilrag.retrieval.tokenize import plain_tokenizer, stemming_tokenizer
from conftest import needs_corpus


def test_plain_tokenizer_normalizes_and_drops_stopwords():
    tokens = plain_tokenizer()("العَقْدُ شريعة المتعاقدين في المادة ١٤٧")
    assert "في" not in tokens
    assert "شريعه" in tokens  # ta marbuta unified
    assert "147" in tokens  # Arabic-Indic digits to Western


def test_stemmer_merges_forms_of_a_word():
    tokenize = stemming_tokenizer()
    assert tokenize("التعويض")[0] == tokenize("تعويض")[0]


def test_unknown_tokenizer_name():
    with pytest.raises(ValueError, match="unknown tokenizer"):
        BM25Index([], "nope")


def write_questions(tmp_path, rows):
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def good(**over):
    return {"id": "q1", "type": "plain", "question": "سؤال", "gold_articles": [1], **over}


def test_load_questions_ok(tmp_path):
    assert len(load_questions(write_questions(tmp_path, [good(), good(id="q2")]), {1})) == 2


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"id": "q1"}], "missing"),
        ([good(), good()], "duplicate id"),
        ([good(type="other")], "not in"),
        ([good(gold_articles=[])], "no gold_articles"),
        ([good(gold_articles=[99999])], "not in corpus"),
    ],
)
def test_load_questions_rejects_bad_files(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        load_questions(write_questions(tmp_path, rows), {1})


@pytest.fixture(scope="module", params=["plain", "stem"])
def index(request, articles):
    return BM25Index(articles, request.param)


@needs_corpus
class TestOnRealCorpus:
    def test_repealed_articles_not_indexed(self, index, articles):
        assert len(index) == sum(not a.is_repealed for a in articles)

    def test_known_phrase_finds_its_article(self, index):
        assert index.search("العقد شريعة المتعاقدين", k=3)[0][0] == 147

    def test_unseen_words_return_nothing(self, index):
        assert index.search("zzzz qqqq", k=5) == []

    def test_k_larger_than_corpus(self, index):
        assert len(index.search("العقد", k=5000)) <= len(index)

    def test_pipeline_routes_article_questions_and_searches_others(self, index, articles):
        valid = {a.article_number for a in articles}
        questions = [
            {"id": "a", "type": "article_number", "question": "ماذا تنص المادة 147؟", "gold_articles": [147]},
            {"id": "b", "type": "legal_terms", "question": "العقد شريعة المتعاقدين", "gold_articles": [147]},
        ]
        a, b = run_questions(questions, make_pipeline(index, valid))
        assert a.routed and a.retrieved == (147,)
        assert not b.routed and b.first_hit_rank() == 1

    def test_router_can_be_turned_off(self, index, articles):
        valid = {a.article_number for a in articles}
        run = make_pipeline(index, valid, use_router=False)
        assert run("ماذا تنص المادة 147؟")[1] is False
