from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from civilrag.retrieval.bm25 import BM25Index
from civilrag.retrieval.embed import SPECS, DenseIndex, SentenceTransformerEmbedder, document_text
from civilrag.retrieval.hybrid import HybridSearcher
from civilrag.retrieval.tokenize import plain_tokenizer
from conftest import needs_corpus

DIMS = 512


class FakeEmbedder:
    """Hashes words into a fixed-size vector, so similar wording gives similar vectors. Needs no model."""

    def __init__(self, identity: str = "fake-v1"):
        self.identity = identity
        self.document_calls = 0
        self._tokenize = plain_tokenizer()

    def _vectors(self, texts):
        out = np.zeros((len(texts), DIMS), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in self._tokenize(text):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMS] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)

    def encode_queries(self, texts):
        return self._vectors(texts)

    def encode_documents(self, texts):
        self.document_calls += 1
        return self._vectors(texts)


def test_specs_use_the_prefixes_each_model_was_trained_with():
    assert SPECS["e5-large"].query_prefix == "query: "
    assert SPECS["e5-large"].document_prefix == "passage: "
    assert SPECS["bge-m3"].query_prefix == ""
    assert SPECS["qwen3-0.6b"].query_prefix.startswith("Instruct: ")
    assert SPECS["qwen3-0.6b"].query_prefix.endswith("\nQuery:")
    assert SPECS["qwen3-0.6b"].document_prefix == ""


def test_identity_changes_with_the_prefix():
    a = SentenceTransformerEmbedder(SPECS["e5-large"]).identity
    b = SentenceTransformerEmbedder(SPECS["bge-m3"]).identity
    assert a != b


@needs_corpus
class TestOnRealCorpus:
    def test_known_phrase_finds_its_article(self, articles):
        index = DenseIndex(articles, FakeEmbedder(), "fake", cache_dir=None)
        by_number = {a.article_number: a for a in articles}
        for number in (147, 163, 418):  # an article's own text must retrieve that article first
            assert index.search(document_text(by_number[number]), k=3)[0][0] == number

    def test_repealed_articles_not_indexed(self, articles):
        index = DenseIndex(articles, FakeEmbedder(), "fake", cache_dir=None)
        assert len(index) == sum(not a.is_repealed for a in articles)
        assert all(number not in range(54, 81) for number, _ in index.search("العقد", k=len(index)))

    def test_results_are_sorted_and_k_is_capped(self, articles):
        index = DenseIndex(articles, FakeEmbedder(), "fake", cache_dir=None)
        scores = [s for _, s in index.search("التعويض عن الضرر", k=10)]
        assert scores == sorted(scores, reverse=True)
        assert len(index.search("التعويض", k=100000)) == len(index)

    def test_cache_is_written_then_reused(self, articles, tmp_path):
        first = FakeEmbedder()
        DenseIndex(articles, first, "fake", cache_dir=tmp_path)
        assert first.document_calls == 1
        assert (tmp_path / "fake.npy").exists()
        assert json.loads((tmp_path / "fake.json").read_text(encoding="utf-8"))["articles"] > 1000

        second = FakeEmbedder()
        reloaded = DenseIndex(articles, second, "fake", cache_dir=tmp_path)
        assert second.document_calls == 0
        assert reloaded.loaded_from_cache
        assert reloaded.search(document_text(articles[146]), k=1)[0][0] == 147

    def test_cache_file_keeps_dots_in_the_name(self, articles, tmp_path):
        DenseIndex(articles, FakeEmbedder(), "qwen3-0.6b", cache_dir=tmp_path)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["qwen3-0.6b.json", "qwen3-0.6b.npy"]

    def test_cache_is_rebuilt_when_the_model_settings_change(self, articles, tmp_path):
        DenseIndex(articles, FakeEmbedder("fake-v1"), "fake", cache_dir=tmp_path)
        changed = FakeEmbedder("fake-v2")
        DenseIndex(articles, changed, "fake", cache_dir=tmp_path)
        assert changed.document_calls == 1

    def test_cache_is_rebuilt_when_an_article_changes(self, articles, tmp_path):
        DenseIndex(articles, FakeEmbedder(), "fake", cache_dir=tmp_path)
        edited = [a.model_copy() for a in articles]
        edited[146] = edited[146].model_copy(update={"text_ar": edited[146].text_ar + " تعديل"})
        again = FakeEmbedder()
        DenseIndex(edited, again, "fake", cache_dir=tmp_path)
        assert again.document_calls == 1

    def test_document_text_uses_original_spelling(self, articles):
        text = document_text(articles[146])
        assert text.startswith(articles[146].path_ar)
        assert "شريعة" in text  # not the search-normalized "شريعه"

    def test_hybrid_returns_articles_from_both_retrievers(self, articles):
        sparse = BM25Index(articles, "stem")
        dense = DenseIndex(articles, FakeEmbedder(), "fake", cache_dir=None)
        hybrid = HybridSearcher(sparse, dense, depth=20)
        query = articles[162].text_ar  # article 163
        fused = [n for n, _ in hybrid.search(query, k=10)]
        pool = {n for n, _ in sparse.search(query, k=20)} | {n for n, _ in dense.search(query, k=20)}
        assert fused[0] == 163
        assert set(fused) <= pool
        assert len(fused) == len(set(fused)) == 10

    def test_hybrid_still_answers_when_bm25_knows_no_word(self, articles):
        sparse = BM25Index(articles, "stem")
        dense = DenseIndex(articles, FakeEmbedder(), "fake", cache_dir=None)
        results = HybridSearcher(sparse, dense).search("zzzz", k=5)
        assert len(results) == 5


def test_search_with_k_one_on_tiny_index():
    class Tiny:
        identity = "tiny"

        def encode_documents(self, texts):
            return np.eye(len(texts), dtype=np.float32)

        def encode_queries(self, texts):
            return np.array([[0.0, 1.0, 0.0]], dtype=np.float32)

    from civilrag.extract.schema import Article, Hierarchy

    def art(n):
        return Article(
            article_number=n,
            hierarchy=Hierarchy(),
            path_en="",
            path_ar="",
            text_ar=f"نص {n}",
            text_en="",
            paragraphs_ar=[],
            paragraphs_en=[],
            text_ar_norm="",
            source_page=1,
            citation="",
            citation_ar="",
        )

    index = DenseIndex([art(1), art(2), art(3)], Tiny(), "tiny", cache_dir=None)
    assert index.search("anything", k=1) == [(2, pytest.approx(1.0))]
