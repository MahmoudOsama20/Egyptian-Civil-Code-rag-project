from __future__ import annotations

import pytest

from civilrag.generate.guard import NOT_COVERED, apply_guards, mentioned_articles, unverified_quotes
from civilrag.generate.schema import ModelAnswer
from conftest import needs_corpus


def model(answer="الحكم (المادة 147).", cited=(147,), abstained=False):
    return ModelAnswer(answer=answer, cited_articles=list(cited), abstained=abstained)


def test_mentions_in_text_with_arabic_digits():
    assert mentioned_articles("وفقا للمادة ١٤٧ والمادة رقم 148 ومادة 9") == [147, 148, 9]


@pytest.fixture(scope="module")
def by_number(articles):
    return {a.article_number: a for a in articles}


@needs_corpus
class TestGuards:
    def guard(self, by_number, answer, retrieved=(147, 148), routed=False, top=0.6, below=None):
        return apply_guards(answer, list(retrieved), by_number, routed=routed, top_score=top, abstain_below=below)

    def test_clean_answer_passes(self, by_number):
        final = self.guard(by_number, model())
        assert not final.abstained and final.cited_articles == [147] and final.guard_events == []

    def test_unseen_citation_is_dropped_and_logged(self, by_number):
        final = self.guard(by_number, model(cited=(147, 999)))
        assert final.cited_articles == [147]
        assert "dropped_unseen_citation 999" in final.guard_events

    def test_unseen_article_named_in_text_is_logged(self, by_number):
        final = self.guard(by_number, model(answer="انظر المادة 147 والمادة 500"))
        assert final.cited_articles == [147]
        assert "unseen_article_in_text 500" in final.guard_events

    def test_shown_article_named_only_in_text_counts_as_cited(self, by_number):
        final = self.guard(by_number, model(answer="وفقا للمادة 148", cited=()))
        assert final.cited_articles == [148] and not final.abstained

    def test_no_valid_citation_means_decline(self, by_number):
        final = self.guard(by_number, model(answer="لا", cited=()))
        assert final.abstained and final.abstain_reason == "no_valid_citation" and final.answer == NOT_COVERED

    def test_only_unseen_citations_means_decline(self, by_number):
        final = self.guard(by_number, model(answer="نعم", cited=(999,)))
        assert final.abstained and final.cited_articles == []

    def test_model_abstention_is_kept(self, by_number):
        final = self.guard(by_number, model(abstained=True, cited=()))
        assert final.abstained and final.abstain_reason == "model"

    def test_unparsed_reply_declines(self, by_number):
        final = self.guard(by_number, None)
        assert final.abstained and final.abstain_reason == "unparsed"

    def test_low_score_declines_search_questions(self, by_number):
        final = self.guard(by_number, model(), top=0.30, below=0.45)
        assert final.abstained and final.abstain_reason == "low_retrieval_score"

    def test_low_score_does_not_block_router_questions(self, by_number):
        final = self.guard(by_number, model(), routed=True, top=None, below=0.45)
        assert not final.abstained

    def test_threshold_off_when_none(self, by_number):
        assert not self.guard(by_number, model(), top=0.01, below=None).abstained

    def test_real_quote_passes_even_with_different_spelling(self, by_number):
        answer = 'تنص على أن "العقد شريعه المتعاقدين، فلا يجوز نقضه ولا تعديله" (المادة 147).'
        assert unverified_quotes(answer, [by_number[147]]) == []

    def test_invented_quote_is_flagged(self, by_number):
        answer = 'تقول المادة "يجوز للمتعاقد فسخ العقد متى شاء دون سبب" (المادة 147).'
        assert len(unverified_quotes(answer, [by_number[147]])) == 1
        final = self.guard(by_number, model(answer=answer))
        assert any(e.startswith("unverified_quote") for e in final.guard_events)

    def test_source_note_warning_attached(self, by_number):
        final = self.guard(by_number, model(answer="(المادة 1022)", cited=(1022,)), retrieved=(1022,))
        assert final.warnings and "1022" in final.warnings[0]
