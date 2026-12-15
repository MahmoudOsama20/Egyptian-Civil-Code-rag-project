from __future__ import annotations

import json

import pytest

from civilrag.generate.llm import LLMReply, ask, parse_answer
from civilrag.generate.metrics import Scored, summarize
from civilrag.generate.pipeline import AnswerPipeline
from civilrag.generate.prompt import MAX_ARTICLE_CHARS, SYSTEM_PROMPT, build_messages, format_article
from civilrag.generate.schema import GenerationResult, ModelAnswer
from conftest import needs_corpus

GOOD = json.dumps({"answer": "نعم (المادة 147).", "cited_articles": [147], "abstained": False}, ensure_ascii=False)


class ScriptedBackend:
    """Returns the queued replies in order and records what it was asked."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, *, json_schema):
        self.calls.append({"messages": messages, "json_schema": json_schema})
        return LLMReply(self.replies.pop(0), 100, 20, 0.5)


def test_parse_plain_json():
    assert parse_answer(GOOD).cited_articles == [147]


def test_parse_json_wrapped_in_text():
    assert parse_answer("Here you go:\n" + GOOD + "\nDone").abstained is False


@pytest.mark.parametrize("bad", ["", "not json", '{"answer": "x"}', '{"answer": 1, "cited_articles": "a"}'])
def test_parse_rejects_wrong_shapes(bad):
    assert parse_answer(bad) is None


def test_ask_uses_schema_first():
    backend = ScriptedBackend(GOOD)
    answer, _ = ask(backend, [{"role": "user", "content": "q"}])
    assert answer.cited_articles == [147]
    assert backend.calls[0]["json_schema"] == ModelAnswer.model_json_schema()
    assert len(backend.calls) == 1


def test_ask_retries_once_in_json_mode():
    backend = ScriptedBackend("garbage", GOOD)
    answer, reply = ask(backend, [{"role": "user", "content": "q"}])
    assert answer is not None
    assert backend.calls[1]["json_schema"] is None
    assert reply.seconds == pytest.approx(1.0)


def test_ask_gives_up_after_retry():
    answer, reply = ask(ScriptedBackend("bad", "still bad"), [{"role": "user", "content": "q"}])
    assert answer is None
    assert reply.content == "still bad"


def test_system_prompt_states_the_rules():
    for phrase in ["فقط", "cited_articles", "abstained", "لا تذكر مادة غير موجودة"]:
        assert phrase in SYSTEM_PROMPT


def test_evidence_is_generated_before_the_answer():
    order = list(ModelAnswer.model_json_schema()["properties"])
    assert order.index("evidence") < order.index("answer")


def test_old_replies_without_evidence_still_parse():
    assert parse_answer(GOOD).evidence == []


def test_prompt_version_is_selectable(articles=None):
    v1 = build_messages("س؟", [], "v1")[0]["content"]
    v2 = build_messages("س؟", [], "v2")[0]["content"]
    assert v1 != v2 and "evidence" in v2


def result(retrieved, cited, abstained=False, parse_ok=True, seconds=1.0):
    answer = ModelAnswer(answer="x", cited_articles=cited, abstained=abstained) if parse_ok else None
    return GenerationResult(
        question="q",
        retrieved=retrieved,
        routed=False,
        answer=answer,
        raw="",
        parse_ok=parse_ok,
        model="m",
        seconds=seconds,
    )


def test_summary_rates():
    rows = [
        Scored("a", "plain", (5,), result([5, 6], [5])),  # cites gold
        Scored("b", "plain", (7,), result([8, 9], [8])),  # gold not retrieved
        Scored("c", "plain", (1,), result([1], [99])),  # cites an unseen article
        Scored("d", "plain", (2,), result([2], [], parse_ok=False)),
        Scored("o", "out_of_scope", (), result([3], [], abstained=True)),
    ]
    s = summarize(rows)
    assert s["valid_json"] == pytest.approx(4 / 5)
    assert s["gold_retrieved"] == pytest.approx(3 / 4)
    assert s["answered_cites_gold"] == pytest.approx(1 / 3)
    assert s["raw_answers_citing_unseen"] == pytest.approx(1 / 4)
    assert s["abstained_out_of_scope"] == 1.0
    assert s["raw_one_word_answers"] == 3  # "x" from a, b, c; the declined and unparsed rows do not count


@needs_corpus
class TestWithCorpus:
    def test_article_block_has_number_path_and_text(self, articles):
        block = format_article(articles[146])
        assert block.startswith("[المادة 147]")
        assert articles[146].path_ar in block

    def test_long_articles_are_cut(self, articles):
        longest = max(articles, key=lambda a: len(a.text_ar))
        assert len(format_article(longest)) < MAX_ARTICLE_CHARS + 300

    def test_messages_hold_question_and_articles(self, articles):
        messages = build_messages("سؤال؟", articles[146:148])
        assert messages[0]["role"] == "system"
        assert "[المادة 147]" in messages[1]["content"] and "[المادة 148]" in messages[1]["content"]
        assert messages[1]["content"].endswith("السؤال: سؤال؟")

    def test_pipeline_routes_and_searches(self, articles):
        class Search:
            def search(self, query, k=10):
                return [(163, 1.0), (164, 0.9)][:k]

        backend = ScriptedBackend(GOOD, GOOD)
        pipe = AnswerPipeline(articles, Search(), backend, model_name="fake", top_k=2)
        routed = pipe.answer("ما نص المادة 147؟")
        assert routed.routed and routed.retrieved == [147]
        searched = pipe.answer("من يعوض الضرر؟")
        assert not searched.routed and searched.retrieved == [163, 164]
        assert "[المادة 163]" in backend.calls[1]["messages"][1]["content"]


def test_prompt_example_does_not_leak_an_evaluation_answer():
    """The worked example in the prompt must not use an article that any dev or test question is scored on."""
    import re

    from conftest import ROOT

    gold = set()
    for name in ["dev_v0.jsonl", "dev_v1.jsonl", "test_v1.jsonl"]:
        for line in (ROOT / "data" / "eval" / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                gold |= set(json.loads(line)["gold_articles"])
    from civilrag.generate.prompt import SYSTEM_PROMPT_V2

    example = {int(n) for n in re.findall(r'"article": (\d+)', SYSTEM_PROMPT_V2)}
    assert example and not example & gold


def test_a_failed_call_becomes_an_unparsed_reply_not_a_crash():
    class Broken:
        def chat(self, messages, *, json_schema):
            raise TimeoutError("read timed out")

    answer, reply = ask(Broken(), [{"role": "user", "content": "q"}])
    assert answer is None
    assert reply.content.startswith("ERROR TimeoutError")


class _FakeClient:
    def __init__(self, exc: Exception | None):
        self._exc = exc

    def show(self, model: str):
        if self._exc:
            raise self._exc
        return {"model": model}


def _backend_with(exc: Exception | None):
    from civilrag.generate.llm import OllamaBackend

    backend = OllamaBackend.__new__(OllamaBackend)  # skip __init__: no ollama server or package needed
    backend.model = "qwen3:4b"
    backend._client = _FakeClient(exc)
    return backend


def test_check_ready_passes_when_model_is_served():
    _backend_with(None).check_ready()


def test_check_ready_explains_a_stopped_server():
    import pytest

    from civilrag.generate.llm import BackendUnavailable

    with pytest.raises(BackendUnavailable, match="not running"):
        _backend_with(ConnectionError("Failed to connect to Ollama")).check_ready()


def test_check_ready_explains_a_missing_model():
    import pytest

    from civilrag.generate.llm import BackendUnavailable

    with pytest.raises(BackendUnavailable, match="ollama pull qwen3:4b"):
        _backend_with(RuntimeError("model 'qwen3:4b' not found")).check_ready()
