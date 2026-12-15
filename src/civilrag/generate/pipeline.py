"""Question -> retrieved articles -> cited answer, built from configs/retrieval.yaml and configs/generation.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from civilrag.extract.schema import Article
from civilrag.generate.guard import apply_guards
from civilrag.generate.llm import ChatBackend, OllamaBackend, ask
from civilrag.generate.prompt import build_messages
from civilrag.generate.schema import GenerationResult
from civilrag.retrieval.base import Searcher
from civilrag.retrieval.corpus import load_articles
from civilrag.retrieval.router import parse_article_request


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class AnswerPipeline:
    def __init__(
        self,
        articles: list[Article],
        searcher: Searcher,
        backend: ChatBackend,
        *,
        model_name: str,
        top_k: int = 5,
        use_router: bool = True,
        prompt_version: str = "v1",
        abstain_below: float | None = None,
    ):
        self._by_number = {a.article_number: a for a in articles}
        self._valid = set(self._by_number)
        self.searcher = searcher
        self.backend = backend
        self.model_name = model_name
        self.top_k = top_k
        self.use_router = use_router
        self.prompt_version = prompt_version
        self.abstain_below = abstain_below

    def retrieve(self, question: str) -> tuple[list[int], bool, float | None]:
        """(article numbers, answered by the router, best search score or None)."""
        if self.use_router:
            named = parse_article_request(question, self._valid)
            if named:
                return named[: self.top_k], True, None
        hits = self.searcher.search(question, k=self.top_k)
        return [n for n, _ in hits], False, (hits[0][1] if hits else None)

    def answer(self, question: str) -> GenerationResult:
        numbers, routed, top_score = self.retrieve(question)
        messages = build_messages(question, [self._by_number[n] for n in numbers], self.prompt_version)
        parsed, reply = ask(self.backend, messages)
        return GenerationResult(
            question=question,
            retrieved=numbers,
            routed=routed,
            answer=parsed,
            raw=reply.content,
            parse_ok=parsed is not None,
            model=self.model_name,
            prompt_tokens=reply.prompt_tokens,
            output_tokens=reply.output_tokens,
            seconds=reply.seconds,
            top_score=top_score,
            final=apply_guards(
                parsed,
                numbers,
                self._by_number,
                routed=routed,
                top_score=top_score,
                abstain_below=self.abstain_below,
            ),
        )


def build_pipeline(
    retrieval_config: str | Path = "configs/retrieval.yaml",
    generation_config: str | Path = "configs/generation.yaml",
    corpus: str | Path = "data/corpus/articles.jsonl",
    *,
    model: str | None = None,
    think: bool | None = None,
    prompt_version: str | None = None,
    num_ctx: int | None = None,
) -> AnswerPipeline:
    """The real pipeline: BGE-M3 dense search on CPU and an Ollama model on the GPU."""
    from civilrag.retrieval.embed import SPECS, DenseIndex, SentenceTransformerEmbedder

    rcfg, gcfg = load_config(retrieval_config), load_config(generation_config)
    llm = gcfg["llm"]
    name = model or llm["model"]
    backend = OllamaBackend(
        name,
        host=llm.get("host"),
        num_ctx=num_ctx or llm["num_ctx"],
        temperature=llm["temperature"],
        think=llm["think"] if think is None else think,
        max_tokens=llm.get("max_tokens_thinking", 2048) if (think or llm["think"]) else llm.get("max_tokens", 768),
        timeout_s=llm.get("timeout_s", 180),
    )
    # Checked before the embedding model loads, so a stopped Ollama fails in a second, not after a full run.
    backend.check_ready()
    articles = load_articles(corpus)
    key = rcfg["retriever"]["embedder"]
    searcher = DenseIndex(articles, SentenceTransformerEmbedder(SPECS[key]), key)
    return AnswerPipeline(
        articles,
        searcher,
        backend,
        model_name=name,
        top_k=rcfg["retriever"]["top_k"],
        use_router=rcfg.get("router", True),
        prompt_version=prompt_version or gcfg.get("prompt_version", "v1"),
        abstain_below=rcfg.get("abstention", {}).get("abstain_below"),
    )
