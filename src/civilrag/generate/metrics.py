"""Automatic checks on answers. They do not judge whether an answer is legally right; a person does.

Rates are computed on the final answer (after guard.py) unless the name says "raw".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from civilrag.generate.schema import FinalAnswer, GenerationResult


@dataclass(frozen=True)
class Scored:
    id: str
    type: str
    gold: tuple[int, ...]  # empty for out-of-scope questions
    result: GenerationResult

    @property
    def in_scope(self) -> bool:
        return bool(self.gold)

    @property
    def final(self) -> FinalAnswer | None:
        return self.result.final

    @property
    def raw_cited(self) -> list[int]:
        return self.result.answer.cited_articles if self.result.answer else []

    @property
    def cited(self) -> list[int]:
        if self.final is not None:
            return self.final.cited_articles
        return self.raw_cited

    @property
    def abstained(self) -> bool:
        if self.final is not None:
            return self.final.abstained
        return self.result.answer is None or self.result.answer.abstained  # no parsed answer: nothing is shown

    @property
    def raw_cites_unseen(self) -> bool:
        return any(n not in self.result.retrieved for n in self.raw_cited)

    @property
    def cites_unseen(self) -> bool:
        return any(n not in self.result.retrieved for n in self.cited)

    @property
    def gold_retrieved(self) -> bool:
        return bool(set(self.gold) & set(self.result.retrieved))

    @property
    def gold_cited(self) -> bool:
        return bool(set(self.gold) & set(self.cited))

    def citation_precision(self) -> float:
        return len(set(self.cited) & set(self.gold)) / len(set(self.cited)) if self.cited else 0.0

    def citation_recall(self) -> float:
        return len(set(self.cited) & set(self.gold)) / len(set(self.gold)) if self.gold else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: Sequence[Scored]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    parsed = [r for r in rows if r.result.parse_ok]
    ins = [r for r in rows if r.in_scope]
    oos = [r for r in rows if not r.in_scope]
    answered = [r for r in ins if not r.abstained]
    times = sorted(r.result.seconds for r in rows if r.result.seconds is not None)
    events = [e for r in rows if r.final for e in r.final.guard_events]
    return {
        "n": n,
        "valid_json": len(parsed) / n,
        "in_scope": len(ins),
        "gold_retrieved": _mean([float(r.gold_retrieved) for r in ins]),
        "answered_in_scope": len(answered) / len(ins) if ins else 0.0,
        "answered_cites_gold": _mean([float(r.gold_cited) for r in answered]),
        "citation_precision": _mean([r.citation_precision() for r in answered]),
        "citation_recall": _mean([r.citation_recall() for r in answered]),
        "one_word_answers": _mean([float(len(r.final.answer.split()) <= 2) for r in answered if r.final is not None]),
        # The guard hides bare "لا" replies behind "not covered", so the final rate above is ~0 by design.
        # This one counts what the model itself wrote, which is the problem a better prompt or model must fix.
        "raw_one_word_answers": sum(
            len(r.result.answer.answer.split()) <= 2
            for r in parsed
            if r.result.answer and not r.result.answer.abstained
        ),
        "raw_answers_citing_unseen": _mean([float(r.raw_cites_unseen) for r in parsed]),
        "answers_citing_unseen": _mean([float(r.cites_unseen) for r in rows if not r.abstained]),
        "out_of_scope": len(oos),
        "abstained_out_of_scope": _mean([float(r.abstained) for r in oos]),
        "dropped_citations": sum(e.startswith(("dropped_unseen_citation", "unseen_article_in_text")) for e in events),
        "unverified_quotes": sum(e.startswith("unverified_quote") for e in events),
        "abstained_low_score": sum(bool(r.final and r.final.abstain_reason == "low_retrieval_score") for r in rows),
        "abstained_no_citation": sum(bool(r.final and r.final.abstain_reason == "no_valid_citation") for r in rows),
        "mean_seconds": _mean(times),
        "p95_seconds": times[min(len(times) - 1, int(0.95 * len(times)))] if times else 0.0,
    }
