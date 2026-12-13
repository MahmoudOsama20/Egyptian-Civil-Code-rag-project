"""Automatic checks on generated answers. They do not judge whether an answer is legally right; a person does."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from civilrag.generate.schema import GenerationResult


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
    def cited(self) -> list[int]:
        return self.result.answer.cited_articles if self.result.answer else []

    @property
    def abstained(self) -> bool:
        return bool(self.result.answer and self.result.answer.abstained)

    @property
    def cites_outside_retrieved(self) -> list[int]:
        """Citations of articles the model was never shown: the failure step 6's guard removes."""
        return [n for n in self.cited if n not in self.result.retrieved]

    @property
    def gold_retrieved(self) -> bool:
        return bool(set(self.gold) & set(self.result.retrieved))

    @property
    def gold_cited(self) -> bool:
        return bool(set(self.gold) & set(self.cited))


def summarize(rows: Sequence[Scored]) -> dict[str, float]:
    """Rates over the rows. Citation rates are over in-scope answers that parsed and did not abstain."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    parsed = [r for r in rows if r.result.parse_ok]
    ins = [r for r in rows if r.in_scope]
    oos = [r for r in rows if not r.in_scope]
    answered = [r for r in ins if r.result.parse_ok and not r.abstained]
    times = sorted(r.result.seconds for r in rows if r.result.seconds is not None)
    out: dict[str, float] = {
        "n": n,
        "valid_json": len(parsed) / n,
        "in_scope": len(ins),
        "gold_retrieved": sum(r.gold_retrieved for r in ins) / len(ins) if ins else 0.0,
        "abstained_in_scope": sum(r.abstained for r in ins) / len(ins) if ins else 0.0,
        "answered_cites_gold": sum(r.gold_cited for r in answered) / len(answered) if answered else 0.0,
        "answers_citing_unseen": sum(bool(r.cites_outside_retrieved) for r in parsed) / len(parsed) if parsed else 0.0,
        "one_word_answers": sum(len(r.result.answer.answer.split()) <= 2 for r in answered) / len(answered)
        if answered
        else 0.0,
        "answers_without_citation": sum(not r.cited for r in answered) / len(answered) if answered else 0.0,
        "out_of_scope": len(oos),
        "abstained_out_of_scope": sum(r.abstained for r in oos) / len(oos) if oos else 0.0,
        "mean_seconds": sum(times) / len(times) if times else 0.0,
        "p95_seconds": times[min(len(times) - 1, int(0.95 * len(times)))] if times else 0.0,
    }
    return out
