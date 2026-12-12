"""Retrieval metrics, overall and per question type.

- Recall@k: share of a question's gold articles found in the top k.
- Hit@k: 1 if at least one gold article is in the top k. Use it for questions that any one of
  several articles answers fully, where Recall@1 can never reach 1.
- MRR@10: 1 / rank of the first gold article, 0 if it is not in the top 10.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

KS = (1, 5, 10)


@dataclass(frozen=True)
class QuestionResult:
    id: str
    type: str
    gold: tuple[int, ...]
    retrieved: tuple[int, ...]  # article numbers, best first
    routed: bool = False  # answered by the article lookup router, not by search

    def first_hit_rank(self) -> int | None:
        """1-based rank of the first gold article in the results, or None."""
        gold = set(self.gold)
        for rank, number in enumerate(self.retrieved, start=1):
            if number in gold:
                return rank
        return None


def recall_at(result: QuestionResult, k: int) -> float:
    """Share of gold articles found in the top k (1.0 when every gold article is there)."""
    if not result.gold:
        return 0.0
    top = set(result.retrieved[:k])
    return sum(g in top for g in result.gold) / len(result.gold)


def hit_at(result: QuestionResult, k: int) -> float:
    """1.0 if at least one gold article is in the top k."""
    return 1.0 if set(result.gold) & set(result.retrieved[:k]) else 0.0


def reciprocal_rank(result: QuestionResult, k: int = 10) -> float:
    rank = result.first_hit_rank()
    return 1.0 / rank if rank is not None and rank <= k else 0.0


def summarize(results: Sequence[QuestionResult]) -> dict[str, float]:
    """Mean Recall@1/5/10, Hit@1/5/10 and MRR@10 over the results."""
    n = len(results)
    if n == 0:
        return {"n": 0, **{f"recall@{k}": 0.0 for k in KS}, **{f"hit@{k}": 0.0 for k in KS}, "mrr@10": 0.0}
    out: dict[str, float] = {"n": n}
    for k in KS:
        out[f"recall@{k}"] = sum(recall_at(r, k) for r in results) / n
    for k in KS:
        out[f"hit@{k}"] = sum(hit_at(r, k) for r in results) / n
    out["mrr@10"] = sum(reciprocal_rank(r) for r in results) / n
    return out


def summarize_by_type(results: Sequence[QuestionResult]) -> dict[str, dict[str, float]]:
    groups: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in results:
        groups[r.type].append(r)
    return {t: summarize(rs) for t, rs in sorted(groups.items())}
