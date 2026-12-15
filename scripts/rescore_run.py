"""Apply the current answer checks (guard.py) to a saved run, without calling the model again.

    uv run python scripts/rescore_run.py runs/generation_qwen3-4b_20261213-102015.jsonl

Prints the metrics table before and after the checks. Runs saved before step 6 have no search score, so the
low-score rule is skipped for them.
"""

from __future__ import annotations

import argparse
import json
import sys

from civilrag.generate.guard import apply_guards
from civilrag.generate.metrics import Scored, summarize
from civilrag.generate.schema import GenerationResult
from civilrag.retrieval.corpus import load_articles

KEYS = [
    "answered_in_scope",
    "answered_cites_gold",
    "citation_precision",
    "citation_recall",
    "one_word_answers",
    "raw_one_word_answers",
    "answers_citing_unseen",
    "abstained_out_of_scope",
    "dropped_citations",
    "unverified_quotes",
    "abstained_no_citation",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--abstain-below", type=float)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    by_number = {a.article_number: a for a in load_articles("data/corpus/articles.jsonl")}
    before, after = [], []
    with open(args.run, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            fields = {k: row.get(k) for k in GenerationResult.model_fields if k in row and k != "final"}
            result = GenerationResult(**fields)
            before.append(Scored(row["id"], row["type"], tuple(row["gold"]), result))
            guarded = result.model_copy(
                update={
                    "final": apply_guards(
                        result.answer,
                        result.retrieved,
                        by_number,
                        routed=result.routed,
                        top_score=result.top_score,
                        abstain_below=args.abstain_below,
                    )
                }
            )
            after.append(Scored(row["id"], row["type"], tuple(row["gold"]), guarded))

    a, b = summarize(before), summarize(after)
    print("| Metric | Before checks | After checks |\n|---|---|---|")
    for k in KEYS:
        fmt = (lambda v: f"{v:.2f}") if isinstance(b[k], float) else str
        print(f"| {k} | {fmt(a[k])} | {fmt(b[k])} |")
    print("\nDeclined by the checks:")
    for x, y in zip(before, after, strict=True):
        if y.abstained and not x.abstained:
            print(f"  {y.id} ({y.final.abstain_reason}) was: {x.result.answer.answer[:80] if x.result.answer else ''}")


if __name__ == "__main__":
    main()
