"""Score retrieval on a question file.

uv run python scripts/eval_retrieval.py                       # BM25 plain and stemmed, router on
uv run python scripts/eval_retrieval.py --show-misses         # also list questions whose gold is not in the top 5
uv run python scripts/eval_retrieval.py --write-report        # write the table to reports/retrieval.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from civilrag.retrieval.bm25 import BM25Index
from civilrag.retrieval.corpus import load_articles
from civilrag.retrieval.evaluate import load_questions, make_pipeline, run_questions
from civilrag.retrieval.metrics import summarize, summarize_by_type

COLS = ("recall@1", "recall@5", "recall@10", "hit@1", "hit@5", "hit@10", "mrr@10")


def table(rows: dict[str, dict[str, float]], first_col: str) -> str:
    head = (
        f"| {first_col} | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {name} | {int(s['n'])} | " + " | ".join(f"{s[c]:.2f}" for c in COLS) + " |\n" for name, s in rows.items()
    )
    return head + body


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/corpus/articles.jsonl")
    ap.add_argument("--questions", default="data/eval/dev_v0.jsonl")
    ap.add_argument("--tokenizers", nargs="+", default=["plain", "stem"])
    ap.add_argument("--no-router", action="store_true", help="search for every question, even ones naming an article")
    ap.add_argument("--show-misses", action="store_true")
    ap.add_argument("--write-report", nargs="?", const="reports/retrieval.md", default=None)
    args = ap.parse_args()

    articles = load_articles(args.corpus)
    valid = {a.article_number for a in articles}
    questions = load_questions(args.questions, valid)
    print(f"{len(questions)} questions, {len(articles)} articles\n")

    overall: dict[str, dict[str, float]] = {}
    report_parts: list[str] = []
    for name in args.tokenizers:
        index = BM25Index(articles, name)
        results = run_questions(questions, make_pipeline(index, valid, use_router=not args.no_router))
        label = f"BM25 {name}" + ("" if args.no_router else " + router")
        overall[label] = summarize(results)
        if not args.no_router:
            # The router answers article-number questions for free; this row shows search on its own.
            overall[f"BM25 {name}, search only"] = summarize([r for r in results if not r.routed])
        by_type = table(summarize_by_type(results), "Question type")
        print(f"== {label} ==\n{by_type}")
        report_parts.append(f"### {label}, by question type\n\n{by_type}")
        if args.show_misses:
            for r in results:
                if r.first_hit_rank() is None or r.first_hit_rank() > 5:
                    q = next(q for q in questions if q["id"] == r.id)
                    got = list(r.retrieved[:5])
                    print(f"  MISS {r.id} ({r.type}) gold={list(r.gold)} got={got}\n       {q['question']}")
            print()

    summary = table(overall, "Pipeline")
    print("== Overall ==\n" + summary)
    if args.write_report:
        path = Path(args.write_report)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = (
            "# Retrieval results\n\n"
            f"Question file: `{args.questions}` ({len(questions)} questions). "
            "With 20 questions, one question is 5 points of Recall, so a one-question difference is noise.\n\n"
            "Recall@k counts the share of a question's gold articles in the top k; Hit@k counts a question as found "
            "when any one gold article is there. The *search only* rows leave out questions the article lookup "
            "router answered, so they measure search alone; compare later search changes on those rows.\n\n"
            "## Overall\n\n" + summary + "\n## By question type\n\n" + "\n".join(report_parts)
        )
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
