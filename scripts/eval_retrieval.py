"""Score retrieval on a question file.

uv run python scripts/eval_retrieval.py                          # BM25 plain and stemmed, router on
uv run python scripts/eval_retrieval.py --show-misses            # also list questions whose gold is not in the top 5
uv run python scripts/eval_retrieval.py --embedders bge-m3       # add dense search and BM25 + dense (RRF) rows
uv run python scripts/eval_retrieval.py --embedders bge-m3 e5-large qwen3-0.6b --write-report
uv run python scripts/eval_retrieval.py --embedders bge-m3 --rerank --write-report   # step 4: add reranked rows

The first run with an embedder downloads the model and embeds every article (several minutes on a CPU).
Vectors are cached in data/index/, so later runs only embed the questions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from civilrag.retrieval.base import Searcher
from civilrag.retrieval.bm25 import BM25Index
from civilrag.retrieval.corpus import load_articles
from civilrag.retrieval.embed import DEFAULT_CACHE_DIR, SPECS, DenseIndex, SentenceTransformerEmbedder
from civilrag.retrieval.evaluate import load_questions, make_pipeline, run_questions
from civilrag.retrieval.fusion import RRF_K
from civilrag.retrieval.hybrid import HybridSearcher
from civilrag.retrieval.metrics import summarize, summarize_by_type
from civilrag.retrieval.rerank import DEFAULT_RERANKER, CrossEncoderScorer, RerankSearcher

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
    ap.add_argument("--questions", default="data/eval/dev_v1.jsonl")
    ap.add_argument(
        "--allow-test", action="store_true", help="required to score a held-out test file; never tune on its results"
    )
    ap.add_argument("--tokenizers", nargs="+", default=["plain", "stem"])
    ap.add_argument("--embedders", nargs="*", default=[], choices=sorted(SPECS), help="dense models to evaluate")
    ap.add_argument("--hybrid-tokenizer", default="stem", help="BM25 tokenizer fused with each dense model")
    ap.add_argument("--depth", type=int, default=50, help="how many results each retriever gives the fusion")
    ap.add_argument("--rrf-k", type=int, default=RRF_K)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--rerank", action="store_true", help="rerank each dense and hybrid result with a cross-encoder")
    ap.add_argument("--reranker", default=DEFAULT_RERANKER)
    ap.add_argument("--pool", type=int, nargs="+", default=[20], help="candidates passed to the reranker")
    ap.add_argument("--no-router", action="store_true", help="search for every question, even ones naming an article")
    ap.add_argument("--show-misses", action="store_true")
    ap.add_argument("--write-report", nargs="?", const="reports/retrieval.md", default=None)
    args = ap.parse_args()

    if "test" in Path(args.questions).name and not args.allow_test:
        ap.error(f"{args.questions} is a held-out test set; score it only at a release, with --allow-test")
    articles = load_articles(args.corpus)
    valid = {a.article_number for a in articles}
    questions = load_questions(args.questions, valid)
    by_id = {q["id"]: q for q in questions}
    print(f"{len(questions)} questions, {len(articles)} articles\n")

    overall: dict[str, dict[str, float]] = {}
    report_parts: list[str] = []

    def score(label: str, searcher: Searcher) -> None:
        results = run_questions(questions, make_pipeline(searcher, valid, use_router=not args.no_router))
        suffix = "" if args.no_router else " + router"
        overall[label + suffix] = summarize(results)
        if not args.no_router:
            # The router answers article-number questions for free; this row shows search on its own.
            overall[f"{label}, search only"] = summarize([r for r in results if not r.routed])
        by_type = table(summarize_by_type(results), "Question type")
        print(f"== {label}{suffix} ==\n{by_type}")
        report_parts.append(f"### {label}{suffix}, by question type\n\n{by_type}")
        if args.show_misses:
            for r in results:
                if r.first_hit_rank() is None or r.first_hit_rank() > 5:
                    print(f"  MISS {r.id} ({r.type}) gold={list(r.gold)} got={list(r.retrieved[:5])}")
                    print(f"       {by_id[r.id]['question']}")
            print()

    bm25: dict[str, BM25Index] = {}
    for name in dict.fromkeys([*args.tokenizers, *([args.hybrid_tokenizer] if args.embedders else [])]):
        bm25[name] = BM25Index(articles, name)
    for name in args.tokenizers:
        score(f"BM25 {name}", bm25[name])

    embedder_rows: list[str] = []
    rerank_rows: list[str] = []
    scorer = CrossEncoderScorer(args.reranker) if args.rerank else None

    def rerank(label: str, first_stage: Searcher) -> None:
        for pool in args.pool:
            searcher = RerankSearcher(first_stage, scorer, articles, pool=pool)
            score(f"{label} → rerank top {pool}", searcher)
            if searcher.timings:
                times = sorted(searcher.timings)
                mean = sum(times) / len(times)
                p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
                rerank_rows.append(f"| {label} | {pool} | {mean:.2f} | {p95:.2f} | {len(times)} |")
                print(f"   rerank time per question: mean {mean:.2f} s, p95 {p95:.2f} s\n")

    for key in args.embedders:
        print(f"-- {key}: loading or building the article vectors (first run is slow)")
        dense = DenseIndex(articles, SentenceTransformerEmbedder(SPECS[key]), key, cache_dir=args.cache_dir or None)
        source = "cache" if dense.loaded_from_cache else "built now"
        seconds = f"{dense.build_seconds:.0f} s" if dense.build_seconds is not None else "n/a"
        embedder_rows.append(f"| {key} | `{SPECS[key].model_id}` | {dense.dimensions} | {seconds} ({source}) |")
        score(f"{key} dense", dense)
        hybrid = HybridSearcher(bm25[args.hybrid_tokenizer], dense, depth=args.depth, rrf_k=args.rrf_k)
        score(f"BM25 {args.hybrid_tokenizer} + {key} (RRF)", hybrid)
        if scorer is not None:
            rerank(f"{key} dense", dense)
            rerank(f"BM25 {args.hybrid_tokenizer} + {key} (RRF)", hybrid)

    summary = table(overall, "Pipeline")
    print("== Overall ==\n" + summary)
    if args.write_report:
        path = Path(args.write_report)
        path.parent.mkdir(parents=True, exist_ok=True)
        models = ""
        if embedder_rows:
            models = (
                "## Embedding models\n\n| Key | Model | Dimensions | Time to embed all articles on this CPU |\n"
                "|---|---|---|---|\n" + "\n".join(embedder_rows) + "\n\n"
                f"Hybrid rows fuse BM25 ({args.hybrid_tokenizer}) with the dense model by Reciprocal Rank Fusion, "
                f"k = {args.rrf_k}, top {args.depth} from each side.\n\n"
            )
        if rerank_rows:
            models += (
                f"## Reranker\n\n`{args.reranker}` reorders the first-stage candidates. Time is the reranking "
                "alone, per question that used search, on this CPU.\n\n"
                "| First stage | Candidates | Mean s | p95 s | Questions |\n|---|---|---|---|---|\n"
                + "\n".join(rerank_rows)
                + "\n\n"
            )
        text = (
            "# Retrieval results\n\n"
            f"Question file: `{args.questions}` ({len(questions)} questions). "
            f"With {len(questions)} questions, one question is {100 / len(questions):.0f} points of Recall@k, "
            "so treat a one- or two-question difference as noise.\n\n"
            "Recall@k counts the share of a question's gold articles in the top k; Hit@k counts a question as found "
            "when any one gold article is there. The *search only* rows leave out questions the article lookup "
            "router answered, so they measure search alone; compare search changes on those rows.\n\n"
            + models
            + "## Overall\n\n"
            + summary
            + "\n## By question type\n\n"
            + "\n".join(report_parts)
        )
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
