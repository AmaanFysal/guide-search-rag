"""Command line entry point: `guidesearch <command>`; see `guidesearch --help`."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from guidesearch.chunk import STRATEGIES, load_chunks, write_chunks
from guidesearch.evaluate import RunResult, evaluate
from guidesearch.fetch import fetch_all, load_lock
from guidesearch.golden import GoldenError, load_golden, relevant_chunk_ids
from guidesearch.manifest import load_manifest
from guidesearch.parse import load_document, parse_source, save_document

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.yaml"
RAW = DATA / "raw"
PARSED = DATA / "parsed"
CHUNKS = DATA / "chunks"
GOLDEN = DATA / "golden" / "questions.yaml"
INDEX_CACHE = DATA / "index"
MODEL_CACHE = ROOT / ".cache" / "models"
RESULTS = ROOT / "results" / "retrieval"
ANSWER_RESULTS = ROOT / "results" / "answers"
# Committed, so retrieval runs with +decomp are reproducible without API calls
DECOMP_CACHE = DATA / "decompositions.json"
# Best configuration from `eval-retrieval`; used by `ask` and answer evaluation
PIPELINE_STRATEGY = "section"
PIPELINE_RETRIEVER = "hybrid+ctx+rerank"
# +ctx: title and heading path indexed with the chunk; +rerank: cross-encoder over the top 20
RETRIEVERS = (
    "bm25",
    "dense",
    "hybrid",
    "bm25+ctx",
    "dense+ctx",
    "hybrid+ctx",
    "dense+ctx+rerank",
    "hybrid+rerank",
    "hybrid+ctx+rerank",
    "hybrid+ctx+rerank+cap1",
    "hybrid+ctx+rerank+cap2",
    "hybrid+ctx+rerank+cap3",
    "hybrid+ctx+rerank+decomp",  # calls the API for questions not in DECOMP_CACHE
    "hybrid+ctx+rerank+decomp+cap2",
)


def cmd_fetch(args: argparse.Namespace) -> None:
    sources = load_manifest(MANIFEST)
    print(f"Fetching {len(sources)} sources into {RAW.relative_to(ROOT)}/")
    fetch_all(sources, RAW, refresh=args.refresh)


def cmd_parse(args: argparse.Namespace) -> None:
    sources = load_manifest(MANIFEST)
    lock = load_lock(RAW)
    missing = [s.id for s in sources if s.id not in lock]
    if missing:
        sys.exit(f"Not fetched yet: {', '.join(missing)}. Run `guidesearch fetch` first.")

    for stale in PARSED.glob("*.json"):
        stale.unlink()
    print(f"Parsing {len(sources)} documents into {PARSED.relative_to(ROOT)}/")
    for source in sources:
        doc = parse_source(source, RAW, lock[source.id])
        save_document(doc, PARSED)
        words = len(doc.text.split())
        print(f"  {doc.id:<42} {len(doc.sections):>4} sections {words:>7,} words")


def cmd_chunk(args: argparse.Namespace) -> None:
    sources = load_manifest(MANIFEST)
    docs = [load_document(PARSED / f"{s.id}.json") for s in sources]
    params = {
        "fixed": {"size": args.fixed_size, "overlap": args.fixed_overlap},
        "section": {"max_words": args.section_max},
    }
    for name, fn in STRATEGIES.items():
        chunks = [c for doc in docs for c in fn(doc, **params[name])]
        path = CHUNKS / f"{name}.jsonl"
        write_chunks(chunks, path)
        lengths = [len(c.text.split()) for c in chunks]
        print(
            f"  {name:<8} {len(chunks):>5} chunks  words min {min(lengths)}"
            f" / median {statistics.median(lengths):.0f} / max {max(lengths)}"
            f"  -> {path.relative_to(ROOT)}"
        )


def cmd_golden(args: argparse.Namespace) -> None:
    """Check every quote resolves, and that each strategy has chunks covering every piece of
    evidence (otherwise recall would be capped below 1 for reasons unrelated to retrieval)."""
    questions = _load_golden_or_exit()

    by_type: dict[str, int] = {}
    for q in questions:
        by_type[q.type] = by_type.get(q.type, 0) + 1
    reviewed = sum(q.reviewed for q in questions)
    print(f"{len(questions)} questions, {reviewed} reviewed by hand")
    print("  " + ", ".join(f"{t}: {n}" for t, n in sorted(by_type.items())))

    problems = 0
    for name in STRATEGIES:
        chunks = load_chunks(CHUNKS / f"{name}.jsonl")
        counts = []
        for q in questions:
            for i, ids in enumerate(relevant_chunk_ids(q, chunks)):
                counts.append(len(ids))
                if not ids:
                    problems += 1
                    print(f"  {name}: {q.id} evidence {i + 1} has no relevant chunk")
        print(
            f"  {name:<8} relevant chunks per evidence: min {min(counts)}"
            f" / median {statistics.median(counts):.0f} / max {max(counts)}"
        )
    if problems:
        sys.exit(f"{problems} evidence items cannot be retrieved under some strategy")


def _load_golden_or_exit() -> list:
    sources = load_manifest(MANIFEST)
    docs = {s.id: load_document(PARSED / f"{s.id}.json") for s in sources}
    try:
        return load_golden(GOLDEN, docs)
    except GoldenError as exc:
        sys.exit(str(exc))


def cmd_eval_retrieval(args: argparse.Namespace) -> None:
    from guidesearch.retrieve import CrossEncoder, Embedder, build_retriever

    questions = _load_golden_or_exit()
    titles = {s.id: load_document(PARSED / f"{s.id}.json").title for s in load_manifest(MANIFEST)}
    needs_embedder = any(not r.startswith("bm25") for r in args.retriever)
    needs_encoder = any("rerank" in r for r in args.retriever)
    embedder = Embedder(args.model, MODEL_CACHE) if needs_embedder else None
    encoder = CrossEncoder(args.rerank_model, MODEL_CACHE) if needs_encoder else None
    decomposer = _decomposer() if any("decomp" in r for r in args.retriever) else None
    store = _vector_store(args.vector_store)
    runs: list[RunResult] = []
    for strategy in args.strategy:
        chunks = load_chunks(CHUNKS / f"{strategy}.jsonl")
        for name in args.retriever:
            cache = INDEX_CACHE / strategy
            retriever = build_retriever(
                name, chunks, titles, embedder, encoder, cache, decomposer, store
            )
            run = evaluate(retriever, strategy, questions, chunks)
            runs.append(run)
            RESULTS.mkdir(parents=True, exist_ok=True)
            out = RESULTS / f"{strategy}-{name}.json"
            out.write_text(json.dumps(run.to_dict(), indent=1) + "\n")

    n = len(runs[0].questions)
    print(f"{n} answerable questions, {len(questions) - n} unanswerable skipped")
    header = f"{'chunks':<8} {'retriever':<30} {'R@5':>6} {'R@20':>6} {'MRR@10':>7} {'nDCG@10':>8}"
    print(header + f" {'p50 ms':>7}")
    for r in runs:
        print(
            f"{r.strategy:<8} {r.retriever:<30} {r.mean('recall@5'):>6.3f}"
            f" {r.mean('recall@20'):>6.3f} {r.mean('mrr@10'):>7.3f} {r.mean('ndcg@10'):>8.3f}"
            f" {r.latency_p50_ms:>7.1f}"
        )
    types = sorted({q.type for q in runs[0].questions})
    print("\nrecall@5 by question type")
    print(f"{'chunks':<8} {'retriever':<30} " + " ".join(f"{t:>11}" for t in types))
    for r in runs:
        cells = " ".join(f"{r.mean('recall@5', t):>11.3f}" for t in types)
        print(f"{r.strategy:<8} {r.retriever:<30} {cells}")
    print(f"\nPer-question results in {RESULTS.relative_to(ROOT)}/")


def _vector_store(name: str | None = None):
    """None for the in-memory store, or a pgvector store when asked for (by argument or
    GUIDESEARCH_VECTOR_STORE=pgvector). DATABASE_URL defaults to the compose.yaml database."""
    import os

    name = name or os.environ.get("GUIDESEARCH_VECTOR_STORE", "memory")
    if name == "memory":
        return None
    if name != "pgvector":
        sys.exit(f"Unknown vector store {name!r}: use memory or pgvector")
    from guidesearch.vectorstore import PgVectorStore, database_url

    try:
        return PgVectorStore()
    except Exception as exc:  # psycopg raises several connection error types
        sys.exit(
            f"Could not connect to Postgres at {database_url()}: {exc}\n"
            "Start it with `docker compose up -d`."
        )


def _decomposer():
    import anthropic

    from guidesearch.decompose import Decomposer

    return Decomposer(anthropic.Anthropic(), DECOMP_CACHE)


def build_generator(retriever_name: str = PIPELINE_RETRIEVER, model: str | None = None):
    from guidesearch.generate import MODEL, Generator
    from guidesearch.retrieve import CrossEncoder, Embedder, build_retriever

    docs = {s.id: load_document(PARSED / f"{s.id}.json") for s in load_manifest(MANIFEST)}
    titles = {d.id: d.title for d in docs.values()}
    chunks = load_chunks(CHUNKS / f"{PIPELINE_STRATEGY}.jsonl")
    retriever = build_retriever(
        retriever_name,
        chunks,
        titles,
        Embedder(cache_dir=MODEL_CACHE),
        CrossEncoder(cache_dir=MODEL_CACHE),
        INDEX_CACHE / PIPELINE_STRATEGY,
        _decomposer() if "decomp" in retriever_name else None,
        _vector_store(),
    )
    return Generator(retriever, chunks, docs, model=model or MODEL)


def cmd_ask(args: argparse.Namespace) -> None:
    import anthropic

    generator = build_generator()
    try:
        ans = generator.answer(args.question)
    except anthropic.AuthenticationError:
        sys.exit("Anthropic rejected the credentials. Check ANTHROPIC_API_KEY.")
    except TypeError as exc:
        # The SDK raises TypeError when it finds no credentials at all
        if "authentication" not in str(exc):
            raise
        sys.exit("No Anthropic credentials found. Set ANTHROPIC_API_KEY.")
    except anthropic.APIConnectionError as exc:
        sys.exit(f"Could not reach the Anthropic API: {exc}")
    if not ans.found:
        print("Not found in the indexed guidance.")
    else:
        print(ans.text)
        print("\nSources")
        for n, src in enumerate(ans.sources, start=1):
            print(f'  [{n}] {src.title}\n      {src.url}\n      "{src.cited_text.strip()}"')
    print(
        f"\n{ans.model}, {ans.input_tokens:,} in / {ans.output_tokens:,} out tokens,"
        f" retrieval {ans.retrieval_ms:,.0f} ms, generation {ans.generation_ms:,.0f} ms"
    )


def cmd_eval_answers(args: argparse.Namespace) -> None:
    from guidesearch.answer_eval import evaluate_answers, rejudge, summarise

    questions = _load_golden_or_exit()
    if args.ids:
        unknown = set(args.ids) - {q.id for q in questions}
        if unknown:
            sys.exit(f"Unknown question ids: {', '.join(sorted(unknown))}")
        questions = [q for q in questions if q.id in args.ids]
    from guidesearch.generate import MODEL

    name = f"{PIPELINE_STRATEGY}-{args.retriever}-{args.model or MODEL}"
    name += "-subset" if args.ids else ""
    out = ANSWER_RESULTS / f"{name}.json"
    generator = build_generator(args.retriever, args.model)
    if args.rejudge:
        if not out.exists():
            sys.exit(f"No saved answers to re-judge at {out.relative_to(ROOT)}")
        print(f"Re-judging {len(questions)} saved answers")
        results = rejudge(generator, questions, json.loads(out.read_text()), args.workers)
    else:
        print(f"Answering and judging {len(questions)} questions")
        results = evaluate_answers(generator, questions, workers=args.workers)
    summary = summarise(results)
    ANSWER_RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "questions": [r.to_dict() for r in results]}
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")

    def fmt(x):
        return "n/a" if x is None else f"{x:.3f}"

    print(f"\nrefusal accuracy (unanswerable)  {fmt(summary['refusal_accuracy'])}")
    print(f"  strict, NOT_FOUND only         {fmt(summary['strict_refusal_accuracy'])}")
    print(f"false refusal rate (answerable)  {fmt(summary['false_refusal_rate'])}")
    print(f"correctness (judge)              {fmt(summary['correctness'])}")
    print(f"citation recall                  {fmt(summary['citation_recall'])}")
    print(f"faithfulness (judge)             {fmt(summary['faithfulness'])}")
    print(f"fully faithful answers           {fmt(summary['fully_faithful_share'])}")
    print(f"contradicts reference            {summary['contradictions']}")
    for t, row in summary["by_type"].items():
        print(
            f"  {t:<12} n={row['n']:<3} correctness {fmt(row['correctness'])}"
            f"  citation recall {fmt(row['citation_recall'])}"
        )
    lat, cost = summary["latency_p50_ms"], summary["cost_usd"]
    print(f"p50 latency: retrieval {lat['retrieval']} ms, generation {lat['generation']} ms")
    print(f"cost: generation ${cost['generation']}, judge ${cost['judge']}")
    print(f"Per-question results in {out.relative_to(ROOT)}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from guidesearch.api import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)


def cmd_ingest(args: argparse.Namespace) -> None:
    cmd_fetch(args)
    cmd_parse(args)
    print("Chunking")
    cmd_chunk(args)


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")  # ANTHROPIC_API_KEY; real environment variables take precedence
    parser = argparse.ArgumentParser(prog="guidesearch")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_fetch_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--refresh", action="store_true", help="re-download every source")

    def add_chunk_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--fixed-size", type=int, default=300, help="words per fixed chunk")
        p.add_argument("--fixed-overlap", type=int, default=50, help="words of overlap")
        p.add_argument("--section-max", type=int, default=400, help="max words per section chunk")

    p = sub.add_parser("fetch", help="download sources listed in data/manifest.yaml")
    add_fetch_args(p)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("parse", help="parse raw files into documents with sections")
    p.set_defaults(func=cmd_parse)

    p = sub.add_parser("chunk", help="chunk parsed documents with every strategy")
    add_chunk_args(p)
    p.set_defaults(func=cmd_chunk)

    p = sub.add_parser("golden", help="validate the golden question set against the chunks")
    p.set_defaults(func=cmd_golden)

    p = sub.add_parser("eval-retrieval", help="score retrievers on the golden set")
    p.add_argument("--strategy", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES))
    p.add_argument("--retriever", nargs="+", choices=RETRIEVERS, default=list(RETRIEVERS))
    p.add_argument("--model", default="BAAI/bge-base-en-v1.5", help="embedding model")
    p.add_argument("--rerank-model", default="BAAI/bge-reranker-base", help="cross-encoder")
    p.add_argument(
        "--vector-store",
        choices=["memory", "pgvector"],
        help="where dense search runs (default: GUIDESEARCH_VECTOR_STORE, else memory)",
    )
    p.set_defaults(func=cmd_eval_retrieval)

    p = sub.add_parser("ask", help="answer a question with citations (needs ANTHROPIC_API_KEY)")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval-answers", help="answer and judge the golden set (calls the API)")
    p.add_argument("--ids", nargs="+", help="only these question ids")
    p.add_argument("--retriever", default=PIPELINE_RETRIEVER, help="retriever configuration")
    p.add_argument("--workers", type=int, default=4, help="parallel API calls")
    p.add_argument(
        "--model", help="answer model (default claude-sonnet-5-5); the judge is always Opus"
    )
    p.add_argument("--rejudge", action="store_true", help="re-run only the judge on saved answers")
    p.set_defaults(func=cmd_eval_answers)

    p = sub.add_parser("serve", help="run the HTTP API (POST /ask, GET /health, docs at /docs)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("ingest", help="fetch, parse and chunk in one go")
    add_fetch_args(p)
    add_chunk_args(p)
    p.set_defaults(func=cmd_ingest)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
