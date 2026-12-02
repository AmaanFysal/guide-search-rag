# GuideSearch

[![tests](https://github.com/AmaanFysal/guide-search-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/AmaanFysal/guide-search-rag/actions/workflows/tests.yml)

A question-answering system for UK care home infection control and ventilation guidance. It searches 28 pages of official guidance from UKHSA, DHSC, HSE and CQC, answers from the top 5 passages only, and cites every statement. Each design choice was measured on a 50-question golden set.

> Not clinical advice. Answers come only from the indexed public guidance and may be out of date.

<p align="center">
  <img src="docs/images/chat-answer.png" width="720" alt="GuideSearch answering 'Where should I put a CO2 monitor in a lounge?' with numbered citations and a source card showing the quoted HSE guidance">
</p>

[decisions.md](docs/decisions.md) explains how it was built and what did not work. The [wiki](https://github.com/AmaanFysal/guide-search-rag/wiki) has the reference detail: architecture, full results, tests and the engineering problems met.

## Results

**Retrieval** (42 answerable questions; R@k is the share of each question's evidence found in the top k):

| Chunks | Retrieval | R@5 | R@20 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| fixed | dense | 0.696 | 0.847 | 0.551 | 0.601 |
| fixed | hybrid (dense + BM25) | 0.744 | 0.887 | 0.641 | 0.669 |
| fixed | hybrid + headers + re-rank | 0.827 | 0.889 | 0.713 | 0.725 |
| section | dense | 0.776 | 0.952 | 0.633 | 0.678 |
| section | hybrid (dense + BM25) | 0.810 | 0.944 | 0.665 | 0.718 |
| section | **hybrid + headers + re-rank** | **0.931** | **0.968** | **0.800** | **0.822** |

"Headers" means the document title and section heading are indexed with each chunk; "re-rank" is a cross-encoder over the top 20. Every other configuration tried is in the [wiki](https://github.com/AmaanFysal/guide-search-rag/wiki/Retrieval) and `results/`.

**Answers** (best retrieval, all 50 questions, Claude Opus 5.5 as judge):

| Metric | Sonnet 5.5 answering (default) | Opus 5.5 answering |
| --- | --- | --- |
| Out-of-scope questions declined | 8 of 8 | 8 of 8 |
| In-scope questions wrongly declined | 0 of 42 | 0 of 42 |
| Correctness against the reference (judge) | 0.952 | 0.952 |
| Evidence cited (citation recall) | 0.911 | 0.895 |
| Claims supported by the passages (judge) | 0.996 | 0.998 |
| Generation time per question (median) | 2.9 s | 5.0 s |
| Cost per question | $0.013 | $0.029 |

Sonnet scored the same correctness as Opus on every one of the 50 questions, at under half the generation time and cost, and used the exact `NOT_FOUND` reply for 5 of the 8 out-of-scope questions against 2 for Opus. Sonnet is therefore the default answer model. Costs are for generation; judging with Opus adds about $0.02 per question.

## What it found

1. **Re-ranking pays off only with contextual headers.** Re-ranking hybrid results on section chunks moves R@5 from 0.810 to 0.833; indexing each chunk's document title and heading first takes it to 0.931. Many chunks never name their own subject: a "Before you start" list on the outbreak reporting page never says "outbreak".
2. **BM25 is not what finds exact terms here.** Dense retrieval alone finds every question that hinges on a term like FFP3, NDIR or 1500ppm. BM25 helps only as an extra source of candidates for the re-ranker.
3. **Questions that need several documents are the gap.** They reach R@5 0.597 and correctness 0.750, against 0.979 for single-passage lookups. A per-document cap and query decomposition were tried; neither clearly helped.

**Limits.** 50 questions is a small set: one question moves R@5 by about 0.024. The questions were drafted by an LLM, corrected in two LLM passes against the source, then reviewed by a person. Correctness and faithfulness are judged by Claude Opus. With Sonnet writing the answers the judging crosses models, which weakens the worry that a judge favours its own answers, and Opus judging Opus gave almost the same scores; both are still Claude models, so it is not a fully independent check. Citation recall, refusal counts and the retrieval metrics use no judge.

## How it works

Sources are fetched (gov.uk through its Content API), parsed into text with heading sections, and chunked by section. Each piece of golden evidence is a verbatim quote resolved to a character range, so the same labels score any chunking strategy. A question is searched with BM25 and dense embeddings (`bge-base-en-v1.5`), fused with reciprocal rank fusion, and the top 20 are re-ranked (`bge-reranker-base`), all on CPU. The top 5 go to Claude Sonnet 5.5 with the Citations API, whose citations map back to document ranges, so citation accuracy is checked without a judge.

## Used by

[RiskCrew](https://github.com/AmaanFysal/risk-crew-agents), project 02, calls the HTTP API below as its guidance researcher. Its weekly air quality report for a care home cites what GuideSearch returns for each recommended action, and reports the questions GuideSearch cannot answer (indoor PM2.5, humidity in bathrooms) as not covered by the guidance.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned.

```bash
uv sync
cp .env.example .env        # add ANTHROPIC_API_KEY
uv run guidesearch ingest   # build the index from the committed raw sources
```

```bash
uv run guidesearch ask "Can we use portable fans during a respiratory outbreak?"
uv run streamlit run app/chat.py   # chat UI on :8501
uv run guidesearch serve           # HTTP API on :8000, docs at /docs
```

```bash
uv run guidesearch golden          # validate the golden set
uv run guidesearch eval-retrieval  # free, runs locally
uv run guidesearch eval-answers    # calls the API, about $1.70
uv run pytest
```

Dense search runs in memory. For a corpus too large for that, `docker compose up -d` starts Postgres with pgvector and `GUIDESEARCH_VECTOR_STORE=pgvector` uses it; on this corpus it returns identical rankings.

## Layout

```
src/guidesearch/   pipeline: fetch, parse, chunk, retrieve, generate, evaluate, api, cli
app/               Streamlit chat UI
data/              source manifest, raw sources, golden set
results/           per-question results for every configuration
docs/              decisions.md, wiki source, screenshots
tests/             42 tests, no network calls
```

## Licence

Code under the [MIT Licence](LICENSE). The guidance in `data/raw/` is Crown copyright, published under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
