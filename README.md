# GuideSearch

[![tests](https://github.com/AmaanFysal/guide-search-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/AmaanFysal/guide-search-rag/actions/workflows/tests.yml)

An evaluated RAG engine that answers questions about UK care home infection control and ventilation guidance, with citations. It searches 28 pages of official guidance from UKHSA, DHSC, HSE and CQC, answers with Claude from the top 5 passages only, and cites every statement. Each design choice was measured on a 50-question golden set.

> Not clinical advice. Answers come only from the indexed public guidance and may be out of date.

<p align="center">
  <img src="docs/images/chat-answer.png" width="720" alt="GuideSearch answering 'Where should I put a CO2 monitor in a lounge?' with numbered citations and a source card showing the quoted HSE guidance">
</p>
<p align="center"><em>An answer in the chat UI: every statement carries a citation marker that links to the quoted passage below it.</em></p>

## Results

**Retrieval** (42 answerable questions; R@k is the share of each question's evidence found in the top k):

| Chunks | Retrieval | R@5 | R@20 | MRR@10 | nDCG@10 | p50 latency |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | dense | 0.696 | 0.847 | 0.551 | 0.601 | 10 ms |
| fixed | hybrid (dense + BM25, RRF) | 0.744 | 0.887 | 0.641 | 0.669 | 11 ms |
| fixed | hybrid + headers + re-rank | 0.827 | 0.889 | 0.713 | 0.725 | 1.2 s |
| section | dense | 0.776 | 0.952 | 0.633 | 0.678 | 10 ms |
| section | hybrid (dense + BM25, RRF) | 0.810 | 0.944 | 0.665 | 0.718 | 12 ms |
| section | **hybrid + headers + re-rank** | **0.931** | **0.968** | **0.800** | **0.822** | 1.2 s |

"Headers" means the document title and section heading are indexed with each chunk; "re-rank" is a bge-reranker cross-encoder over the top 20. Section-aware chunks beat fixed 300-word windows in every configuration.

**Answers** (full pipeline, all 50 questions):

| Metric | Result |
| --- | --- |
| Out-of-scope questions declined | 8 of 8 (2 with the exact `NOT_FOUND` reply, 6 by saying the guidance does not cover it) |
| In-scope questions wrongly declined | 0 of 42 |
| Correctness against the reference answer (LLM judge) | 0.952 |
| Evidence cited (citation recall) | 0.895 |
| Claims supported by the retrieved passages (LLM judge) | 0.998; 47 of 48 answers fully supported |
| Time per question | about 6 to 8 s on a laptop: 1 to 3 s search (varied between runs on the same code), about 5 s generation |
| Cost per question | about $0.03 (Claude Opus 5.5) |

**Findings**

1. **Re-ranking pays off only together with contextual headers.** On section chunks, re-ranking the hybrid results moves R@5 from 0.810 to 0.833; adding the document title and section heading to each chunk first takes it to 0.931 and MRR@10 from 0.665 to 0.800. Many chunks do not name their own subject: a "Before you start" list on the outbreak reporting page never says "outbreak", and the cross-encoder can only match it once the title is in the text.
2. **BM25 is not what finds exact terms here.** Dense retrieval alone already finds every `exact_term` question (NDIR, FFP3, 1500ppm, 10,000 ppm). BM25 helps only in the full pipeline on section chunks (0.931 against 0.871 without it), and not on fixed chunks (0.827 against 0.851).
3. **Questions that need several documents are the remaining gap.** They reach R@5 0.597 and correctness 0.750, against 0.979 and 0.979 for single-passage lookups. The top 5 fills with chunks from the closest-matching document. A per-document cap and query decomposition raised the share of the right documents in the top 5 (0.736 to 0.903) but did not change answer correctness on the 6 such questions. The answers stay faithful in these cases: they say which part the retrieved guidance does not cover rather than filling the gap.

**How far to trust these numbers**

- The golden set has 50 questions; one question changes R@5 by about 0.024, so differences smaller than that are noise.
- The questions were drafted by an LLM and checked against the source by an LLM in two passes (28 corrected). One question (q24) has been reviewed by a person.
- Correctness and faithfulness are judged by the same model that writes the answers, which may favour its own answers. Citation recall, refusal counts and all retrieval metrics involve no judge.
- Each answer was generated once; generation is not deterministic. Latencies are from a laptop CPU.

The sections below cover the corpus, the ingestion, the golden set, every retrieval configuration tried, the answer evaluation, the chat UI, the API and pgvector. [docs/decisions.md](docs/decisions.md) explains the decisions behind the project and what did not work.

## Status

| Stage | State |
| --- | --- |
| Corpus manifest and fetch | Done |
| Parsing (gov.uk, HTML, PDF) | Done |
| Chunking (fixed, section-aware) | Done |
| Golden question set | 50 questions; checked against the source by an LLM and corrected; q24 reviewed by a person |
| Retrieval (dense, BM25, RRF fusion, cross-encoder re-ranking) and retrieval metrics | Done |
| Generation with citations | Done |
| Answer evaluation | Done: 50 questions, LLM judge (golden set LLM-checked; q24 reviewed by a person) |
| Chat UI (Streamlit) | Done |
| HTTP API (FastAPI) | Done |
| Vector store (pgvector) | Done; optional, same results as in-memory |

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
uv sync
```

```bash
uv run guidesearch ingest
```

Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`. To try it in a browser:

```bash
uv run streamlit run app/chat.py
```

`ingest` runs the three stages below. Each can also be run on its own.

| Command | Reads | Writes |
| --- | --- | --- |
| `guidesearch fetch [--refresh]` | `data/manifest.yaml` | `data/raw/<id>.{json,html,pdf}`, `data/raw/lock.json` |
| `guidesearch parse` | `data/raw/` | `data/parsed/<id>.json` |
| `guidesearch chunk [--fixed-size 300 --fixed-overlap 50 --section-max 400]` | `data/parsed/` | `data/chunks/{fixed,section}.jsonl` |
| `guidesearch golden` | `data/golden/questions.yaml`, parsed docs, chunks | Validation report only |
| `guidesearch ask "question"` | chunks, Anthropic API | Answer with numbered citations, printed |
| `guidesearch serve [--host --port]` | chunks, Anthropic API | HTTP API on port 8000 (see below) |
| `guidesearch eval-answers [--retriever ... --ids ... --workers 4 --rejudge]` | golden set, Anthropic API | `results/answers/<strategy>-<retriever>.json` |
| `guidesearch eval-retrieval [--strategy ... --retriever ... --model ... --rerank-model ... --vector-store ...]` | golden set, chunks | `results/retrieval/<strategy>-<retriever>.json` |

Raw downloads are committed so results are reproducible. `fetch` skips anything already in `lock.json` unless `--refresh` is passed. Parsed documents and chunks are rebuilt from raw and are git-ignored.

```bash
uv run pytest
```

## Corpus

28 sources, about 85,000 words, listed in [data/manifest.yaml](data/manifest.yaml). `lock.json` records each one's SHA-256, fetch time and the publisher's last-updated date.

| Group | Publisher | Sources | Format |
| --- | --- | --- | --- |
| IPC resource for adult social care (14 chapters) | UKHSA / DHSC | 14 | gov.uk HTML |
| Acute respiratory infection (ARI) guidance, outbreak management, outbreak reporting, PPE poster | UKHSA | 4 HTML, 1 PDF | gov.uk HTML, PDF |
| Safer visiting during outbreaks, understanding infection in adult social care | UKHSA | 2 | gov.uk HTML |
| Ventilation to reduce the spread of respiratory infections | UKHSA | 1 | gov.uk HTML |
| Ventilation in the workplace (6 pages) | HSE | 6 | HTML |
| IPC in care homes inspection questions | CQC | 1 | HTML |

Notes on the sources:

- The DHSC/UKHSA IPC resource was reorganised into separate chapters on 28 October 2026. The previous single-page URL now redirects. It replaces the 2013 care home IPC resource, which is still online but marked "under review" and is deliberately excluded.
- The CQC page is marked "under review" by CQC and was last updated 15 May 2025. It is included as the regulator's view of what good IPC looks like at inspection.
- The UKHSA ventilation guidance was last updated in August 2022. It is included because both the UKHSA ARI guidance and the CQC page point to it for ventilation advice.
- The HSE ventilation guidance is for workplaces in general, not care settings. Questions about ventilation during an outbreak need it combined with the UKHSA outbreak guidance.
- Only one source is a PDF. Most current UK guidance is published as HTML, so citations point to a section anchor (`url#anchor`) and use a page number (`url#page=N`) only for PDFs.

All sources are published under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Contains public sector information licensed under the Open Government Licence v3.0.

## Ingestion design

**Fetching.** gov.uk pages are fetched through the [gov.uk Content API](https://content-api.publishing.service.gov.uk/), which returns the body as clean HTML with heading anchors and the publisher's `public_updated_at` date. A page that has become a redirect fails loudly so the manifest gets updated. Other HTML pages use a CSS selector per source to pick the main content.

**Parsing.** Each document becomes one canonical `text` plus a list of `sections`. A section is a heading path (for example `["Safe management of care equipment", "Levels of decontamination", "Low risk"]`), its anchor or page, and a `[start, end)` character range into `text`.

- Paragraphs, list items and table rows become blocks separated by a blank line.
- Table rows are written with each cell labelled by its column header (`Activity: AGP | Eye/face protection: single use`), so a row still makes sense once it is cut out into a chunk. PDF tables are detected with PyMuPDF and handled the same way.
- In-page contents lists (lists made only of `#anchor` links) are dropped. Each source kind also has `drop_headings` (for example "Related content") and `drop_selectors` (gov.uk download cards, HSE "Back to top" links) in the manifest.

**Chunking.** Two strategies are built so they can be compared:

| Strategy | Rule | Chunks | Words (min / median / max) |
| --- | --- | --- | --- |
| `fixed` | 300-word window, 50-word overlap, ignores structure | 348 | 52 / 300 / 300 |
| `section` | One chunk per heading section; long sections packed by paragraph up to 400 words; heading-only sections skipped | 746 | 5 / 80 / 400 |

Every chunk is a character range into its document, and `chunk.text == doc.text[start:end]`.

**Why character ranges.** Golden-set answers are labelled as a document plus a quoted passage, resolved to a character range. A chunk counts as relevant if its range overlaps a labelled range. That keeps one set of labels valid across every chunking strategy and chunk size, which labelling by chunk ID would not.

## Golden question set

[data/golden/questions.yaml](data/golden/questions.yaml) holds 50 questions written in the voice of care home staff:

| Type | Count | Tests |
| --- | --- | --- |
| `lookup` | 24 | Paraphrased question, answer in one passage |
| `exact_term` | 7 | A specific term or number: NDIR, FFP3, 1500ppm, 10,000 ppm, SIGHT, 48 hours, 60°C |
| `table` | 5 | Answer in a table row: PPE poster, staff exclusion table, infectious periods table |
| `multi_doc` | 6 | Evidence from two or more documents, for example UKHSA outbreak guidance plus HSE ventilation |
| `unanswerable` | 8 | Not covered by the corpus; mostly near misses such as Scottish rules, air changes per hour or Legionella sampling frequency |

Each question has a short reference answer for answer scoring, and one or more pieces of evidence. Evidence is a document id plus a verbatim quote, with optional `or:` alternatives where the same fact appears elsewhere (a table row repeating a paragraph, or the same rule in two chapters). Retrieving any one location satisfies that piece of evidence.

A chunk counts as relevant to a piece of evidence when the overlap covers at least half of the quoted passage or at least half of the chunk.

`guidesearch golden` checks that every quote occurs exactly once in its document, that the type rules hold, and that every piece of evidence has at least one relevant chunk under every chunking strategy. It currently passes: each piece of evidence maps to 1 to 3 chunks.

All 50 questions were drafted by an LLM from the source text. `reviewed: true` means a person has checked the question wording, the reference answer and the evidence; an LLM check does not count, so 49 questions stay `false`. Unanswerable questions were checked by searching the corpus for the key terms.

**LLM review.** Every reference answer and quote was then checked against the source documents, in two passes, by the same model that drafted them, so this is not an independent check. Changes made:

- Three reference answers stated things the guidance does not: q15 ("keep monitoring for a further 5 days"), q32 ("sent to the lab the same day") and q24 ("a prescriber decision"). Each now says what the source says.
- q22's evidence quoted only the table row's label; it now quotes the whole row, and the sessional-use footnote it relies on. q13 gained a second quote for the half of its reference that had none. q17 gained an `or:` location ("implement control measures as soon as possible").
- 16 reference answers (q02, q04, q06, q14, q16, q18, q23, q26, q28, q34, q35, q36, q37, q38, q39, q40) were correct but went beyond their quotes. Their quotes now extend over the adjacent sentences that hold the extra facts, keeping the number of evidence pieces unchanged. For q37, q38 and q39, details in a different section were dropped from the reference instead.
- u01's note was corrected: the corpus never says "Scotland"; it links two Scottish resources and says it is for settings across England.
- A second pass checked every reference sentence against its quote and found 12 more answerable questions (q01, q04, q10, q14, q17, q20, q24, q28, q29, q33, q34, q42) whose reference used an adjacent sentence. Those quotes were extended the same way. q24 gained a note that its dosing advice is British Geriatrics Society advice from November 2017.

22 questions needed no change. The review's decision and a note on each question are recorded on a review page. q24 was also approved by a person and is the one question marked `reviewed: true`; the other 49 stay `false` until a person checks them. The second pass only extended quotes, so answers and judge scores did not change; search and citation scores were re-run. Citation recall did not change, section-chunk search scores moved by at most 0.001, and fixed-chunk scores by at most 0.012 (MRR@10).

## Retrieval

Retriever configurations are named by joining parts with `+`:

| Part | What it does |
| --- | --- |
| `bm25` | [rank-bm25](https://github.com/dorianbrown/rank_bm25) Okapi BM25 over lowercase alphanumeric tokens with Snowball stemming. Terms such as `1500ppm` and `FFP3` stay whole. |
| `dense` | [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (768 dimensions) run locally through [fastembed](https://github.com/qdrant/fastembed) (ONNX, no PyTorch). Queries get the bge retrieval prefix. Exact cosine search over an in-memory matrix; chunk embeddings are cached in `data/index/`. |
| `hybrid` | Top 50 from `bm25` and top 50 from `dense`, fused with reciprocal rank fusion (k = 60). RRF uses ranks only, so the two score scales need no calibration. |
| `+ctx` | Indexes a contextual header in front of the chunk text: the document title and the chunk's heading path, for example `Managing outbreaks in adult social care settings > What to do if an outbreak happens`. A section chunk's own heading is not repeated. The chunk text that gets cited is unchanged. |
| `+decomp` | Claude (`claude-opus-5-5`, effort `low`) splits the question into up to 4 focused search queries. If it returns one, the question is searched as is; if several, each is searched with the rest of the pipeline and the lists are interleaved round-robin, original question first. Decompositions are cached in [data/decompositions.json](data/decompositions.json), so reruns make no API calls. |
| `+capN` | At most N chunks per document before any document gets more, applied last. Held-back chunks follow in order, so only which chunks reach the top 5 changes. |
| `+rerank` | [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) cross-encoder (fastembed, ONNX) re-scores the top 20 candidates, seeing the same text that was indexed. It only reorders, so R@20 equals the configuration without it. |

**Metrics.** Scored over the 42 answerable questions; the 8 unanswerable ones are for answer-level refusal scoring. Each piece of evidence counts once, however many chunks it spans.

| Metric | Definition |
| --- | --- |
| R@5, R@20 | Share of a question's evidence pieces satisfied by at least one chunk in the top 5 or 20. 5 is what the generator sees; 20 is the candidate depth for the re-ranker. |
| MRR@10 | 1 / rank of the first chunk that satisfies any evidence piece, 0 if none in the top 10 |
| nDCG@10 | A chunk gains 1 for each evidence piece it is the first to satisfy; the ideal ranking satisfies one new piece per position |

With 42 questions, one question moving from found to not found changes R@5 by about 0.024 (less for questions with several pieces of evidence). Differences smaller than that are noise.

**Results** (`uv run guidesearch eval-retrieval`, corrected golden set; LLM-checked, q24 reviewed by a person). Latency is the median per query on a laptop CPU.

| Chunks | Retriever | R@5 | R@20 | MRR@10 | nDCG@10 | p50 latency |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | bm25 | 0.601 | 0.857 | 0.507 | 0.555 | 0.3 ms |
| fixed | dense | 0.696 | 0.847 | 0.551 | 0.601 | 10 ms |
| fixed | hybrid | 0.744 | 0.887 | 0.641 | 0.669 | 11 ms |
| fixed | bm25+ctx | 0.631 | 0.853 | 0.525 | 0.560 | 0.3 ms |
| fixed | dense+ctx | 0.744 | 0.927 | 0.565 | 0.630 | 10 ms |
| fixed | hybrid+ctx | 0.798 | 0.889 | 0.644 | 0.681 | 11 ms |
| fixed | dense+ctx+rerank | 0.851 | 0.927 | 0.713 | 0.745 | 1.20 s |
| fixed | hybrid+rerank | 0.780 | 0.887 | 0.631 | 0.675 | 1.12 s |
| fixed | hybrid+ctx+rerank | 0.827 | 0.889 | 0.713 | 0.725 | 1.20 s |
| section | bm25 | 0.655 | 0.853 | 0.563 | 0.599 | 0.7 ms |
| section | dense | 0.776 | 0.952 | 0.633 | 0.678 | 10 ms |
| section | hybrid | 0.810 | 0.944 | 0.665 | 0.718 | 12 ms |
| section | bm25+ctx | 0.685 | 0.877 | 0.564 | 0.610 | 0.7 ms |
| section | dense+ctx | 0.770 | 0.933 | 0.703 | 0.730 | 11 ms |
| section | hybrid+ctx | 0.815 | 0.968 | 0.678 | 0.727 | 11 ms |
| section | dense+ctx+rerank | 0.871 | 0.933 | 0.765 | 0.790 | 1.18 s |
| section | hybrid+rerank | 0.833 | 0.944 | 0.713 | 0.753 | 1.18 s |
| section | **hybrid+ctx+rerank** | 0.931 | 0.968 | 0.800 | 0.822 | 1.20 s |

R@5 by question type:

| Chunks | Retriever | exact_term (7) | lookup (24) | multi_doc (6) | table (5) |
| --- | --- | --- | --- | --- | --- |
| section | bm25 | 1.000 | 0.646 | 0.333 | 0.600 |
| section | dense | 1.000 | 0.750 | 0.597 | 0.800 |
| section | hybrid | 1.000 | 0.896 | 0.417 | 0.600 |
| section | hybrid+ctx | 1.000 | 0.854 | 0.458 | 0.800 |
| section | dense+ctx+rerank | 1.000 | 0.917 | 0.597 | 0.800 |
| section | hybrid+ctx+rerank | 1.000 | 0.979 | 0.597 | 1.000 |

The per-type breakdown for every configuration is printed by the command, and per-question results are written to `results/retrieval/`.

Observations:

- The best configuration is section chunks with `hybrid+ctx+rerank`: R@5 0.931 against 0.776 for plain dense, and MRR@10 0.800 against 0.633. Against `hybrid+ctx` without the re-ranker, 6 questions improve at R@5 and none get worse.
- The re-ranker accounts for most of the gain, and needs the header to do it. Without headers (`hybrid+rerank`) it adds little on section chunks and nothing on fixed chunks.
- BM25 earns its place only in combination. Alone it is the weakest retriever, and fusion without re-ranking barely moves the section-chunk numbers. With headers and re-ranking, hybrid beats dense-only on section chunks (R@5 0.931 vs 0.871) but not on fixed chunks (0.827 vs 0.851).
- Exact terms were never the problem: every configuration but one scores 1.000 on `exact_term`, including plain dense.
- Section chunks beat fixed windows in the best configuration of each (R@5 0.931 vs 0.851), mainly on lookups.
- Re-ranking 20 chunks of up to 400 words costs about 1.2 s per query on CPU, against about 10 ms without it. That is acceptable for a chat UI, but is the main latency cost to measure end to end.
- q16 (the "Before you start" list on the outbreak reporting page) is now ranked first. q13 is found at rank 4.

Still missed in the top 5 by the best configuration:

| Question | Type | Why |
| --- | --- | --- |
| q17: wait for the health protection team before acting? | lookup | Not in the top 20 at all. The answer is one sentence ("not required to wait for advice from the HPT") inside a 393-word section about risk assessment, so the section as a whole matches other outbreak-reporting chunks better. |
| q09, q14, q27, q42 | multi_doc | One query has to surface a chunk from each of 2 to 4 sources. The top 5 fills up with chunks from the most similar source. Query decomposition or a per-document cap on the top 5 are candidates to try. |

### Multi-document questions

Multi-document questions have the lowest R@5 (0.597) and answer correctness (0.750). Of their missing evidence, some ranked 6 to 20, pushed out by more chunks from the top document (q09's top 5 was all one document); the rest ranked below 20, out of the re-ranker's reach. Two fixes were tried on top of `hybrid+ctx+rerank`:

| Retriever | R@5 | R@20 | MRR@10 | multi_doc R@5 | multi_doc document-level R@5 | p50 latency |
| --- | --- | --- | --- | --- | --- | --- |
| hybrid+ctx+rerank | 0.931 | 0.968 | 0.800 | 0.597 | 0.736 | 1.20 s |
| +cap1 | 0.841 | 0.968 | 0.785 | 0.639 | 0.875 | 1.18 s |
| +cap2 | 0.937 | 0.968 | 0.802 | 0.639 | 0.819 | 1.18 s |
| +cap3 | 0.937 | 0.968 | 0.800 | 0.639 | 0.778 | 1.23 s |
| +decomp | 0.919 | 0.956 | 0.800 | 0.514 | 0.861 | 1.20 s* |
| +decomp+cap2 | 0.925 | 0.956 | 0.802 | 0.556 | 0.903 | 1.19 s* |

\* Decompositions were cached, so these latencies leave out the decomposition call. A question that is split runs the re-ranker once per query; on the 6 multi-document questions, median retrieval time rose to 2.2 s.

Document-level R@5 counts an evidence piece as found when any chunk from its document is in the top 5, whatever the passage.

- A cap of 2 per document is free and lets a second source into q09's top 5. A cap of 1 hurts single-document lookups that need two chunks.
- Claude split 9 of the 42 answerable questions. Decomposition finds more of the right documents (document-level 0.736 to 0.903 with the cap), but often a different passage from the one labelled, so passage-level R@5 drops. For example, q42 now retrieves the ARI outbreak guidance, but not the labelled paragraph. A first version that fused the lists with RRF scored worse (R@5 0.817, measured before the golden set corrections): it flattened the cross-encoder's ordering, and fusing a question with a rewording of itself moved good chunks out of the top 5.
- On answers (run before the golden set corrections, which extended quotes for q06, q14 and q42 but did not change these questions' reference answers), the 6 multi-document questions scored the same correctness with `+decomp+cap2` as without (0.750; citation recall 0.431 to 0.472). q42 went from partial to full, q06 from full to partial (it lost the "even 10 minutes an hour" passage), and the rest were unchanged. q09's answer now covers windows, vents and fresh air in all areas rather than only visiting, but still misses the portable fans advice and stays partial.

With 6 questions, none of these differences is above noise, and decomposition adds an API call and a second or more per split question. The default pipeline stays `hybrid+ctx+rerank`; both options remain available. Results are in `results/retrieval/` and `results/answers/section-hybrid+ctx+rerank+decomp+cap2-subset.json`. Telling these options apart needs more multi-document questions in the golden set.

## Answer generation

`guidesearch ask "question"` runs the best retrieval configuration (section chunks, `hybrid+ctx+rerank`), sends the top 5 chunks to Claude, and prints the answer with numbered sources. It needs `ANTHROPIC_API_KEY`, set in the environment or in a git-ignored `.env` file in the repo root.

| Setting | Value |
| --- | --- |
| Model | `claude-opus-5-5`, effort `medium` |
| Context | Top 5 chunks, each sent as a plain-text document. The document title is `document title > heading path`; the context field gives the publisher and last-updated date. |
| Citations | Claude's [Citations API](https://platform.claude.com/docs/en/build-with-claude/citations). Each citation comes back as verbatim `cited_text` plus character offsets into the chunk, mapped to the source document as `chunk.start + offset`. |
| Not found | The system prompt tells the model to reply with exactly `NOT_FOUND` when the excerpts do not answer the question. A safety refusal (`stop_reason: refusal`) also counts as not found. |
| Refusal fallback | Server-side `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`): if a safety classifier declines the request, the API re-runs it on a fallback model in the same call. `ask` reports when this happens. |

The system prompt is in [generate.py](src/guidesearch/generate.py). It limits answers to the excerpts, asks for the guidance's own terms and numbers, and asks the model to say which part of a question the excerpts do not cover.

## Chat UI

[app/chat.py](app/chat.py) is a Streamlit page over the same pipeline as `guidesearch ask`, calling the `Generator` directly (no API layer yet). Styles are in [app/style.css](app/style.css) and the theme in [.streamlit/config.toml](.streamlit/config.toml).

- The header says what the tool answers and shows the publishers it draws on (UKHSA / DHSC, HSE, CQC, with page counts). It shrinks once a question has been asked.
- An empty page offers four example questions by topic, one of them deliberately out of scope.
- Each question is shown as a heading with the answer in a card below. A badge says how many sections of guidance the answer is based on, or that the question is not covered.
- Citation markers in the answer are links to the matching source card.
- Source cards are grouped by section of the guidance: a publisher badge, the page and section name, each cited passage with its number (list items in the guidance shown on one line), and a link to that section.
- Each answer shows search and generation time, tokens and the model. The page works at phone width.

<p align="center">
  <img src="docs/images/chat-home.png" width="49%" alt="Start page with the publisher badges and four example questions by topic">
  <img src="docs/images/chat-loading.png" width="49%" alt="The question shown with a spinner while the answer is generated">
</p>
<p align="center"><em>Start page with example questions, and the loading state.</em></p>

Search models load once per server process (about 5 seconds the first time). A typical answer takes about 1 second to search and 5 to 6 seconds to generate, and costs about 3 cents.

## HTTP API

`uv run guidesearch serve` starts a FastAPI app on `http://127.0.0.1:8000`, with interactive docs at `/docs`. It builds the same pipeline as `ask` once at startup.

| Endpoint | Returns |
| --- | --- |
| `POST /ask` `{"question": "..."}` | `found`, `answer` (with `[n]` markers; empty if not found), `sources` (number, document, section path, publisher, link, verbatim passage and its character range), `retrieved` chunk ids, `model`, `timings`, `tokens` |
| `GET /health` | Retriever name, vector store, number of chunks and documents |

Questions must be 3 to 1,000 characters (422 otherwise). Anthropic errors map to 429 (rate limited), 502 (rejected key, connection or other upstream error) and 503 (no key configured). Retrieval runs under a lock because the local embedding and re-ranking models are shared; generation calls run in parallel. A typical request takes about 1 second to search and 3 to 6 seconds to generate.

The chat UI calls the pipeline directly rather than through the API.

## Vector store (pgvector)

Dense search runs in memory by default. Setting `GUIDESEARCH_VECTOR_STORE=pgvector` (or `--vector-store pgvector` on `eval-retrieval`) runs it in Postgres with pgvector instead:

```bash
docker compose up -d
```

[compose.yaml](compose.yaml) starts `pgvector/pgvector:0.8.0-pg17` on port 5433 with local-only credentials; `DATABASE_URL` overrides the connection. Embeddings are still computed (and cached) locally. When a retriever is built, it writes its embedding set to a `chunk_embeddings` table keyed by chunk strategy, model and a hash of the indexed texts, unless that set is already there. Search is an exact scan ordered by cosine distance.

Checked against the in-memory search for all 50 golden questions, on both chunk sets with and without headers: the top 50 results were identical in every case, and the full `hybrid+ctx+rerank` pipeline gave the same scores. pgvector added about 1 ms per query; most of the 11 ms for a dense query is embedding the question. No approximate index (HNSW) is used: at about 750 chunks an exact scan is fast enough, and an approximate index would make results depend on its parameters.

## Answer evaluation

`uv run guidesearch eval-answers` answers all 50 golden questions with the pipeline above, then scores each answer. `--rejudge` re-runs only the judge on saved answers; `--ids` runs a subset.

| Metric | How it is measured |
| --- | --- |
| Refusal accuracy | Share of the 8 unanswerable questions the system declines: either exactly `NOT_FOUND`, or an answer that says the guidance does not answer the question (judged). The strict `NOT_FOUND`-only figure is reported too. |
| False refusal rate | Share of the 42 answerable questions declined in the same sense |
| Correctness | Judge compares the answer with the reference answer: full = 1, partial = 0.5, none or declined = 0 |
| Citation recall | Share of a question's evidence pieces that the answer cites. Each citation is a document range, matched to evidence with the same overlap rule as retrieval. No judge involved. |
| Faithfulness | Judge splits the answer into factual claims and checks each against the 5 excerpts the generator saw (text, title, publisher, date). Share of claims supported, averaged over answers. |

The judge is `claude-opus-5-5` with structured output, the same model as the generator, so it may favour its own style of answer. Its scores are for comparing configurations; its notes were checked by hand for every flagged question below.

**Results** (section chunks, `hybrid+ctx+rerank`, corrected golden set, one sample per question):

| Metric | Score |
| --- | --- |
| Refusal accuracy | 1.000 (8 / 8); strict `NOT_FOUND` only: 0.250 (2 / 8) |
| False refusal rate | 0.000 (0 / 42) |
| Correctness | 0.952 |
| Citation recall | 0.895 |
| Faithfulness | 0.998; 47 of 48 judged answers fully faithful |
| Answers contradicting the reference | 0 |

| Type | n | Correctness | Citation recall |
| --- | --- | --- | --- |
| exact_term | 7 | 1.000 | 0.929 |
| lookup | 24 | 0.979 | 0.979 |
| multi_doc | 6 | 0.750 | 0.431 |
| table | 5 | 1.000 | 1.000 |

Median latency per question: generation 5.0 s (4 requests in parallel); retrieval 1.2 s in the first run and 3.0 s in the latest, on the same code, so retrieval timing on this laptop varies with machine load. Cost for 50 questions: about $1.47 generation and $1.16 judging (Opus 5.5 at $4 / $20 per million tokens; about 4,400 input and 600 output tokens per answer).

Observations:

- **Declining works, but rarely as `NOT_FOUND`.** Only u05 and u07 got the exact `NOT_FOUND` reply. The other six unanswerable questions were answered with a plain statement that the guidance does not cover the question, followed by related guidance (u02: no air-changes-per-hour figure, but the per-person fresh-air rates). That is arguably more useful to a reader, so refusal accuracy counts it as declining. A UI that relies on `NOT_FOUND` alone would miss it.
- **Faithfulness is high; the one unsupported claim is an addition, not a wrong fact.** u08 adds "check with your local Health Protection Team or IPC team" to a correct decline, uncited. In the previous run q01 had a similar uncited opener ("the guidance applies to any indoor space, including a lounge"); it did not recur. Every cited statement was supported.
- **Questions needing several documents are where answers fall short**, and the cause is retrieval: q09, q27 and q42 score 0.5 because the top 5 chunks miss some of the sources. The answers stick to what was retrieved rather than filling gaps; q09 and q42 say outright which part is not covered. q09 (ventilation during an outbreak) only got the visiting guidance.
- q13 is partial: the answer leaves out CQC's question on how layout and facilities have changed, which the corrected label now requires.
- Effect of the label corrections: q17's citation recall went from 0 to 1 (its new `or:` location is the passage answers cite), and q38 went from partial to full correctness once its reference no longer asked for a fact from another section.

**Judge fix.** The first run's judge saw only excerpt text. It marked claims such as "CQC's guidance says..." or dates as unsupported, because the generator had the document titles and dates and the judge did not; it was also confused by `[n]` markers numbering sources rather than excerpts. The judge now gets the same title, publisher and date per excerpt, with markers stripped. Re-judging the same answers raised faithfulness from 0.976 to 0.996 and correctness moved from 0.952 to 0.941.

## Known gaps

- 74 section chunks are under 20 words, mostly glossary entries and short sub-sections. Whether to merge small sections with their neighbours is a setting to evaluate, not assume.
- Two HSE pages contain a section called "The ventilation rate" with different wording: only the CO2 page gives the 1500ppm threshold.
- HSE pages expose no last-updated date in the page body, so `source_updated_at` for them is the HTTP `Last-Modified` header.
- Answer results are one sample per question; generation is not deterministic (u02 returned `NOT_FOUND` in one manual run and a worded decline in another).
- PyMuPDF 2.x pulls in `onnxruntime` and `pymupdf-layout` (about 100 MB) for a single PDF.

## Stack

Python, BM25 (rank-bm25), bge-base embeddings and bge-reranker via fastembed, Claude with the Citations API, an LLM judge, FastAPI, Streamlit, and optionally pgvector.

## Licence

The code is released under the [MIT Licence](LICENSE). The guidance documents in `data/raw/` are Crown copyright and published under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
