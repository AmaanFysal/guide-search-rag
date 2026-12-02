# Retrieval

[Home](Home.md)

## The approach: one layer at a time

Retrievers were built in layers, and each layer was measured against the one before it, on both chunk sets. A configuration is named by joining parts with `+`, so `hybrid+ctx+rerank` is hybrid search with contextual headers and re-ranking.

```mermaid
flowchart LR
    Q[Question] --> B[BM25<br/>top 50]
    Q --> D[Dense bge-base<br/>top 50]
    B --> RRF[Reciprocal rank fusion<br/>k = 60]
    D --> RRF
    RRF --> T20[Top 20]
    T20 --> RR[Cross-encoder<br/>bge-reranker-base]
    RR --> CAP{+capN?}
    CAP -->|optional| C[At most N chunks<br/>per document]
    CAP --> T5[Top 5 to the generator]
    C --> T5
```

| Part | What it does |
| --- | --- |
| `bm25` | Okapi BM25 over lowercase alphanumeric tokens with Snowball stemming. `1500ppm` and `FFP3` stay whole. |
| `dense` | `BAAI/bge-base-en-v1.5` (768 dimensions) via fastembed; queries get the bge retrieval prefix; exact cosine search. |
| `hybrid` | Top 50 from each, fused with reciprocal rank fusion. RRF uses ranks only, so BM25 and cosine scores need no calibration. |
| `+ctx` | The document title and the chunk's heading path are indexed in front of the chunk text. The cited text is unchanged. |
| `+rerank` | `BAAI/bge-reranker-base` re-scores the top 20, seeing the same text that was indexed. It only reorders, so R@20 is unchanged. |
| `+capN` | At most N chunks per document before any document gets more. |
| `+decomp` | Claude Haiku splits a multi-part question into focused searches; results are taken from each list in turn. Cached in `data/decompositions.json`. |

## Metrics

Scored over the 42 answerable questions. Each piece of evidence counts once, however many chunks it spans.

| Metric | Definition | Why this definition |
| --- | --- | --- |
| R@5 | Share of evidence pieces with at least one relevant chunk in the top 5 | The generator sees 5 chunks |
| R@20 | Same, top 20 | The re-ranker sees 20 candidates, so this caps what re-ranking can do |
| MRR@10 | 1 / rank of the first chunk relevant to any evidence piece | How soon the first useful chunk appears |
| nDCG@10 | A chunk gains 1 for each evidence piece it is the first to satisfy | Plain nDCG would reward the same fact twice when it spans two overlapping chunks |

With 42 questions, one question moving from found to not found changes R@5 by about 0.024. Smaller differences are noise.

## Results

All configurations (`uv run guidesearch eval-retrieval`):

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

R@5 by question type, section chunks:

| Retriever | exact_term (7) | lookup (24) | multi_doc (6) | table (5) |
| --- | --- | --- | --- | --- |
| bm25 | 1.000 | 0.646 | 0.333 | 0.600 |
| dense | 1.000 | 0.750 | 0.597 | 0.800 |
| hybrid | 1.000 | 0.896 | 0.417 | 0.600 |
| hybrid+ctx | 1.000 | 0.854 | 0.458 | 0.800 |
| dense+ctx+rerank | 1.000 | 0.917 | 0.597 | 0.800 |
| hybrid+ctx+rerank | 1.000 | 0.979 | 0.597 | 1.000 |

## How the experiments went

### 1. Baseline: dense against BM25

Dense beat BM25 overall, and section chunks beat fixed windows. The surprise was exact terms: dense retrieval alone found all seven `exact_term` questions (FFP3, NDIR, 1500ppm and so on). The usual reason given for adding BM25 did not apply here.

### 2. Two questions missed by everything

q13 and q16 were not in the top 20 for any configuration. Reading the chunks explained both:

- **q16** asks what details are needed to report an outbreak. Its answer is a "Before you start" list on the outbreak reporting page. The list never uses the words "report" or "outbreak"; only the page title does. Neither retriever could connect them.
- **q13** asks what CQC expects about ventilation. The answer is one line inside a 381-word checklist section, so the section as a whole matches other questions better.

Both point to the same cause: chunks that do not state their own subject. That led directly to the next experiment.

### 3. Contextual headers

Indexing the title and heading path with each chunk helped fixed chunks clearly (a fixed window often starts mid-section). On section chunks it improved ranking order (MRR) but not recall on its own, and it hurt some table rows: rows from one table now shared the same header and crowded each other out. q13 moved into the top 20.

### 4. Hybrid fusion and re-ranking

Re-ranking was where headers paid off. Without headers the re-ranker added little; with them, section-chunk R@5 rose to 0.931, MRR to 0.800, and q16 moved to rank 1. Compared with `hybrid+ctx`, 6 questions improved at R@5 and none got worse. The cost is latency: re-ranking 20 chunks of up to 400 words takes about 1.2 seconds on a laptop CPU, against about 10 ms without it.

### 5. Multi-document questions: two fixes, neither clearly worked

These questions stayed weak (R@5 0.597). Looking at where their evidence ranked showed two groups: some ranked 6th to 20th, pushed out by more chunks from the top document (q09's top 5 was all one document); the rest ranked below 20, out of the re-ranker's reach.

| Section chunks | R@5 | R@20 | multi_doc R@5 | multi_doc document-level R@5 |
| --- | --- | --- | --- | --- |
| hybrid+ctx+rerank | 0.931 | 0.968 | 0.597 | 0.736 |
| +cap1 | 0.841 | 0.968 | 0.639 | 0.875 |
| +cap2 | 0.937 | 0.968 | 0.639 | 0.819 |
| +cap3 | 0.937 | 0.968 | 0.639 | 0.778 |
| +decomp | 0.907 | 0.956 | 0.597 | 0.819 |
| +decomp+cap2 | 0.913 | 0.956 | 0.639 | 0.903 |

Document-level R@5 counts evidence as found when any chunk from its document is in the top 5.

A per-document cap of 2 let a second source into q09's top 5. A cap of 1 hurt single-document lookups that need two chunks from the same page.

Query decomposition took three attempts. The first version, with Opus writing the sub-queries, fused the results of the original question and every sub-query with RRF. R@5 fell from 0.919 to 0.817. Per-question diffs showed that most questions came back as a single reworded query, so fusing a question with a near copy of itself reshuffled good results, and RRF flattened the re-ranker's ordering. The second version only decomposes when there are several queries and takes results from each list in turn.

Moving the sub-query step to Claude Haiku exposed a prompt problem: with the same instructions, Haiku split 40 of 42 questions, writing rephrasings rather than separate parts. Stating firmly that most questions are about one thing, with one short example of each case (neither taken from the golden set), brought it down to 3 questions, all genuinely two-part: q05, q20 and q42. The table shows this final version.

Even so, decomposition did not help multi-document retrieval beyond what the cap alone does, and splitting q05 lost its evidence. On the six multi-document questions' answers, `+decomp+cap2` scored 0.833 correctness against 0.750, a single question (q42, one of the three it splits, moved from partial to full). Both options stay available but out of the default pipeline: six questions are too few to separate them.

## Findings

1. Section-aware chunks beat fixed windows in every configuration.
2. Contextual headers are what make re-ranking worthwhile.
3. BM25 is not needed for exact terms here; it helps as an extra source of candidates, only on section chunks.
4. Questions needing several documents are the remaining gap.
