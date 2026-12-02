# Results and limits

[Home](Home.md)

## Final pipeline

Section-aware chunks; BM25 and dense search fused with reciprocal rank fusion; the document title and heading indexed with each chunk; a cross-encoder re-ranking the top 20; Claude Sonnet 5.5 with the Citations API answering from the top 5.

| Chunks | Retrieval | R@5 | R@20 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| fixed | dense | 0.696 | 0.847 | 0.551 | 0.601 |
| fixed | hybrid | 0.744 | 0.887 | 0.641 | 0.669 |
| fixed | hybrid + headers + re-rank | 0.827 | 0.889 | 0.713 | 0.725 |
| section | dense | 0.776 | 0.952 | 0.633 | 0.678 |
| section | hybrid | 0.810 | 0.944 | 0.665 | 0.718 |
| section | **hybrid + headers + re-rank** | **0.931** | **0.968** | **0.800** | **0.822** |

With that retrieval, answers declined all 8 out-of-scope questions, wrongly declined none of the 42 answerable ones, and scored 0.952 for correctness with either Opus 5.5 or Sonnet 5.5 answering. Sonnet did it in 2.9 seconds instead of 5.0 at under half the cost. A question takes about 6 to 8 seconds end to end on a laptop, most of it generation.

## What the results support

The large effects are solid: section chunks beat fixed windows, and contextual headers plus re-ranking beat every other configuration by a wide margin. Answers stay within their sources and decline questions the guidance does not cover.

Questions that need several documents are clearly weaker, at R@5 0.597 and correctness 0.750, but there are only six of them. Whether a per-document cap or query decomposition helps those questions is not settled by this set.

## Limits

- 50 questions: one question moves R@5 by about 0.024, so small differences are noise.
- The questions were drafted by an LLM, corrected in two LLM passes against the source, then reviewed by a person.
- The judge is Opus. Judging Sonnet's answers is a check across models, and Opus judging its own answers scored almost the same, but both are Claude models. Citation recall, refusal counts and retrieval metrics do not use a judge.
- Each answer was generated once.
- Laptop CPU timings varied between runs: search took 1.2 to 3.0 seconds per question on the same code.
- The guidance changes. Each raw file's fetch date and publisher date are recorded in `data/raw/lock.json`.
