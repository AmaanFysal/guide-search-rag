# Evaluation

[Home](Home.md)

There are two evaluations. Retrieval is scored locally for free against the golden evidence ranges (see [Retrieval](Retrieval.md)). Answers are scored by calling the API: some metrics are deterministic, and two use an LLM judge.

```mermaid
flowchart LR
    G[(golden set)] --> A[generate answer<br/>with citations]
    A --> D[deterministic:<br/>NOT_FOUND count,<br/>citation recall]
    A --> J[LLM judge:<br/>faithfulness, correctness,<br/>declines]
```

## Answer metrics

**Refusal accuracy** is the share of the 8 out-of-scope questions the system declines, either with the exact `NOT_FOUND` reply or by saying the guidance does not cover the question. The strict figure, `NOT_FOUND` only, is reported alongside. **False refusal rate** is the same measure on the 42 answerable questions.

**Citation recall** is the share of a question's evidence pieces that the answer cites. Citations come back as document ranges, so they are matched to the golden evidence with the same overlap rule used for retrieval, with no judge involved.

**Faithfulness** and **correctness** use Claude Opus 5.5 as a judge with structured output. For faithfulness it splits the answer into factual claims and checks each against the five passages the generator saw. For correctness it compares the answer with the reference answer: full, partial or none.

## Results

Best retrieval configuration, all 50 questions, Opus judging:

| | Opus 5.5 answering | Sonnet 5.5 answering (default) |
| --- | --- | --- |
| Refusal accuracy | 8 of 8 (2 exact `NOT_FOUND`) | 8 of 8 (5 exact `NOT_FOUND`) |
| False refusals | 0 of 42 | 0 of 42 |
| Correctness | 0.952 | 0.952 |
| Citation recall | 0.895 | 0.911 |
| Faithfulness | 0.998 | 0.996 |
| Generation time (median) | 5.0 s | 2.9 s |
| Generation cost per question | $0.029 | $0.013 |

By question type the two models were identical on correctness: 1.000 for exact-term and table questions, 0.979 for lookups and 0.750 for multi-document questions. The multi-document questions are also where citation recall drops, to about 0.45, because retrieval often misses one of the sources.

A full run costs about $1.70 with Sonnet answering and $2.60 with Opus; judging is about $1.05 to $1.16 of that. Retrieval for the run happens one question at a time because the local models are shared, and generation and judging run four requests in parallel, so 50 questions take about three minutes.

## Bugs in the evaluation itself

**The judge saw less than the generator.** The first run reported faithfulness of 0.976, and reading the flagged claims showed why. Most were attributions such as "CQC's guidance says..." or dates. The generator had each excerpt's title, publisher and date; the judge had only the text, so it could not verify them. It also read the answer's citation markers, which number sources, as if they numbered excerpts. The judge now gets the same context with markers removed, and `--rejudge` re-scores saved answers without regenerating them. The same answers then scored 0.996.

**The refusal metric did not fit the behaviour.** The model mostly declines in words rather than with `NOT_FOUND`, so a strict count said it failed six out-of-scope questions it had in fact declined. The judge now reports whether an answer declines, and both figures are kept.

**Double rounding.** Summaries were stored at four decimal places and displayed at three, which rounded 11 figures the wrong way: section hybrid R@5 is 34/42 = 0.80952..., stored as 0.8095 and shown as 0.809. A script comparing every stored summary with the mean of its per-question scores found the rest. Summaries are now stored at full precision and the tables are generated from them.

## Limits

Fifty questions means one question moves R@5 by about 0.024. The judge is always Opus. With Sonnet answering that is a check across models, and Opus judging its own answers gave almost the same scores, so self-preference does not appear to move the results much; both are Claude models, though, so it is not a fully independent check. Citation recall, refusal counts and every retrieval metric use no judge. Each answer was generated once, and generation is not deterministic.
