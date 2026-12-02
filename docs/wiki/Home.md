# GuideSearch wiki

GuideSearch answers questions about infection prevention and control and ventilation in UK care homes. It searches 28 pages of official guidance from UKHSA, DHSC, HSE and CQC, answers from the top 5 passages only, and cites every statement.

This wiki is the reference material: how each part works, the full results, and the engineering problems met along the way. The [README](../../README.md) has the summary, and [decisions.md](../decisions.md) tells the story of the main decisions.

## Pages

- [Architecture](Architecture.md): how a question flows through the system, modules, commands and data files
- [Corpus and ingestion](Corpus-and-ingestion.md): sources, fetching, parsing and chunking
- [Golden set](Golden-set.md): the 50 evaluation questions and how their answers are labelled
- [Retrieval](Retrieval.md): every retriever tried and the full results
- [Generation](Generation.md): cited answers and how the model declines
- [Evaluation](Evaluation.md): answer metrics, the LLM judge and model comparison
- [Interfaces](Interfaces.md): chat UI, HTTP API and pgvector
- [Testing](Testing.md): the test suite and how changes were checked
- [Engineering problems](Issues-log.md): the problems worth knowing about, and how each was diagnosed
- [Results and limits](Results-and-limits.md): final numbers and how far they can be trusted

## In short

The best configuration uses section-aware chunks, BM25 and dense search fused together, the document title and heading indexed with each chunk, and a cross-encoder re-ranker. It finds 93% of the needed evidence in its top 5. Answers decline all 8 out-of-scope questions and almost never say anything their sources do not. Questions that need several documents remain the weak spot.
