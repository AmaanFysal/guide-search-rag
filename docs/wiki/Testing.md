# Testing

[Home](Home.md)

## Unit tests

42 tests, run with `uv run pytest` and on every push by [GitHub Actions](../../.github/workflows/tests.yml) together with `ruff`. None of them call the Anthropic API or download models.

| File | Tests | Covers |
| --- | --- | --- |
| `test_ingest.py` | 10 | HTML parsing, heading sections, table labelling, page furniture removal, both chunking strategies, manifest validation |
| `test_golden.py` | 7 | Quote matching, missing and duplicate quotes, the relevance rule, alternatives, type rules, the repository's golden set |
| `test_retrieval.py` | 13 | The three metrics, the tokenizer, BM25, contextual headers, RRF, re-ranking, the per-document cap, decomposition |
| `test_generate.py` | 3 | Request shape, mapping citations to document ranges, `NOT_FOUND` handling |
| `test_answer_eval.py` | 3 | Citation recall, summary scoring, re-judging saved answers |
| `test_api.py` | 5 | `/ask`, `/health`, validation and error mapping |
| `test_vectorstore.py` | 1 | Sync and cosine search in Postgres |

Generation and the API are tested with fakes that mimic the shape of the Anthropic response (content blocks with citations and usage), and a fake generator for the API. That covers the parts most likely to break, such as turning citation offsets into document ranges and numbering sources, without cost or flaky network calls.

Two tests skip themselves when their dependency is missing: the check that the real golden set resolves needs parsed documents, and the Postgres test needs the database running. CI has neither, so both skip there.

One test was wrong rather than the code. A BM25 test with only two documents failed because, in such a tiny corpus, a word that appears in one of the two documents gets an inverse document frequency of about zero. Adding three filler documents made the corpus realistic and the test passed without any code change.

## Checking changes beyond unit tests

**The golden set validator** (`guidesearch golden`) tests the labels rather than the code, and was run after every change to the golden set, parsing or chunking.

**Retrieval changes** were judged by re-running `eval-retrieval` and diffing per-question results between two configurations, not by comparing averages. Most of what is known about why a change helped or hurt came from these diffs: which questions moved, and then reading the chunks involved.

**Changes that should not alter results** were tested for exactly that. pgvector rankings were compared item by item with in-memory rankings, and after golden quotes were extended, citation recall was recomputed from saved answers to confirm it was unchanged.

**End to end**, the CLI, the API and the chat UI were run against real questions, including an out-of-scope one and a multi-document one, and the UI was checked at desktop and phone width.
