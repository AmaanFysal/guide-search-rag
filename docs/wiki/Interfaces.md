# Interfaces

[Home](Home.md)

## Chat UI

```bash
uv run streamlit run app/chat.py
```

<p align="center"><img src="../images/chat-answer.png" width="640" alt="An answer with citation markers and a source card"></p>

The page calls the pipeline directly. Each answer sits in a card with a badge saying how many sections of guidance it is based on, or that the question is not covered. Citation markers link to source cards grouped by section of the guidance, each with a publisher badge, the cited passages and a link to the section. Search and generation time are shown under each answer.

Most of the UI work was layout. One bug took real diagnosis: while an answer was loading, the previous screen's example questions stayed on the page, greyed out, under the spinner. Streamlit only removes leftover elements when a script run completes, and the slow call happened before the run finished. Moving the call to the end of the script did not help, and neither did a two-pass draw with `st.rerun()`, because `st.rerun()` aborts the run before the cleanup happens. The real cause was positional: the answer area was taking over the slot where the example grid had been, and inherited its children. Giving the example grid its own permanent `st.empty()` slot, emptied once a conversation starts, fixed it.

Two smaller fixes: passages quoted from bulleted lists rendered as Markdown lists with large gaps, so each passage is now flattened to one line ("windows · doors · air supply openings"); and sources are grouped by section, because one page often supplies several citations.

## HTTP API

```bash
uv run guidesearch serve   # http://127.0.0.1:8000, docs at /docs
```

`POST /ask` with `{"question": "..."}` returns the answer with `[n]` markers, the sources (document, section path, publisher, link, verbatim passage and its character range), the chunk ids that were retrieved, timings and token counts. `GET /health` reports the retriever, vector store and index size.

Questions must be 3 to 1,000 characters (422 otherwise). Anthropic errors map to 429 for rate limiting, 503 when no API key is configured and 502 for anything else upstream. One detail: the Anthropic SDK raises a `TypeError`, not an authentication error, when it finds no credentials at all, so that case is caught explicitly.

Retrieval runs under a lock because the local embedding and re-ranking models are shared; generation calls run in parallel.

[RiskCrew](https://github.com/AmaanFysal/risk-crew-agents) is the first client: it sends up to four questions per report to `/ask` and treats `found: false` as an answer to report, not an error. During RiskCrew's evals the Anthropic credit behind the shared key ran out, and from then on `/ask` returned 502, which RiskCrew declared as missing guidance.

## pgvector

```bash
docker compose up -d
GUIDESEARCH_VECTOR_STORE=pgvector uv run guidesearch serve
```

In-memory search is plenty at 750 chunks, but it stops working once the corpus outgrows memory or several app instances need to share one index. pgvector is that path, kept optional. Embeddings are still computed and cached locally; each retriever writes its set into a `chunk_embeddings` table keyed by chunk strategy, model and a hash of the indexed texts, and searches with an exact cosine-distance scan.

Before trusting it, the pgvector rankings were compared with the in-memory ones: for all 50 golden questions, on both chunk sets with and without headers, the top 50 matched exactly, and the full pipeline gave the same scores. It adds about 1 ms per query.
