# Architecture

[Home](Home.md)

## Overview

```mermaid
flowchart TB
    subgraph Offline["Offline: build the index"]
        M[data/manifest.yaml<br/>28 sources] --> F[fetch.py]
        F --> R[(data/raw<br/>+ lock.json)]
        R --> P[parse.py<br/>text + heading sections]
        P --> C[chunk.py<br/>fixed, section]
        C --> CH[(data/chunks)]
    end

    subgraph Online["Online: answer a question"]
        Q[Question] --> RET[retrieve.py<br/>BM25 + dense, RRF, re-rank]
        CH --> RET
        PG[(pgvector, optional)] -.-> RET
        RET --> GEN[generate.py<br/>Claude + Citations API]
        GEN --> ANS[Answer with citations]
    end

    ANS --> UI[app/chat.py]
    ANS --> API[api.py]
    GOLD[(golden set)] --> EVAL[evaluate.py, answer_eval.py]
    RET --> EVAL
    ANS --> EVAL
```

## One question, end to end

```mermaid
sequenceDiagram
    participant U as User
    participant P as Pipeline
    participant RR as Re-ranker
    participant CL as Claude

    U->>P: "Where should I put a CO2 monitor?"
    Note over P: BM25 top 50 and dense top 50,<br/>fused with RRF, keep 20
    P->>RR: score the 20 (question, chunk) pairs
    RR-->>P: re-ordered list
    P->>CL: system prompt + top 5 chunks as documents + question
    CL-->>P: text with citations (quoted text + offsets)
    Note over P: chunk.start + offset = range in the source document
    P-->>U: answer with [n] markers and source cards
```

Search uses the document title and section heading as well as the chunk text, so a chunk that never names its own subject can still be found. Citations come back from the API as exact source text with character offsets. Adding the chunk's start position gives a range in the original document, which is the same form the golden labels use, so citation accuracy can be checked without a judge.

## Modules

| Module | Responsibility |
| --- | --- |
| `models.py` | `Source`, `Section`, `Document` and `Chunk` dataclasses |
| `manifest.py` | Load and validate the source manifest |
| `fetch.py` | Download sources; record hashes and dates in `lock.json`; fail on redirects |
| `parse.py` | HTML and PDF to canonical text plus heading sections |
| `chunk.py` | Fixed-window and section-aware chunking |
| `golden.py` | Load the golden set, resolve quotes to ranges, decide chunk relevance |
| `metrics.py` | Recall@k, MRR@k and nDCG@k |
| `retrieve.py` | BM25, dense, hybrid, re-ranker, per-document cap, and the builder that combines them |
| `decompose.py` | Optional query decomposition with Claude Haiku |
| `vectorstore.py` | Optional pgvector store |
| `evaluate.py` | Score a retriever on the golden set |
| `generate.py` | Build the Claude request and map citations to document ranges |
| `answer_eval.py` | Answer metrics and the LLM judge |
| `api.py` | FastAPI app |
| `cli.py` | The `guidesearch` command |

## Commands

| Command | What it does |
| --- | --- |
| `guidesearch ingest` | Fetch, parse and chunk (also available separately as `fetch`, `parse`, `chunk`) |
| `guidesearch golden` | Validate the golden set against the chunks |
| `guidesearch eval-retrieval` | Score retriever configurations; write `results/retrieval/` |
| `guidesearch ask "..."` | Answer one question |
| `guidesearch eval-answers [--model ...] [--rejudge]` | Answer and judge all 50 questions; write `results/answers/` |
| `guidesearch serve` | Run the HTTP API |
| `streamlit run app/chat.py` | Run the chat UI |

## Data

Raw downloads, the manifest, the golden set and all results are committed, so the evaluation can be reproduced exactly. Parsed documents, chunks, the embedding cache and downloaded models are rebuilt locally and ignored by git.

## Technology choices

Embeddings (`bge-base-en-v1.5`) and the re-ranker (`bge-reranker-base`) run through fastembed on ONNX, so everything runs on a laptop CPU without PyTorch. BM25 is rank-bm25 with Snowball stemming. Answers use Claude with the Citations API because its citations map directly onto the golden labels. Search runs in memory by default; at about 750 chunks an exact dot product takes under a millisecond. pgvector is there for when the corpus outgrows memory.
