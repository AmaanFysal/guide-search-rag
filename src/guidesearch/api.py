"""HTTP API over the answer pipeline.

    uv run guidesearch serve            # http://127.0.0.1:8000, docs at /docs

POST /ask   {"question": "..."}  ->  answer, citations, timings and token counts
GET  /health                     ->  what is loaded

The generator (search models, chunk index, Anthropic client) is built once at startup.
Retrieval runs under a lock, because the local embedding and re-ranking models are shared;
generation calls to the Anthropic API run in parallel.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

import anthropic
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from guidesearch.generate import Answer, Generator


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3, max_length=1000, examples=["Can we use fans in an outbreak?"]
    )


class Source(BaseModel):
    number: int = Field(description="The [n] marker used in the answer text")
    doc_id: str
    title: str
    section: str = Field(description="Heading path of the cited section, outermost first")
    publisher: str
    url: str = Field(description="Link to the section (#anchor) or PDF page (#page=N)")
    cited_text: str = Field(description="Verbatim passage from the source")
    start: int = Field(description="Start of the passage in the parsed document text")
    end: int


class Timings(BaseModel):
    retrieval_ms: float
    generation_ms: float


class Tokens(BaseModel):
    input: int
    output: int


class AskResponse(BaseModel):
    question: str
    found: bool = Field(description="False when the guidance does not answer the question")
    answer: str = Field(description="Answer text with [n] citation markers; empty if not found")
    sources: list[Source]
    retrieved: list[str] = Field(description="Chunk ids sent to the model, best first")
    model: str
    fallback_models: list[str]
    timings: Timings
    tokens: Tokens


class Health(BaseModel):
    status: str
    retriever: str
    vector_store: str
    chunks: int
    documents: int


def to_response(gen: Generator, ans: Answer) -> AskResponse:
    sources = []
    for n, src in enumerate(ans.sources, start=1):
        chunk = gen.by_id.get(src.chunk_id)
        doc = gen.docs.get(src.doc_id)
        sources.append(
            Source(
                number=n,
                doc_id=src.doc_id,
                title=src.title,
                section=" > ".join(chunk.heading_path) if chunk else "",
                publisher=doc.publisher if doc else "",
                url=src.url,
                cited_text=src.cited_text,
                start=src.start,
                end=src.end,
            )
        )
    return AskResponse(
        question=ans.question,
        found=ans.found,
        answer=ans.text if ans.found else "",
        sources=sources,
        retrieved=ans.retrieved,
        model=ans.model,
        fallback_models=ans.fallback_models,
        timings=Timings(retrieval_ms=ans.retrieval_ms, generation_ms=ans.generation_ms),
        tokens=Tokens(input=ans.input_tokens, output=ans.output_tokens),
    )


def _store_name(retriever) -> str:
    """Find a dense retriever inside the (possibly wrapped) retriever and name its store."""
    seen, todo = set(), [retriever]
    while todo:
        r = todo.pop()
        if id(r) in seen:
            continue
        seen.add(id(r))
        if hasattr(r, "store"):
            return "pgvector" if r.store is not None else "memory"
        todo += [getattr(r, "base", None), *getattr(r, "retrievers", [])]
        todo = [x for x in todo if x is not None]
    return "none"


def create_app(generator_factory: Callable[[], Generator] | None = None) -> FastAPI:
    if generator_factory is None:
        from guidesearch.cli import build_generator

        generator_factory = build_generator

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.generator = generator_factory()
        app.state.retrieval_lock = threading.Lock()
        yield

    app = FastAPI(
        title="GuideSearch",
        summary="Cited answers from UK care home infection control and ventilation guidance",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> Health:
        gen: Generator = request.app.state.generator
        return Health(
            status="ok",
            retriever=gen.retriever.name,
            vector_store=_store_name(gen.retriever),
            chunks=len(gen.by_id),
            documents=len(gen.docs),
        )

    # A plain `def` endpoint: FastAPI runs it in a worker thread, so slow calls to the
    # Anthropic API do not block other requests.
    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> AskResponse:
        gen: Generator = request.app.state.generator
        question = body.question.strip()
        t0 = time.perf_counter()
        with request.app.state.retrieval_lock:
            ids = gen.retriever.search(question, gen.top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        try:
            ans = gen.generate(question, ids, retrieval_ms)
        except anthropic.AuthenticationError as exc:
            raise HTTPException(502, "The Anthropic API rejected the API key.") from exc
        except anthropic.RateLimitError as exc:
            raise HTTPException(
                429, "Rate limited by the Anthropic API. Try again shortly."
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise HTTPException(502, "Could not reach the Anthropic API.") from exc
        except anthropic.APIStatusError as exc:
            raise HTTPException(502, f"Anthropic API error {exc.status_code}.") from exc
        except TypeError as exc:
            if "authentication" not in str(exc):
                raise
            raise HTTPException(503, "No Anthropic API key configured on the server.") from exc
        return to_response(gen, ans)

    return app


def __getattr__(name: str):
    # `uvicorn guidesearch.api:app` builds the app on first access, not at import time,
    # so importing this module (for tests) does not load the search models.
    if name == "app":
        return create_app()
    raise AttributeError(name)
