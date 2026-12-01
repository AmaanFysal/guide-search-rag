"""Answer generation with citations.

The top retrieved chunks are sent to Claude as plain-text documents with the Citations API
enabled. Each cited passage comes back as `cited_text` plus character offsets into the
chunk, which map onto the source document as chunk.start + offset. So every citation is
verbatim source text, and can be checked against the golden evidence ranges.

When the documents do not answer the question, the model replies with NOT_FOUND only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from guidesearch.models import Chunk, Document
from guidesearch.retrieve import Retriever

MODEL = "claude-opus-5-5"
EFFORT = "medium"
TOP_K = 5
NOT_FOUND = "NOT_FOUND"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = f"""\
You answer questions from staff working in UK adult social care, such as care home \
managers and nurses, about infection prevention and control and ventilation.

You are given excerpts from official guidance published by UKHSA, DHSC, HSE and CQC. \
Answer only from these excerpts, and cite the passage that supports each statement. \
Do not add facts from your own knowledge, even when you are confident they are correct: \
a reader must be able to check every statement against the cited guidance.

Write a short, direct answer in plain English, as a few sentences or a short list. \
Keep the guidance's own terms and numbers exactly as written.

If the excerpts answer only part of the question, answer that part and say plainly \
which part the guidance provided does not cover.

If the excerpts do not answer the question at all, reply with exactly {NOT_FOUND} and \
nothing else."""


@dataclass
class Citation:
    chunk_id: str
    doc_id: str
    title: str
    url: str
    cited_text: str
    start: int  # range in the source document text
    end: int


@dataclass
class Answer:
    question: str
    text: str  # answer with [n] markers that refer to `sources`
    found: bool
    citations: list[Citation]
    sources: list[Citation]  # unique cited passages, numbered from 1 in `text`
    retrieved: list[str]  # chunk ids sent to the model, best first
    model: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    retrieval_ms: float
    generation_ms: float
    fallback_models: list[str] = field(default_factory=list)


def excerpt_title(chunk: Chunk, doc: Document) -> str:
    heading = " > ".join(chunk.heading_path)
    return f"{doc.title} > {heading}" if heading else doc.title


def excerpt_context(doc: Document) -> str:
    updated = (doc.source_updated_at or "unknown")[:10]
    return f"Publisher: {doc.publisher}. Last updated: {updated}."


def _document_block(chunk: Chunk, doc: Document) -> dict:
    return {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": chunk.text},
        "title": excerpt_title(chunk, doc),
        "context": excerpt_context(doc),
        "citations": {"enabled": True},
    }


def build_request(question: str, chunks: list[Chunk], docs: dict[str, Document]) -> dict:
    content = [_document_block(c, docs[c.doc_id]) for c in chunks]
    content.append({"type": "text", "text": question})
    return {
        "model": MODEL,
        "max_tokens": 16000,
        "system": SYSTEM_PROMPT,
        "output_config": {"effort": EFFORT},
        "messages": [{"role": "user", "content": content}],
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",  # on a safety-classifier refusal, retry on a fallback model
    }


def parse_response(
    question: str, response, chunks: list[Chunk], docs: dict[str, Document]
) -> tuple[str, bool, list[Citation], list[Citation]]:
    """Rebuild the answer text with [n] markers and resolve citations to document ranges."""
    parts: list[str] = []
    citations: list[Citation] = []
    sources: list[Citation] = []
    numbers: dict[tuple[str, int, int], int] = {}
    for block in response.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        markers = []
        for cit in getattr(block, "citations", None) or []:
            if cit.type != "char_location":
                continue
            chunk = chunks[cit.document_index]
            doc = docs[chunk.doc_id]
            c = Citation(
                chunk_id=chunk.id,
                doc_id=doc.id,
                title=doc.title,
                url=doc.citation_url(chunk),
                cited_text=cit.cited_text,
                start=chunk.start + cit.start_char_index,
                end=chunk.start + cit.end_char_index,
            )
            citations.append(c)
            key = (c.doc_id, c.start, c.end)
            if key not in numbers:
                numbers[key] = len(sources) + 1
                sources.append(c)
            if f"[{numbers[key]}]" not in markers:
                markers.append(f"[{numbers[key]}]")
        if markers:
            parts.append("".join(markers))
    text = "".join(parts).strip()
    found = text != NOT_FOUND and response.stop_reason != "refusal"
    return text, found, citations, sources


class Generator:
    def __init__(
        self,
        retriever: Retriever,
        chunks: list[Chunk],
        docs: dict[str, Document],
        client=None,
        top_k: int = TOP_K,
    ):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.retriever = retriever
        self.by_id = {c.id: c for c in chunks}
        self.docs = docs
        self.top_k = top_k

    def answer(self, question: str) -> Answer:
        t0 = time.perf_counter()
        ids = self.retriever.search(question, self.top_k)
        return self.generate(question, ids, retrieval_ms=(time.perf_counter() - t0) * 1000)

    def generate(self, question: str, ids: list[str], retrieval_ms: float = 0.0) -> Answer:
        """Generation only, from already-retrieved chunk ids. Safe to call from threads."""
        chunks = [self.by_id[cid] for cid in ids]
        t0 = time.perf_counter()
        response = self.client.beta.messages.create(**build_request(question, chunks, self.docs))
        generation_ms = (time.perf_counter() - t0) * 1000
        text, found, citations, sources = parse_response(question, response, chunks, self.docs)
        fallbacks = [
            b.to.model for b in response.content if b.type == "fallback"
        ]  # models that took over after a decline
        return Answer(
            question=question,
            text=text,
            found=found,
            citations=citations,
            sources=sources,
            retrieved=ids,
            model=response.model,
            stop_reason=response.stop_reason,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            fallback_models=fallbacks,
        )
