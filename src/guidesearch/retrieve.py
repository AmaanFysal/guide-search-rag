"""Retrievers. Each returns chunk ids ranked best first.

bm25     sparse keyword search
dense    embedding cosine search
hybrid   bm25 and dense fused with reciprocal rank fusion (RRF)
+rerank  any of the above, with its top candidates re-scored by a cross-encoder
+decomp  question split into focused sub-queries by Claude, each searched, results taken
         from each list in turn (see decompose.py)
+capN    at most N chunks per document in the top results, so one document cannot
         crowd out the others (applied last)

A configuration is named by joining parts with "+", for example "hybrid+ctx+rerank".

What gets indexed is either the plain chunk text, or the chunk text with a contextual
header in front: the document title and the chunk's heading path. The header gives a
chunk the context its own words leave out, for example a "Before you start" list that
never says what it is for. The header is only indexed; chunk.text is unchanged.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from py_rust_stemmers import SnowballStemmer
from rank_bm25 import BM25Okapi

from guidesearch.models import Chunk

DEFAULT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"
RRF_K = 60  # standard constant from Cormack et al. (2009)
FUSION_DEPTH = 50  # candidates taken from each retriever before fusion
RERANK_CANDIDATES = 20  # candidates the cross-encoder re-scores
# bge v1.5 models expect this prefix on short queries (not on passages).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_TOKEN = re.compile(r"[a-z0-9]+")
_stemmer = SnowballStemmer("english")


def with_header(chunk: Chunk, title: str) -> str:
    """Chunk text prefixed with `title > heading > subheading`. A section chunk's text
    often starts with its own heading; that line is not repeated in the header."""
    path = list(chunk.heading_path)
    if path and chunk.text.startswith(path[-1]):
        path.pop()
    header = " > ".join([title, *path])
    return f"{header}\n\n{chunk.text}"


def index_texts(chunks: list[Chunk], titles: dict[str, str] | None) -> list[str]:
    """Texts to index: plain chunk text, or with headers when doc titles are given."""
    if titles is None:
        return [c.text for c in chunks]
    return [with_header(c, titles[c.doc_id]) for c in chunks]


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[str]: ...


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric runs, Snowball-stemmed. "1500ppm" and "FFP3" stay whole."""
    return _stemmer.stem_words(_TOKEN.findall(text.lower()))


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], titles: dict[str, str] | None = None):
        self.name = "bm25" if titles is None else "bm25+ctx"
        self.ids = [c.id for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in index_texts(chunks, titles)])

    def search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.ids[i] for i in order if scores[i] > 0]


class Embedder:
    """fastembed (ONNX) wrapper. Adds the bge query prefix for bge models."""

    def __init__(self, model: str = DEFAULT_EMBED_MODEL, cache_dir: Path | None = None):
        from fastembed import TextEmbedding

        self.model_name = model
        self.query_prefix = BGE_QUERY_PREFIX if "bge-" in model.lower() else ""
        self._model = TextEmbedding(model, cache_dir=str(cache_dir) if cache_dir else None)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.embed(texts, batch_size=32))))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(np.array(list(self._model.embed([self.query_prefix + text]))))[0]


def _normalise(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


class DenseRetriever:
    """Exact cosine search. By default over an in-memory matrix: with about 1,000 chunks a
    brute-force dot product takes well under a millisecond. With a `store`, the same
    embeddings are kept in Postgres (pgvector) and searched there."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        titles: dict[str, str] | None = None,
        cache_dir: Path | None = None,
        store=None,
    ):
        self.name = "dense" if titles is None else "dense+ctx"
        self.ids = [c.id for c in chunks]
        self.embedder = embedder
        texts = index_texts(chunks, titles)
        self.matrix = _cached_embeddings(self.ids, texts, embedder, cache_dir)
        self.store = store
        if store is not None:
            strategy = chunks[0].strategy if chunks else "none"
            self.index_key = (
                f"{strategy}:{embedder.model_name}:{_digest(self.ids, texts, embedder)}"
            )
            store.sync(self.index_key, self.ids, self.matrix)

    def search(self, query: str, k: int) -> list[str]:
        qvec = self.embedder.embed_query(query)
        if self.store is not None:
            return self.store.search(self.index_key, qvec, k)
        scores = self.matrix @ qvec
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.ids[i] for i in order]


def _digest(ids: list[str], texts: list[str], embedder: Embedder) -> str:
    digest = hashlib.sha256()
    digest.update(embedder.model_name.encode())
    for cid, text in zip(ids, texts, strict=True):
        digest.update(f"\0{cid}\0{text}".encode())
    return digest.hexdigest()[:16]


def _cached_embeddings(
    ids: list[str], texts: list[str], embedder: Embedder, cache_dir: Path | None
) -> np.ndarray:
    """Embeddings are cached per model and per exact indexed text."""
    if cache_dir is None:
        return embedder.embed_passages(texts)
    path = cache_dir / f"{_digest(ids, texts, embedder)}.npy"
    if path.exists():
        return np.load(path)
    matrix = embedder.embed_passages(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
    return matrix


class HybridRetriever:
    """Reciprocal rank fusion: score(chunk) = sum over retrievers of 1 / (RRF_K + rank).
    Uses ranks only, so BM25 and cosine scores need no calibration against each other."""

    def __init__(self, retrievers: list[Retriever], name: str = "hybrid"):
        self.name = name
        self.retrievers = retrievers

    def search(self, query: str, k: int) -> list[str]:
        scores: dict[str, float] = {}
        for retriever in self.retrievers:
            for rank, cid in enumerate(retriever.search(query, FUSION_DEPTH), start=1):
                scores[cid] = scores.get(cid, 0.0) + 1 / (RRF_K + rank)
        return sorted(scores, key=lambda cid: -scores[cid])[:k]


class CrossEncoder:
    """fastembed (ONNX) cross-encoder: scores each (query, passage) pair jointly."""

    def __init__(self, model: str = DEFAULT_RERANK_MODEL, cache_dir: Path | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model
        self._model = TextCrossEncoder(model, cache_dir=str(cache_dir) if cache_dir else None)

    def score(self, query: str, passages: list[str]) -> list[float]:
        return list(self._model.rerank(query, passages, batch_size=RERANK_CANDIDATES))


class RerankRetriever:
    """Takes the base retriever's top RERANK_CANDIDATES and reorders them by cross-encoder
    score. It cannot add chunks, so recall@20 equals the base retriever's."""

    def __init__(self, base: Retriever, encoder: CrossEncoder, texts: dict[str, str], name: str):
        self.name = name
        self.base = base
        self.encoder = encoder
        self.texts = texts  # chunk id -> text the encoder sees (same as indexed)

    def search(self, query: str, k: int) -> list[str]:
        candidates = self.base.search(query, max(k, RERANK_CANDIDATES))
        scores = self.encoder.score(query, [self.texts[cid] for cid in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        return [candidates[i] for i in order][:k]


class DocCapRetriever:
    """Reorders the base ranking so each document has at most `cap` chunks before any
    document gets more. Chunks held back keep their order and follow the capped ones, so
    the candidate set is unchanged; only which chunks reach the top k moves."""

    def __init__(self, base: Retriever, cap: int, doc_of: dict[str, str], name: str):
        self.name = name
        self.base = base
        self.cap = cap
        self.doc_of = doc_of

    def search(self, query: str, k: int) -> list[str]:
        ranked = self.base.search(query, max(k, RERANK_CANDIDATES))
        counts: dict[str, int] = {}
        first, held = [], []
        for cid in ranked:
            doc = self.doc_of[cid]
            if counts.get(doc, 0) < self.cap:
                counts[doc] = counts.get(doc, 0) + 1
                first.append(cid)
            else:
                held.append(cid)
        return (first + held)[:k]


def build_retriever(
    name: str,
    chunks: list[Chunk],
    titles: dict[str, str],
    embedder: Embedder | None = None,
    encoder: CrossEncoder | None = None,
    cache_dir: Path | None = None,
    decomposer=None,
    store=None,
) -> Retriever:
    """Build a retriever from a name such as "dense", "bm25+ctx" or "hybrid+ctx+rerank+cap2"."""
    method, *flags = name.split("+")
    caps = [f for f in flags if re.fullmatch(r"cap[1-9]", f)]
    unknown = set(flags) - {"ctx", "rerank", "decomp"} - set(caps)
    if unknown or method not in ("bm25", "dense", "hybrid"):
        raise ValueError(f"unknown retriever {name!r}")
    doc_titles = titles if "ctx" in flags else None

    def dense() -> DenseRetriever:
        if embedder is None:
            raise ValueError(f"{name} needs an embedder")
        return DenseRetriever(chunks, embedder, doc_titles, cache_dir, store)

    base: Retriever
    if method == "bm25":
        base = BM25Retriever(chunks, doc_titles)
    elif method == "dense":
        base = dense()
    else:
        base = HybridRetriever([BM25Retriever(chunks, doc_titles), dense()])
    if "rerank" in flags:
        if encoder is None:
            raise ValueError(f"{name} needs a cross-encoder")
        texts = dict(zip((c.id for c in chunks), index_texts(chunks, doc_titles), strict=True))
        base = RerankRetriever(base, encoder, texts, name)
    if "decomp" in flags:
        from guidesearch.decompose import DecomposeRetriever

        if decomposer is None:
            raise ValueError(f"{name} needs a decomposer")
        base = DecomposeRetriever(base, decomposer, name)
    if caps:
        doc_of = {c.id: c.doc_id for c in chunks}
        base = DocCapRetriever(base, int(caps[0][3:]), doc_of, name)
    base.name = name
    return base
