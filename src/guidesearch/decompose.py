"""Query decomposition for questions that span several topics or documents.

Claude rewrites the question into one to four focused search queries. When it returns a
single query, the question is treated as single-topic and searched as is. When it returns
several, the original question and each sub-query are searched separately (with the full
hybrid + re-rank pipeline) and the ranked lists are interleaved round-robin, original
first. A question that needs ventilation guidance from HSE and outbreak guidance from
UKHSA then gets a top result for each part, instead of one search that the stronger match
dominates.

Fusing the lists with RRF instead was tried first and scored worse: it flattened the
cross-encoder's ordering, and fusing a question with a mere rewording of itself moved good
chunks out of the top 5.

Decompositions are cached in a JSON file keyed by model, prompt and question, so
evaluation runs are repeatable and only new questions call the API.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from pydantic import BaseModel, Field

from guidesearch.retrieve import Retriever

# Splitting a question into search queries is a small task: the smallest model is enough.
MODEL = "claude-haiku-5-5"

DECOMPOSE_PROMPT = """\
You turn a question into search queries for a search engine over UK guidance on infection \
prevention and control and ventilation in adult social care. The guidance comes from \
several publishers: UKHSA and DHSC (infection control, outbreaks, acute respiratory \
infections, visiting), HSE (ventilation in workplaces generally) and CQC (inspection).

Most questions ask about one thing. For those, return exactly one query: the question \
itself, lightly reworded if that helps. Do not add rephrasings or related searches.

Only when the question asks for two or more separate pieces of information, such as \
distinct parts of the question or advice likely to sit in different guidance documents, \
write one short query per piece, up to 4.

Example, one thing: "What should a care home's outbreak plan include?" gives \
["contents of a care home outbreak plan"].
Example, two things: "How should we clean a room after a C. difficile infection, and when \
can the resident use communal areas again?" gives ["cleaning a room after C. difficile \
infection", "when a resident with C. difficile can return to communal areas"].

<question>{question}</question>"""


class Queries(BaseModel):
    queries: list[str] = Field(description="1 to 4 focused search queries")


class Decomposer:
    def __init__(self, client, cache_path: Path | None = None):
        self.client = client
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._cache: dict[str, list[str]] = {}
        if cache_path and cache_path.exists():
            self._cache = json.loads(cache_path.read_text())

    def _key(self, question: str) -> str:
        digest = hashlib.sha256(f"{MODEL}\0{DECOMPOSE_PROMPT}".encode()).hexdigest()[:12]
        return f"{digest}:{question}"

    def queries(self, question: str) -> list[str]:
        key = self._key(question)
        if key in self._cache:
            return self._cache[key]
        response = self.client.messages.parse(
            model=MODEL,
            max_tokens=4000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": DECOMPOSE_PROMPT.format(question=question)}],
            output_format=Queries,
        )
        queries = [q.strip() for q in response.parsed_output.queries if q.strip()][:4]
        with self._lock:
            self._cache[key] = queries
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(
                    json.dumps(self._cache, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
                )
        return queries


class DecomposeRetriever:
    def __init__(self, base: Retriever, decomposer: Decomposer, name: str, depth: int = 20):
        self.name = name
        self.base = base
        self.decomposer = decomposer
        self.depth = depth

    def search(self, query: str, k: int) -> list[str]:
        subs = self.decomposer.queries(query)
        if len(subs) < 2:
            return self.base.search(query, k)
        lists = [self.base.search(q, self.depth) for q in [query, *subs]]
        ranked: list[str] = []
        for rank in range(self.depth):
            for results in lists:
                if rank < len(results) and results[rank] not in ranked:
                    ranked.append(results[rank])
        return ranked[:k]
