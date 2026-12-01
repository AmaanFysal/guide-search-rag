"""Golden question set: load, resolve quoted evidence to character ranges, judge chunk relevance.

Each question lists one or more pieces of evidence needed to answer it. A piece of evidence is
a document id plus a verbatim quote, optionally with alternative locations (`or:`) where the
same fact is stated, for example a table row that repeats a paragraph, or a section that is
copied between two HSE pages. Retrieving any one location satisfies that piece of evidence.

A quote is matched against the document text with whitespace collapsed, and must occur
exactly once in that document. It resolves to a [start, end) range, so the same labels work
for every chunking strategy.

A chunk is relevant to a location when the overlap covers at least half of the quoted passage
or at least half of the chunk. The first rule handles short passages inside big chunks; the
second handles long passages split across several small chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from guidesearch.models import Chunk, Document

QuestionType = Literal["lookup", "exact_term", "table", "multi_doc", "unanswerable"]
QUESTION_TYPES = ("lookup", "exact_term", "table", "multi_doc", "unanswerable")
MIN_OVERLAP = 0.5


class GoldenError(ValueError):
    pass


@dataclass(frozen=True)
class Location:
    doc_id: str
    quote: str
    start: int
    end: int


@dataclass(frozen=True)
class Evidence:
    """One fact needed for the answer. Any of its locations counts."""

    locations: tuple[Location, ...]

    @property
    def doc_id(self) -> str:
        return self.locations[0].doc_id


@dataclass
class Question:
    id: str
    question: str
    type: QuestionType
    reference_answer: str
    evidence: list[Evidence]
    reviewed: bool = False
    notes: str | None = None

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def _collapsed_with_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to one space, keeping a map back to original offsets."""
    out: list[str] = []
    index: list[int] = []
    prev_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if prev_space:
                continue
            out.append(" ")
            prev_space = True
        else:
            out.append(ch)
            prev_space = False
        index.append(i)
    return "".join(out), index


def resolve_quote(doc: Document, quote: str) -> tuple[int, int]:
    needle = re.sub(r"\s+", " ", quote).strip()
    if not needle:
        raise GoldenError(f"{doc.id}: empty quote")
    hay, index = _collapsed_with_map(doc.text)
    first = hay.find(needle)
    if first < 0:
        raise GoldenError(f"{doc.id}: quote not found: {needle[:80]!r}")
    if hay.find(needle, first + 1) >= 0:
        raise GoldenError(f"{doc.id}: quote occurs more than once, lengthen it: {needle[:80]!r}")
    last = first + len(needle) - 1
    return index[first], index[last] + 1


def _location(entry: dict, docs: dict[str, Document]) -> Location:
    doc = docs.get(entry.get("doc", ""))
    if doc is None:
        raise GoldenError(f"unknown doc {entry.get('doc')!r}")
    if not entry.get("quote"):
        raise GoldenError(f"{doc.id}: missing quote")
    start, end = resolve_quote(doc, entry["quote"])
    return Location(doc.id, entry["quote"], start, end)


def _evidence(entry: dict, docs: dict[str, Document]) -> Evidence:
    locations = [_location(entry, docs)]
    locations += [_location(alt, docs) for alt in entry.get("or") or []]
    return Evidence(tuple(locations))


def _question(entry: dict, docs: dict[str, Document]) -> Question:
    qtype = entry.get("type")
    if qtype not in QUESTION_TYPES:
        raise GoldenError(f"unknown type {qtype!r}")
    if not entry.get("question"):
        raise GoldenError("missing question")
    evidence = [_evidence(ev, docs) for ev in entry.get("evidence") or []]
    if qtype == "unanswerable" and evidence:
        raise GoldenError("unanswerable questions must have no evidence")
    if qtype != "unanswerable" and not evidence:
        raise GoldenError("answerable questions need evidence")
    if qtype == "multi_doc" and len({e.doc_id for e in evidence}) < 2:
        raise GoldenError("multi_doc questions need evidence from 2+ documents")
    return Question(
        id=entry["id"],
        question=entry["question"].strip(),
        type=qtype,
        reference_answer=(entry.get("reference_answer") or "").strip(),
        evidence=evidence,
        reviewed=bool(entry.get("reviewed", False)),
        notes=entry.get("notes"),
    )


def load_golden(path: Path, docs: dict[str, Document]) -> list[Question]:
    raw = yaml.safe_load(path.read_text()) or {}
    questions: list[Question] = []
    seen: set[str] = set()
    errors: list[str] = []
    for i, entry in enumerate(raw.get("questions") or []):
        qid = entry.get("id") or f"questions[{i}]"
        try:
            if qid in seen:
                raise GoldenError("duplicate id")
            seen.add(qid)
            questions.append(_question({**entry, "id": qid}, docs))
        except GoldenError as exc:
            errors.append(f"{qid}: {exc}")
    if errors:
        raise GoldenError("Golden set has errors:\n  " + "\n  ".join(errors))
    return questions


def _overlaps(chunk: Chunk, loc: Location) -> bool:
    if chunk.doc_id != loc.doc_id:
        return False
    overlap = min(chunk.end, loc.end) - max(chunk.start, loc.start)
    if overlap <= 0:
        return False
    return overlap >= MIN_OVERLAP * (loc.end - loc.start) or overlap >= MIN_OVERLAP * (
        chunk.end - chunk.start
    )


def is_relevant(chunk: Chunk, evidence: Evidence) -> bool:
    return any(_overlaps(chunk, loc) for loc in evidence.locations)


def relevant_chunk_ids(question: Question, chunks: list[Chunk]) -> list[set[str]]:
    """For each piece of evidence, the ids of chunks that satisfy it."""
    return [{c.id for c in chunks if is_relevant(c, ev)} for ev in question.evidence]
