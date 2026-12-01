"""Chunking strategies compared in the evaluation.

fixed:   sliding window of N words with overlap, ignoring document structure.
section: one chunk per heading section; long sections are packed by paragraph up to a
         word limit. Sections that hold only a heading are skipped (the heading still
         appears in the heading_path of the sections below it).

Both return chunks as [start, end) ranges into Document.text, so chunk.text is always
doc.text[start:end].
"""

from __future__ import annotations

import bisect
import json
import re
from collections.abc import Iterable
from pathlib import Path

from guidesearch.models import Chunk, Document, Section

_WORD = re.compile(r"\S+")
_PARA = re.compile(r"[^\n]+(?:\n[^\n]+)*")  # paragraphs: runs of non-empty lines


def _word_spans(text: str, offset: int = 0) -> list[tuple[int, int]]:
    return [(m.start() + offset, m.end() + offset) for m in _WORD.finditer(text)]


def _windows(spans: list[tuple[int, int]], size: int, overlap: int) -> Iterable[tuple[int, int]]:
    if not spans:
        return
    step = size - overlap
    for i in range(0, len(spans), step):
        window = spans[i : i + size]
        yield window[0][0], window[-1][1]
        if i + size >= len(spans):
            break


def _section_at(doc: Document, pos: int) -> Section:
    starts = [s.start for s in doc.sections]
    return doc.sections[max(bisect.bisect_right(starts, pos) - 1, 0)]


def _make_chunk(doc: Document, strategy: str, n: int, start: int, end: int, sec: Section) -> Chunk:
    return Chunk(
        id=f"{doc.id}:{strategy}:{n:04d}",
        doc_id=doc.id,
        strategy=strategy,
        start=start,
        end=end,
        text=doc.text[start:end],
        heading_path=sec.heading_path,
        anchor=sec.anchor,
        page=sec.page,
    )


def chunk_fixed(doc: Document, size: int = 300, overlap: int = 50) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    return [
        _make_chunk(doc, "fixed", n, start, end, _section_at(doc, start))
        for n, (start, end) in enumerate(_windows(_word_spans(doc.text), size, overlap))
    ]


def chunk_sections(doc: Document, max_words: int = 400) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in doc.sections:
        body = doc.text[sec.start : sec.end]
        paras = [(m.start() + sec.start, m.end() + sec.start) for m in _PARA.finditer(body)]
        if sec.heading_path and body == sec.heading_path[-1]:
            continue

        spans: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = None
        cur_words = 0
        for p_start, p_end in paras:
            words = _word_spans(doc.text[p_start:p_end], p_start)
            if len(words) > max_words:
                if cur:
                    spans.append(cur)
                    cur, cur_words = None, 0
                spans.extend(_windows(words, max_words, 0))
                continue
            if cur and cur_words + len(words) > max_words:
                spans.append(cur)
                cur, cur_words = None, 0
            cur = (cur[0] if cur else p_start, p_end)
            cur_words += len(words)
        if cur:
            spans.append(cur)

        for start, end in spans:
            chunks.append(_make_chunk(doc, "section", len(chunks), start, end, sec))
    return chunks


STRATEGIES = {"fixed": chunk_fixed, "section": chunk_sections}


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open() as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
