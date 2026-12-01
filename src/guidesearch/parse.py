"""Turn raw files into a Document: one canonical text plus heading-aware sections.

HTML is walked in document order. Each heading starts a new section; paragraphs, list
items and table rows become blocks separated by blank lines. PDFs get one section per page.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from guidesearch.fetch import raw_path
from guidesearch.models import Document, Section, Source

HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "dd", "details", "div", "dl", "dt",
    "figcaption", "figure", "footer", "header", "li", "main", "ol", "p", "pre",
    "section", "summary", "ul",
}  # fmt: skip
SKIP_TAGS = {
    "button", "form", "iframe", "img", "input", "nav", "noscript", "script", "select",
    "style", "svg", "template",
}  # fmt: skip

_WS = re.compile(r"[\s ​‌‍﻿]+")
BLOCK_SEP = "\n\n"


def normalise(text: str) -> str:
    return _WS.sub(" ", text).strip()


class _Builder:
    """Accumulates blocks into sections and tracks the heading stack."""

    def __init__(self, drop_headings: tuple[str, ...]):
        self.drop = {h.casefold() for h in drop_headings}
        self.stack: list[tuple[int, str]] = []
        self.sections: list[tuple[list[str], str | None, list[str]]] = [([], None, [])]
        self.buffer: list[str] = []
        self.prefix = ""
        self.dropping_level: int | None = None

    def inline(self, text: str) -> None:
        self.buffer.append(text)

    def flush(self) -> None:
        text = normalise("".join(self.buffer))
        self.buffer = []
        if text:
            self.block(self.prefix + text)
            self.prefix = ""

    def block(self, text: str) -> None:
        if self.dropping_level is None and text:
            self.sections[-1][2].append(text)

    def heading(self, level: int, text: str, anchor: str | None) -> None:
        self.flush()
        if self.dropping_level is not None and level > self.dropping_level:
            return
        self.dropping_level = None
        if text.casefold() in self.drop:
            self.dropping_level = level
            return
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, text))
        path = [t for _, t in self.stack]
        self.sections.append((path, anchor, [text]))


def table_blocks(rows: list[list[str]], has_header: bool = True) -> list[str]:
    """One block per data row, each cell labelled with its column header.

    "Activity: AGP | Gloves: single use" survives chunking and reads on its own, which a
    bare grid of cells does not.
    """
    rows = [[normalise(c or "") for c in row] for row in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    if not has_header or len(rows) == 1:
        return [" | ".join(c for c in r if c) for r in rows]
    header, *body = rows
    header = [h.rstrip(".:") for h in header]
    blocks = []
    for row in body:
        cells = [f"{h}: {c}" if h else c for h, c in zip(header, row, strict=False) if c]
        blocks.append(" | ".join(cells))
    return blocks


def _html_table_blocks(table: Tag) -> list[str]:
    trs = table.find_all("tr")
    rows = [[c.get_text(" ") for c in tr.find_all(["th", "td"])] for tr in trs]
    has_header = bool(trs) and trs[0].find("td") is None and trs[0].find("th") is not None
    return table_blocks(rows, has_header)


def _is_contents_list(el: Tag) -> bool:
    """A list whose items are all in-page anchor links, i.e. a table of contents."""
    items = el.find_all("li", recursive=False)
    if not items:
        return False
    for li in items:
        link = li.find("a", href=True)
        if not link or not link["href"].startswith("#"):
            return False
        if normalise(li.get_text(" ")) != normalise(link.get_text(" ")):
            return False
    return True


def _walk(el: Tag, b: _Builder) -> None:
    for child in el.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            b.inline(str(child))
            continue
        if not isinstance(child, Tag) or child.name in SKIP_TAGS:
            continue
        name = child.name
        if name in HEADINGS:
            b.heading(HEADINGS[name], normalise(child.get_text(" ")), child.get("id"))
        elif name == "table":
            b.flush()
            for block in _html_table_blocks(child):
                b.block(block)
        elif name in ("ul", "ol") and _is_contents_list(child):
            continue
        elif name == "li":
            b.flush()
            b.prefix = "- "
            _walk(child, b)
            b.flush()
        elif name in BLOCK_TAGS:
            b.flush()
            _walk(child, b)
            b.flush()
        elif name == "br":
            b.inline(" ")
        else:
            _walk(child, b)


def _assemble(raw_sections: list[tuple[list[str], str | None, int | None, list[str]]]):
    """Join blocks into one text and record each section's character range."""
    parts: list[str] = []
    sections: list[Section] = []
    pos = 0
    for path, anchor, page, blocks in raw_sections:
        if not blocks:
            continue
        text = BLOCK_SEP.join(blocks)
        if parts:
            pos += len(BLOCK_SEP)
        sections.append(Section(path, anchor, page, pos, pos + len(text)))
        parts.append(text)
        pos += len(text)
    return BLOCK_SEP.join(parts), sections


def parse_html(
    html: str,
    drop_headings: tuple[str, ...] = (),
    drop_selectors: tuple[str, ...] = (),
) -> tuple[str, list[Section]]:
    soup = BeautifulSoup(html, "html.parser")
    for selector in drop_selectors:
        for el in soup.select(selector):
            el.decompose()
    b = _Builder(drop_headings)
    _walk(soup, b)
    b.flush()
    return _assemble([(p, a, None, blocks) for p, a, blocks in b.sections])


def parse_pdf(data: bytes) -> tuple[str, list[Section]]:
    import pymupdf

    raw_sections = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for page_no, page in enumerate(pdf, start=1):
            tables = page.find_tables().tables
            boxes = [pymupdf.Rect(t.bbox) for t in tables]
            # (y position, blocks) so tables and free text keep reading order
            items: list[tuple[float, list[str]]] = [
                (t.bbox[1], table_blocks(t.extract())) for t in tables
            ]
            for x0, y0, x1, y1, text, *_ in page.get_text("blocks", sort=True):
                rect = pymupdf.Rect(x0, y0, x1, y1)
                if any(rect.intersects(box) for box in boxes):
                    continue
                items.append((y0, [normalise(text)]))
            items.sort(key=lambda item: item[0])
            blocks = [blk for _, group in items for blk in group if blk]
            raw_sections.append(([], None, page_no, blocks))
    return _assemble(raw_sections)


def _html_title(soup: BeautifulSoup) -> str | None:
    if soup.title and soup.title.string:
        return normalise(soup.title.string)
    h1 = soup.find("h1")
    return normalise(h1.get_text(" ")) if h1 else None


def parse_source(source: Source, raw_dir: Path, lock_entry: dict) -> Document:
    path = raw_path(raw_dir, source)
    title = source.title or lock_entry.get("title")

    if source.kind == "govuk":
        data = json.loads(path.read_text())
        text, sections = parse_html(
            data["details"]["body"], source.drop_headings, source.drop_selectors
        )
        title = title or data.get("title")
    elif source.kind == "html":
        soup = BeautifulSoup(path.read_text(), "html.parser")
        content = soup.select_one(source.selector or "body")
        if content is None:
            raise ValueError(f"{source.id}: selector {source.selector!r} matched nothing")
        text, sections = parse_html(str(content), source.drop_headings, source.drop_selectors)
        title = title or _html_title(soup)
    else:
        text, sections = parse_pdf(path.read_bytes())

    if not text:
        raise ValueError(f"{source.id}: parsed to empty text")

    return Document(
        id=source.id,
        title=normalise(title or source.id),
        publisher=source.publisher,
        kind=source.kind,
        url=source.url,
        source_updated_at=lock_entry.get("source_updated_at"),
        fetched_at=lock_entry["fetched_at"],
        sha256=lock_entry["sha256"],
        text=text,
        sections=sections,
    )


def load_document(path: Path) -> Document:
    return Document.from_dict(json.loads(path.read_text()))


def save_document(doc: Document, parsed_dir: Path) -> Path:
    parsed_dir.mkdir(parents=True, exist_ok=True)
    path = parsed_dir / f"{doc.id}.json"
    path.write_text(json.dumps(doc.to_dict(), indent=1, ensure_ascii=False) + "\n")
    return path
