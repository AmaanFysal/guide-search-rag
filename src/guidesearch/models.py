"""Data shapes shared by the ingestion stages.

Every span (section or chunk) is a [start, end) character range into `Document.text`.
Golden-set answers are labelled the same way, so they stay valid whichever chunking
strategy is used: a chunk is relevant if its range overlaps a labelled range.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Kind = Literal["govuk", "html", "pdf"]


@dataclass(frozen=True)
class Source:
    """One entry in data/manifest.yaml."""

    id: str
    kind: Kind
    url: str
    publisher: str
    title: str | None = None
    selector: str | None = None
    drop_headings: tuple[str, ...] = ()
    drop_selectors: tuple[str, ...] = ()


@dataclass
class Section:
    heading_path: list[str]
    anchor: str | None
    page: int | None
    start: int
    end: int


@dataclass
class Document:
    id: str
    title: str
    publisher: str
    kind: Kind
    url: str
    source_updated_at: str | None
    fetched_at: str
    sha256: str
    text: str
    sections: list[Section] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Document:
        sections = [Section(**s) for s in d["sections"]]
        return cls(**{**d, "sections": sections})

    def citation_url(self, loc: Section | Chunk) -> str:
        """Link to a section or chunk: `#page=N` for PDFs, `#anchor` for HTML."""
        if loc.page is not None:
            return f"{self.url}#page={loc.page}"
        if loc.anchor:
            return f"{self.url}#{loc.anchor}"
        return self.url


@dataclass
class Chunk:
    id: str
    doc_id: str
    strategy: str
    start: int
    end: int
    text: str
    heading_path: list[str]
    anchor: str | None
    page: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
