from pathlib import Path

import pytest

from guidesearch.golden import (
    Evidence,
    GoldenError,
    Location,
    is_relevant,
    load_golden,
    resolve_quote,
)
from guidesearch.models import Chunk, Document

ROOT = Path(__file__).parents[1]


def doc(doc_id: str, text: str) -> Document:
    return Document(
        id=doc_id, title=doc_id, publisher="P", kind="govuk", url="https://x",
        source_updated_at=None, fetched_at="2026-12-01", sha256="x", text=text,
    )  # fmt: skip


def chunk(doc_id: str, start: int, end: int) -> Chunk:
    return Chunk(f"{doc_id}:{start}", doc_id, "t", start, end, "", [], None, None)


def evidence(doc_id: str, start: int, end: int) -> Evidence:
    return Evidence((Location(doc_id, "q", start, end),))


def test_resolve_quote_ignores_whitespace_differences():
    d = doc("a", "Intro.\n\n- storage: above 60°C\n\n- distribution: above 50°C")
    start, end = resolve_quote(d, "storage: above 60°C - distribution:   above 50°C")
    assert d.text[start:end] == "storage: above 60°C\n\n- distribution: above 50°C"


def test_resolve_quote_rejects_missing_and_ambiguous():
    d = doc("a", "wash hands. wash hands.")
    with pytest.raises(GoldenError, match="more than once"):
        resolve_quote(d, "wash hands")
    with pytest.raises(GoldenError, match="not found"):
        resolve_quote(d, "use gel")


def test_relevance_short_passage_inside_big_chunk():
    ev = evidence("a", 100, 120)
    assert is_relevant(chunk("a", 0, 1000), ev)
    assert not is_relevant(chunk("a", 115, 1000), ev)  # only a quarter of the passage
    assert not is_relevant(chunk("b", 0, 1000), ev)  # other document


def test_relevance_long_passage_split_across_small_chunks():
    ev = evidence("a", 0, 1000)
    assert is_relevant(chunk("a", 400, 500), ev)  # chunk lies inside the passage
    assert not is_relevant(chunk("a", 950, 1200), ev)  # mostly outside


def test_relevance_any_alternative_location_counts():
    ev = Evidence((Location("a", "q", 0, 10), Location("b", "q", 50, 60)))
    assert is_relevant(chunk("b", 40, 70), ev)


def test_load_golden_validates_types(tmp_path: Path):
    docs = {"a": doc("a", "Alpha fact here."), "b": doc("b", "Beta fact here.")}
    path = tmp_path / "q.yaml"
    path.write_text(
        "questions:\n"
        "  - {id: ok, type: multi_doc, question: Q, reference_answer: A,\n"
        "     evidence: [{doc: a, quote: Alpha fact}, {doc: b, quote: Beta fact}]}\n"
        "  - {id: u, type: unanswerable, question: Q}\n"
    )
    qs = load_golden(path, docs)
    assert [q.answerable for q in qs] == [True, False]

    path.write_text(
        "questions:\n"
        "  - {id: m, type: multi_doc, question: Q, evidence: [{doc: a, quote: Alpha}]}\n"
        "  - {id: u, type: unanswerable, question: Q, evidence: [{doc: a, quote: Alpha}]}\n"
        "  - {id: x, type: lookup, question: Q, evidence: [{doc: zz, quote: Alpha}]}\n"
    )
    with pytest.raises(GoldenError) as exc:
        load_golden(path, docs)
    msg = str(exc.value)
    assert "m: multi_doc" in msg and "u: unanswerable" in msg and "unknown doc 'zz'" in msg


def test_repo_golden_set_resolves():
    parsed = ROOT / "data" / "parsed"
    if not parsed.exists():
        pytest.skip("run `guidesearch ingest` first")
    from guidesearch.parse import load_document

    docs = {p.stem: load_document(p) for p in parsed.glob("*.json")}
    questions = load_golden(ROOT / "data" / "golden" / "questions.yaml", docs)
    assert 30 <= len(questions) <= 50
