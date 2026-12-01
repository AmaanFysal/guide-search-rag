from pathlib import Path

import pytest

from guidesearch.chunk import chunk_fixed, chunk_sections
from guidesearch.manifest import ManifestError, load_manifest
from guidesearch.models import Document
from guidesearch.parse import parse_html, table_blocks

HTML = """
<div class="govspeak">
  <p>Intro paragraph about   infection&nbsp;control.</p>
  <h2 id="ventilation">Ventilation</h2>
  <p>Open windows <abbr title="where possible">regularly</abbr>.</p>
  <ul>
    <li>use CO2 monitors</li>
    <li><p>check <strong>air flow</strong></p></li>
  </ul>
  <ul><li><a href="#ventilation">Ventilation</a></li><li><a href="#ppe">PPE</a></li></ul>
  <h3 id="outbreaks">During outbreaks</h3>
  <table><tr><th>Setting</th><th>Action</th></tr><tr><td>Lounge</td><td>Ventilate</td></tr></table>
  <h2 id="related">Related content</h2>
  <p>Should be dropped.</p>
  <h2 id="ppe">PPE</h2>
  <p>Wear gloves.</p>
  <script>ignored()</script>
</div>
"""


def make_doc(text, sections):
    return Document(
        id="d", title="T", publisher="P", kind="govuk", url="https://example.org/d",
        source_updated_at=None, fetched_at="2026-12-01", sha256="x",
        text=text, sections=sections,
    )  # fmt: skip


def parsed():
    return parse_html(HTML, drop_headings=("Related content",))


def test_parse_html_blocks_and_text():
    text, _ = parsed()
    assert text == (
        "Intro paragraph about infection control.\n\n"
        "Ventilation\n\nOpen windows regularly.\n\n- use CO2 monitors\n\n- check air flow\n\n"
        "During outbreaks\n\nSetting: Lounge | Action: Ventilate\n\n"
        "PPE\n\nWear gloves."
    )


def test_parse_html_sections_cover_text_with_heading_paths():
    text, sections = parsed()
    assert [s.heading_path for s in sections] == [
        [],
        ["Ventilation"],
        ["Ventilation", "During outbreaks"],
        ["PPE"],
    ]
    assert [s.anchor for s in sections] == [None, "ventilation", "outbreaks", "ppe"]
    for s in sections:
        body = text[s.start : s.end]
        assert not body.startswith("\n") and not body.endswith("\n")
        if s.heading_path:
            assert body.startswith(s.heading_path[-1])
    assert "Should be dropped" not in text and "ignored" not in text


def test_fixed_chunks_are_exact_spans_with_overlap():
    text, sections = parsed()
    doc = make_doc(text, sections)
    chunks = chunk_fixed(doc, size=8, overlap=3)
    assert len(chunks) > 1
    for c in chunks:
        assert c.text == text[c.start : c.end]
        assert len(c.text.split()) <= 8
    assert chunks[1].start < chunks[0].end  # windows overlap
    assert chunks[-1].end == len(text)  # nothing dropped at the end


def test_section_chunks_follow_headings_and_split_long_sections():
    text, sections = parsed()
    doc = make_doc(text, sections)

    chunks = chunk_sections(doc, max_words=400)
    assert [c.heading_path for c in chunks] == [s.heading_path for s in sections]
    assert all(c.text == text[c.start : c.end] for c in chunks)

    small = chunk_sections(doc, max_words=4)
    vent = [c for c in small if c.heading_path == ["Ventilation"]]
    assert len(vent) > 1
    assert all(len(c.text.split()) <= 4 for c in small)


def test_drop_selectors_remove_page_furniture():
    html = (
        '<p>Keep me.</p><section class="gem-c-attachment">'
        "<h3>Easy read</h3><p>PDF, 1 KB</p></section>"
    )
    text, _ = parse_html(html, drop_selectors=(".gem-c-attachment",))
    assert text == "Keep me."


def test_table_blocks_label_cells_with_headers():
    rows = [["Activity", "Gloves", "Mask"], ["AGP", "single use", ""], ["", "", ""]]
    assert table_blocks(rows) == ["Activity: AGP | Gloves: single use"]


def test_section_chunks_never_start_with_whitespace():
    text, sections = parse_html("<h2>A</h2><p>one</p><p>two</p><h2>B</h2><p>three</p>")
    for c in chunk_sections(make_doc(text, sections), max_words=2):
        assert c.text == c.text.strip()


def test_heading_only_sections_are_skipped():
    text, sections = parse_html("<h2>Parent</h2><h3>Child</h3><p>Body text.</p>")
    chunks = chunk_sections(make_doc(text, sections))
    assert len(chunks) == 1
    assert chunks[0].heading_path == ["Parent", "Child"]


def test_manifest_validation(tmp_path: Path):
    path = tmp_path / "m.yaml"
    path.write_text(
        "defaults:\n  html:\n    drop_headings: [Related content]\n"
        "documents:\n"
        "  - {id: a, kind: html, url: 'https://x', publisher: P, selector: main}\n"
    )
    [src] = load_manifest(path)
    assert src.drop_headings == ("Related content",)

    path.write_text(
        "documents:\n"
        "  - {id: a, kind: govuk, url: 'https://x', publisher: P}\n"
        "  - {id: a, kind: govuk, url: 'https://y', publisher: P}\n"
    )
    with pytest.raises(ManifestError, match="duplicate"):
        load_manifest(path)


def test_repo_manifest_is_valid():
    sources = load_manifest(Path(__file__).parents[1] / "data" / "manifest.yaml")
    assert len(sources) >= 15
