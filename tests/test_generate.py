from types import SimpleNamespace as NS

from guidesearch.generate import NOT_FOUND, Generator, build_request
from guidesearch.models import Chunk, Document

TEXT = "Intro line.\n\nPlace CO2 monitors at head height. Keep them away from windows."


def doc() -> Document:
    return Document(
        id="hse", title="CO2 monitors", publisher="HSE", kind="html", url="https://hse.test/co2",
        source_updated_at="2025-01-02T00:00:00", fetched_at="2026-12-01", sha256="x", text=TEXT,
    )  # fmt: skip


def chunk() -> Chunk:
    start = TEXT.index("Place")
    return Chunk(
        "hse:section:0001", "hse", "section", start, len(TEXT), TEXT[start:], ["Placement"],
        "placement", None,
    )  # fmt: skip


class FakeRetriever:
    name = "fake"

    def search(self, query: str, k: int) -> list[str]:
        return ["hse:section:0001"]


def text_block(text: str, cited: list[tuple[int, int]] = ()):
    citations = [
        NS(type="char_location", document_index=0, cited_text=chunk().text[s:e],
           start_char_index=s, end_char_index=e)
        for s, e in cited
    ]  # fmt: skip
    return NS(type="text", text=text, citations=citations or None)


class FakeClient:
    def __init__(self, content, stop_reason="end_turn"):
        self.requests = []
        response = NS(
            content=content, stop_reason=stop_reason, model="claude-opus-5-5",
            usage=NS(input_tokens=100, output_tokens=20),
        )  # fmt: skip
        self.beta = NS(messages=NS(create=lambda **kw: self.requests.append(kw) or response))


def generator(client) -> Generator:
    return Generator(FakeRetriever(), [chunk()], {"hse": doc()}, client=client)


def test_request_sends_chunks_as_citable_documents_before_question():
    req = build_request("Where do monitors go?", [chunk()], {"hse": doc()})
    content = req["messages"][0]["content"]
    assert content[0]["type"] == "document"
    assert content[0]["citations"] == {"enabled": True}
    assert content[0]["source"]["data"] == chunk().text
    assert content[0]["title"] == "CO2 monitors > Placement"
    assert content[-1] == {"type": "text", "text": "Where do monitors go?"}
    assert "format" not in req["output_config"]  # citations reject structured outputs


def test_citations_map_to_document_ranges_and_numbered_sources():
    client = FakeClient(
        [text_block("Put monitors at head height"), text_block(".", [(0, 34)]),
         text_block(" Not near windows", [(35, 63)]), text_block(" (again)", [(0, 34)])]
    )  # fmt: skip
    ans = generator(client).answer("Where do monitors go?")
    assert ans.found
    assert ans.text == "Put monitors at head height.[1] Not near windows[2] (again)[1]"
    assert len(ans.citations) == 3 and len(ans.sources) == 2
    first = ans.sources[0]
    assert TEXT[first.start : first.end] == "Place CO2 monitors at head height."
    assert first.url == "https://hse.test/co2#placement"


def test_not_found_and_refusal_are_not_answers():
    assert not generator(FakeClient([text_block(NOT_FOUND)])).answer("Q").found
    refused = FakeClient([text_block("")], stop_reason="refusal")
    assert not generator(refused).answer("Q").found
