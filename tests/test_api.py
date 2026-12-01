from types import SimpleNamespace as NS

import anthropic
import httpx
from fastapi.testclient import TestClient

from guidesearch.api import create_app
from guidesearch.generate import Answer, Citation
from guidesearch.models import Chunk


def make_answer(question: str, ids: list[str], found: bool = True) -> Answer:
    cit = Citation("d:section:0001", "d", "CO2 monitors", "https://x.test/co2#placement",
                   "Place them at head height.", 100, 126)  # fmt: skip
    return Answer(
        question=question, text="At head height.[1]" if found else "NOT_FOUND", found=found,
        citations=[cit] if found else [], sources=[cit] if found else [], retrieved=ids,
        model="claude-opus-5-5", stop_reason="end_turn", input_tokens=900, output_tokens=40,
        retrieval_ms=0.0, generation_ms=1200.0,
    )  # fmt: skip


class FakeGenerator:
    top_k = 5

    def __init__(self, found=True, error=None):
        self.retriever = NS(name="hybrid+ctx+rerank", search=lambda q, k: ["d:section:0001"])
        chunk = Chunk("d:section:0001", "d", "section", 100, 126, "", ["CO2", "Placement"],
                      "placement", None)  # fmt: skip
        self.by_id = {chunk.id: chunk}
        self.docs = {"d": NS(publisher="HSE")}
        self.found, self.error = found, error

    def generate(self, question, ids, retrieval_ms=0.0):
        if self.error:
            raise self.error
        return make_answer(question, ids, self.found)


def client(gen) -> TestClient:
    return TestClient(create_app(lambda: gen))


def test_ask_returns_answer_with_sources():
    with client(FakeGenerator()) as c:
        r = c.post("/ask", json={"question": "Where do CO2 monitors go?"})
    assert r.status_code == 200
    body = r.json()
    assert body["found"] and body["answer"] == "At head height.[1]"
    src = body["sources"][0]
    assert src["number"] == 1 and src["publisher"] == "HSE"
    assert src["section"] == "CO2 > Placement" and src["url"].endswith("#placement")
    assert body["retrieved"] == ["d:section:0001"]
    assert body["tokens"] == {"input": 900, "output": 40}


def test_not_found_has_empty_answer():
    with client(FakeGenerator(found=False)) as c:
        body = c.post("/ask", json={"question": "Scottish visiting rules?"}).json()
    assert body["found"] is False and body["answer"] == "" and body["sources"] == []


def test_rejects_too_short_question():
    with client(FakeGenerator()) as c:
        assert c.post("/ask", json={"question": "hi"}).status_code == 422


def test_upstream_errors_map_to_http_status():
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    rate = anthropic.RateLimitError(
        "slow down", response=httpx.Response(429, request=req), body=None
    )
    with client(FakeGenerator(error=rate)) as c:
        assert c.post("/ask", json={"question": "Any question"}).status_code == 429
    missing = TypeError("Could not resolve authentication method")
    with client(FakeGenerator(error=missing)) as c:
        assert c.post("/ask", json={"question": "Any question"}).status_code == 503


def test_health_reports_loaded_index():
    with client(FakeGenerator()) as c:
        assert c.get("/health").json() == {
            "status": "ok", "retriever": "hybrid+ctx+rerank", "vector_store": "none", "chunks": 1,
            "documents": 1,
        }  # fmt: skip
