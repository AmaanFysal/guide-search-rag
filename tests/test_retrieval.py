import math

import pytest

from guidesearch.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from guidesearch.models import Chunk
from guidesearch.retrieve import BM25Retriever, tokenize


def test_recall_counts_evidence_pieces_not_chunks():
    evidence = [{"a", "b"}, {"c"}]  # first fact spans two overlapping chunks
    assert recall_at_k(["a", "b", "x"], evidence, 5) == 0.5
    assert recall_at_k(["x", "b", "c"], evidence, 5) == 1.0
    assert recall_at_k(["x", "b", "c"], evidence, 2) == 0.5


def test_mrr_uses_first_relevant_rank_within_k():
    evidence = [{"c"}, {"d"}]
    assert mrr_at_k(["x", "y", "c"], evidence, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(["x", "y", "c"], evidence, 2) == 0.0


def test_ndcg_does_not_reward_the_same_fact_twice():
    evidence = [{"a", "b"}, {"c"}]
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(["a", "c"], evidence, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "b", "c"], evidence, 10) == pytest.approx((1 + 0.5) / ideal)
    assert ndcg_at_k(["x", "y"], evidence, 10) == 0.0


def test_ndcg_chunk_covering_two_facts_is_capped():
    assert ndcg_at_k(["a"], [{"a"}, {"a"}], 10) == 1.0


def test_tokenize_stems_and_keeps_terms_whole():
    assert tokenize("Ventilating rooms: 1500ppm, FFP3") == ["ventil", "room", "1500ppm", "ffp3"]


def test_bm25_ranks_matching_chunk_first():
    texts = [
        "Wash hands with soap and water after norovirus contact.",
        "Use a CO2 monitor to check ventilation in shared rooms.",
        "Store linen away from the sluice room.",
    ]
    chunks = [Chunk(f"c{i}", "d", "t", 0, len(t), t, [], None, None) for i, t in enumerate(texts)]
    assert BM25Retriever(chunks).search("where to put a co2 monitor", 3)[0] == "c1"


def test_header_adds_title_and_path_without_repeating_own_heading():
    from guidesearch.retrieve import with_header

    text = "Before you start\n\nYou'll need to know the setting postcode."
    c = Chunk("c", "d", "section", 0, len(text), text, ["Before you start"], None, None)
    assert with_header(c, "Report an outbreak") == f"Report an outbreak\n\n{text}"
    c = Chunk("c", "d", "fixed", 0, 4, "Body", ["Ventilation", "CO2"], None, None)
    assert with_header(c, "Doc") == "Doc > Ventilation > CO2\n\nBody"


def test_bm25_with_headers_finds_chunk_by_title_words():
    text = "You'll need to know the setting postcode."
    filler = ["Wash hands often.", "Clean the sluice daily.", "Open windows when safe."]
    chunks = [
        Chunk("a", "report", "t", 0, len(text), text, [], None, None),
        Chunk("b", "other", "t", 0, 20, "Outbreaks are reported by phone.", [], None, None),
    ] + [Chunk(f"f{i}", "other", "t", 0, len(t), t, [], None, None) for i, t in enumerate(filler)]
    titles = {"report": "Report an outbreak online", "other": "Other guidance"}
    assert BM25Retriever(chunks).search("report outbreak online", 2) == ["b"]
    assert BM25Retriever(chunks, titles).search("report outbreak online", 2)[0] == "a"


class Fixed:
    def __init__(self, ranked: list[str]):
        self.name = "fixed"
        self.ranked = ranked

    def search(self, query: str, k: int) -> list[str]:
        return self.ranked[:k]


def test_rrf_favours_chunks_both_retrievers_rank():
    from guidesearch.retrieve import HybridRetriever

    hybrid = HybridRetriever([Fixed(["a", "b", "c"]), Fixed(["c", "d", "b"])])
    assert hybrid.search("q", 4) == ["c", "b", "a", "d"]


def test_rerank_reorders_candidates_only():
    from guidesearch.retrieve import RerankRetriever

    class LengthEncoder:
        def score(self, query: str, passages: list[str]) -> list[float]:
            return [len(p) for p in passages]

    texts = {"a": "x", "b": "xxx", "c": "xx", "z": "xxxxxxxx"}
    rr = RerankRetriever(Fixed(["a", "b", "c"]), LengthEncoder(), texts, "r")
    assert rr.search("q", 2) == ["b", "c"]  # "z" is never a candidate


def test_build_retriever_rejects_unknown_names():
    from guidesearch.retrieve import build_retriever

    with pytest.raises(ValueError, match="unknown"):
        build_retriever("bm25+fancy", [], {})


def test_doc_cap_lets_other_documents_into_the_top_k():
    from guidesearch.retrieve import DocCapRetriever

    doc_of = {"a1": "a", "a2": "a", "a3": "a", "b1": "b", "c1": "c"}
    capped = DocCapRetriever(Fixed(["a1", "a2", "a3", "b1", "c1"]), 1, doc_of, "cap")
    assert capped.search("q", 3) == ["a1", "b1", "c1"]
    assert capped.search("q", 5) == ["a1", "b1", "c1", "a2", "a3"]  # held back, not dropped


def test_decompose_interleaves_parts_and_skips_single_queries():
    from guidesearch.decompose import DecomposeRetriever

    class Base:
        name = "base"
        lists = {
            "q": ["a1", "a2", "a3"],
            "ventilation": ["v1", "a2"],
            "visits": ["s1"],
            "q2": ["x"],
        }

        def search(self, query, k):
            return self.lists[query][:k]

    class FakeDecomposer:
        def queries(self, question):
            return ["ventilation", "visits"] if question == "q" else ["reworded"]

    retriever = DecomposeRetriever(Base(), FakeDecomposer(), "d")
    assert retriever.search("q", 5) == ["a1", "v1", "s1", "a2", "a3"]
    assert retriever.search("q2", 5) == ["x"]  # one query: plain search, rewording unused
