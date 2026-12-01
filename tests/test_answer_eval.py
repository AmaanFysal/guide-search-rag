from guidesearch.answer_eval import Claim, Judgement, QuestionEval, citation_recall, summarise
from guidesearch.generate import Answer, Citation
from guidesearch.golden import Evidence, Location, Question


def answer(found=True, cites=()):
    citations = [Citation("c", d, "T", "u", "x", s, e) for d, s, e in cites]
    return Answer("Q", "text", found, citations, citations, ["c"], "m", "end_turn", 10, 5, 1.0, 2.0)


def question(qtype="lookup"):
    ev = [Evidence((Location("a", "q", 100, 140),)), Evidence((Location("b", "q", 0, 50),))]
    return Question("q", "Q", qtype, "ref", [] if qtype == "unanswerable" else ev)


def test_citation_recall_uses_overlap_rule_per_evidence_piece():
    q = question()
    assert citation_recall(q, answer(cites=[("a", 105, 135)])) == 0.5
    assert citation_recall(q, answer(cites=[("a", 105, 135), ("b", 0, 60)])) == 1.0
    assert citation_recall(q, answer(cites=[("a", 0, 99)])) == 0.0  # no overlap


def judged(coverage, supported, declines=False):
    claims = [Claim(claim=f"c{i}", supported=s) for i, s in enumerate(supported)]
    return Judgement(
        claims=claims,
        declines=declines,
        reference_coverage=coverage,
        contradicts_reference=False,
        notes="",
    )


def test_summary_scores_refusals_and_judged_metrics():
    results = [
        QuestionEval("a1", "lookup", True, answer(), 1.0, judged("full", [True, True])),
        QuestionEval("a2", "lookup", True, answer(), 0.5, judged("partial", [True, False])),
        QuestionEval("a3", "table", True, answer(found=False), 0.0, None),
        QuestionEval("u1", "unanswerable", False, answer(found=False), None, None),
        QuestionEval("u2", "unanswerable", False, answer(), None, judged("none", [False])),
        QuestionEval("u3", "unanswerable", False, answer(), None, judged("none", [], True)),
    ]
    s = summarise(results)
    assert s["refusal_accuracy"] == round(2 / 3, 6)  # u1 NOT_FOUND, u3 declines in words
    assert s["strict_refusal_accuracy"] == round(1 / 3, 6)
    assert s["false_refusal_rate"] == round(1 / 3, 6)
    assert s["correctness"] == 0.5  # (1 + 0.5 + 0) / 3
    assert s["faithfulness"] == 0.5  # (1 + 0.5 + 0) / 3 found answers
    assert s["by_type"]["table"]["correctness"] == 0.0


def test_saved_row_round_trips_for_rejudging():
    from guidesearch.answer_eval import answer_from_saved

    q = question()
    original = answer(cites=[("a", 105, 135), ("b", 0, 60)])
    row = QuestionEval("q", "lookup", True, original, 1.0, None).to_dict()
    rebuilt = answer_from_saved(q, row)
    assert rebuilt.text == original.text and rebuilt.retrieved == original.retrieved
    assert citation_recall(q, rebuilt) == citation_recall(q, original) == 1.0
