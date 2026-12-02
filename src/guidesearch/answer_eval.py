"""Answer evaluation.

Deterministic metrics, from the golden labels:
  strict refusals    unanswerable questions answered with exactly NOT_FOUND
  citation recall    share of a question's evidence pieces that the answer cites. A citation
                     is a document range, judged against evidence with the same overlap
                     rule as retrieval.

LLM-judged metrics (one structured-output call per found answer):
  refusal accuracy   unanswerable questions that were declined: NOT_FOUND, or an answer that
                     says the guidance does not answer the question (it may still give
                     related information, such as per-person ventilation rates when asked
                     for air changes per hour)
  false refusals     answerable questions declined in the same sense
  faithfulness       share of the answer's claims supported by the excerpts it was given
  correctness        whether the answer gives the facts in the reference answer:
                     full = 1, partial = 0.5, none = 0 (NOT_FOUND on an answerable question = 0)

The judge is the same model as the generator, which may favour its own answers. Judged
scores are for comparing configurations, not absolute truth; check samples by hand.
"""

from __future__ import annotations

import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Literal

from pydantic import BaseModel, Field

from guidesearch.generate import (
    Answer,
    Citation,
    Generator,
    excerpt_context,
    excerpt_title,
)
from guidesearch.golden import Question, is_relevant
from guidesearch.models import Chunk, Document

# The judge is Opus regardless of which model wrote the answers.
JUDGE_MODEL = "claude-opus-5-5"

# USD per million tokens (input, output)
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def _cost(model: str, tokens_in: int, tokens_out: int) -> float:
    price_in, price_out = PRICES.get(model, PRICES[JUDGE_MODEL])
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


COVERAGE_SCORE = {"full": 1.0, "partial": 0.5, "none": 0.0}

JUDGE_PROMPT = """\
You are checking an answer produced by a question-answering system over UK care home \
infection control and ventilation guidance. Judge only what is written; do not use your \
own knowledge of the guidance. The system saw the same excerpts, including each one's \
title, publisher and last-updated date, so the answer may rely on those too. Citation \
markers have been removed from the answer.

<question>{question}</question>

<excerpts>
{excerpts}
</excerpts>

<answer>
{answer}
</answer>

<reference_answer>
{reference}
</reference_answer>

1. Split the answer into its individual factual claims. Skip statements about what the \
excerpts do or do not cover. For each claim, decide whether the excerpts support it. A \
claim is supported only if an excerpt states it or it follows directly; a plausible claim \
that no excerpt states is not supported.

2. Decide whether the answer declines: it says the guidance does not answer the question \
that was asked, even if it then gives related information. An answer that answers part \
of the question and says another part is not covered does not decline.

3. Compare the answer with the reference answer, which a person wrote from the full \
guidance. reference_coverage is "full" if the answer gives every key fact in the reference \
(extra correct detail is fine), "partial" if it gives some, and "none" if it gives none or \
contradicts it. Set contradicts_reference if the answer states anything that conflicts \
with the reference."""


class Claim(BaseModel):
    claim: str
    supported: bool


class Judgement(BaseModel):
    claims: list[Claim]
    declines: bool
    reference_coverage: Literal["full", "partial", "none"]
    contradicts_reference: bool
    notes: str = Field(description="One sentence on the main problem, or empty")


@dataclass
class QuestionEval:
    id: str
    type: str
    answerable: bool
    answer: Answer
    citation_recall: float | None  # answerable only
    judgement: Judgement | None  # found answers only
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0

    @property
    def faithfulness(self) -> float | None:
        if not self.judgement or not self.judgement.claims:
            return None
        claims = self.judgement.claims
        return sum(c.supported for c in claims) / len(claims)

    @property
    def declined(self) -> bool:
        return not self.answer.found or bool(self.judgement and self.judgement.declines)

    @property
    def correctness(self) -> float | None:
        if not self.answerable:
            return None
        if self.declined or not self.judgement:
            return 0.0
        return COVERAGE_SCORE[self.judgement.reference_coverage]

    def to_dict(self) -> dict:
        a = self.answer
        return {
            "id": self.id,
            "type": self.type,
            "found": a.found,
            "declined": self.declined,
            "answer": a.text,
            "sources": [asdict(s) for s in a.sources],
            "retrieved": a.retrieved,
            "citation_recall": self.citation_recall,
            "faithfulness": self.faithfulness,
            "correctness": self.correctness,
            "judgement": self.judgement.model_dump() if self.judgement else None,
            "model": a.model,
            "tokens": {
                "generation": [a.input_tokens, a.output_tokens],
                "judge": [self.judge_input_tokens, self.judge_output_tokens],
            },
            "latency_ms": {
                "retrieval": round(a.retrieval_ms),
                "generation": round(a.generation_ms),
            },
        }


def citation_recall(question: Question, answer: Answer) -> float:
    cited = [
        Chunk(f"cit{i}", c.doc_id, "citation", c.start, c.end, "", [], None, None)
        for i, c in enumerate(answer.citations)
    ]
    hits = sum(any(is_relevant(c, ev) for c in cited) for ev in question.evidence)
    return hits / len(question.evidence)


def judge(
    client, question: Question, answer: Answer, chunks: dict[str, Chunk], docs: dict[str, Document]
):
    excerpts = []
    for i, cid in enumerate(answer.retrieved, start=1):
        chunk = chunks[cid]
        doc = docs[chunk.doc_id]
        excerpts.append(
            f'<excerpt index="{i}" title="{excerpt_title(chunk, doc)}">\n'
            f"{excerpt_context(doc)}\n\n{chunk.text}\n</excerpt>"
        )
    reference = question.reference_answer or "The guidance does not answer this question."
    prompt = JUDGE_PROMPT.format(
        question=question.question,
        excerpts="\n\n".join(excerpts),
        answer=re.sub(r"\[\d+\]", "", answer.text),
        reference=reference,
    )
    response = client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=16000,
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": prompt}],
        output_format=Judgement,
    )
    return response.parsed_output, response.usage.input_tokens, response.usage.output_tokens


def _judged(client, q: Question, answer: Answer, chunks, docs, log) -> QuestionEval:
    result = QuestionEval(
        id=q.id,
        type=q.type,
        answerable=q.answerable,
        answer=answer,
        citation_recall=citation_recall(q, answer) if q.answerable else None,
        judgement=None,
    )
    if answer.found:
        result.judgement, result.judge_input_tokens, result.judge_output_tokens = judge(
            client, q, answer, chunks, docs
        )
    log(f"  {q.id:<4} {'found' if answer.found else 'NOT_FOUND':<9} {q.type}")
    return result


def answer_from_saved(question: Question, row: dict) -> Answer:
    """Rebuild an Answer from a saved results row, for re-judging without regenerating.
    Saved rows keep unique cited passages only, which is all citation recall needs."""
    sources = [Citation(**s) for s in row["sources"]]
    gen_in, gen_out = row["tokens"]["generation"]
    return Answer(
        question=question.question,
        text=row["answer"],
        found=row["found"],
        citations=sources,
        sources=sources,
        retrieved=row["retrieved"],
        model=row["model"],
        stop_reason=None,
        input_tokens=gen_in,
        output_tokens=gen_out,
        retrieval_ms=row["latency_ms"]["retrieval"],
        generation_ms=row["latency_ms"]["generation"],
    )


def rejudge(
    generator: Generator, questions: list[Question], saved: dict, workers: int = 4, log=print
) -> list[QuestionEval]:
    rows = {r["id"]: r for r in saved["questions"]}
    missing = [q.id for q in questions if q.id not in rows]
    if missing:
        raise ValueError(f"no saved answers for: {', '.join(missing)}")

    def run(q: Question) -> QuestionEval:
        answer = answer_from_saved(q, rows[q.id])
        return _judged(generator.client, q, answer, generator.by_id, generator.docs, log)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, questions))


def evaluate_answers(
    generator: Generator, questions: list[Question], workers: int = 4, log=print
) -> list[QuestionEval]:
    """Retrieve sequentially (the local models are not shared across threads), then
    generate and judge in parallel."""
    retrieved = []
    for q in questions:
        t0 = time.perf_counter()
        ids = generator.retriever.search(q.question, generator.top_k)
        retrieved.append((ids, (time.perf_counter() - t0) * 1000))

    def run(item: tuple[Question, tuple[list[str], float]]) -> QuestionEval:
        q, (ids, retrieval_ms) = item
        answer = generator.generate(q.question, ids, retrieval_ms)
        return _judged(generator.client, q, answer, generator.by_id, generator.docs, log)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, zip(questions, retrieved, strict=True)))


def summarise(results: list[QuestionEval]) -> dict:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    found = [r for r in results if r.answer.found]
    faithful = [r.faithfulness for r in found if r.faithfulness is not None]

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.fmean(xs), 6) if xs else None

    gen_in = sum(r.answer.input_tokens for r in results)
    gen_out = sum(r.answer.output_tokens for r in results)
    judge_in = sum(r.judge_input_tokens for r in results)
    judge_out = sum(r.judge_output_tokens for r in results)
    by_type = {}
    for t in sorted({r.type for r in answerable}):
        rows = [r for r in answerable if r.type == t]
        by_type[t] = {
            "n": len(rows),
            "correctness": mean(r.correctness for r in rows),
            "citation_recall": mean(r.citation_recall for r in rows),
        }
    return {
        "questions": len(results),
        "refusal_accuracy": mean(r.declined for r in unanswerable),
        "strict_refusal_accuracy": mean(not r.answer.found for r in unanswerable),
        "false_refusal_rate": mean(r.declined for r in answerable),
        "correctness": mean(r.correctness for r in answerable),
        "citation_recall": mean(r.citation_recall for r in answerable),
        "faithfulness": mean(faithful),
        "fully_faithful_share": mean(f == 1.0 for f in faithful),
        "contradictions": sum(
            bool(r.judgement and r.judgement.contradicts_reference) for r in answerable
        ),
        "by_type": by_type,
        "latency_p50_ms": {
            "retrieval": round(statistics.median(r.answer.retrieval_ms for r in results)),
            "generation": round(statistics.median(r.answer.generation_ms for r in results)),
        },
        "tokens": {"generation": [gen_in, gen_out], "judge": [judge_in, judge_out]},
        "cost_usd": {
            "generation": round(
                sum(
                    _cost(r.answer.model, r.answer.input_tokens, r.answer.output_tokens)
                    for r in results
                ),
                3,
            ),
            "judge": round(_cost(JUDGE_MODEL, judge_in, judge_out), 3),
        },
    }
