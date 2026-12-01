"""Retrieval evaluation: run a retriever over the answerable golden questions and score it."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from guidesearch.golden import Question, relevant_chunk_ids
from guidesearch.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from guidesearch.models import Chunk
from guidesearch.retrieve import Retriever

DEPTH = 20  # candidates passed on to the re-ranker in the full pipeline


@dataclass
class QuestionResult:
    id: str
    type: str
    ranked: list[str]
    metrics: dict[str, float]
    latency_ms: float
    missed: list[int] = field(default_factory=list)  # evidence indexes not in the top DEPTH


@dataclass
class RunResult:
    strategy: str
    retriever: str
    questions: list[QuestionResult]

    def mean(self, metric: str, qtype: str | None = None) -> float:
        rows = [q for q in self.questions if qtype is None or q.type == qtype]
        return statistics.fmean(q.metrics[metric] for q in rows)

    @property
    def latency_p50_ms(self) -> float:
        return statistics.median(q.latency_ms for q in self.questions)

    def to_dict(self) -> dict:
        metrics = self.questions[0].metrics.keys()
        return {
            "strategy": self.strategy,
            "retriever": self.retriever,
            "summary": {m: round(self.mean(m), 6) for m in metrics}
            | {"latency_p50_ms": round(self.latency_p50_ms, 2)},
            "questions": [
                {
                    "id": q.id,
                    "type": q.type,
                    "metrics": {m: round(v, 6) for m, v in q.metrics.items()},
                    "missed_evidence": q.missed,
                    "top5": q.ranked[:5],
                }
                for q in self.questions
            ],
        }


def evaluate(
    retriever: Retriever, strategy: str, questions: list[Question], chunks: list[Chunk]
) -> RunResult:
    results = []
    for q in questions:
        if not q.answerable:
            continue
        evidence = relevant_chunk_ids(q, chunks)
        t0 = time.perf_counter()
        ranked = retriever.search(q.question, DEPTH)
        latency = (time.perf_counter() - t0) * 1000
        metrics = {
            "recall@5": recall_at_k(ranked, evidence, 5),
            "recall@20": recall_at_k(ranked, evidence, 20),
            "mrr@10": mrr_at_k(ranked, evidence, 10),
            "ndcg@10": ndcg_at_k(ranked, evidence, 10),
        }
        missed = [i for i, ids in enumerate(evidence) if not ids & set(ranked)]
        results.append(QuestionResult(q.id, q.type, ranked, metrics, latency, missed))
    return RunResult(strategy, retriever.name, results)
