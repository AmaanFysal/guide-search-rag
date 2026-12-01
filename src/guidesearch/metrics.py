"""Retrieval metrics over a ranked list of chunk ids.

A question has one or more pieces of evidence, each given as the set of chunk ids that
satisfy it (see golden.relevant_chunk_ids). Metrics are defined per evidence piece, not
per chunk, so a fact that happens to span two overlapping chunks is not counted twice.

recall@k   share of evidence pieces satisfied by at least one chunk in the top k.
mrr@k      1 / rank of the first chunk that satisfies any evidence piece (0 if none in top k).
ndcg@k     a chunk gains 1 for each evidence piece it satisfies that was not already
           satisfied higher up; the ideal ranking satisfies one new piece per position.
           Capped at 1 for the rare chunk that satisfies two pieces at once.
"""

from __future__ import annotations

import math


def recall_at_k(ranked: list[str], evidence: list[set[str]], k: int) -> float:
    top = set(ranked[:k])
    return sum(bool(ids & top) for ids in evidence) / len(evidence)


def mrr_at_k(ranked: list[str], evidence: list[set[str]], k: int) -> float:
    relevant = set().union(*evidence)
    for rank, cid in enumerate(ranked[:k], start=1):
        if cid in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], evidence: list[set[str]], k: int) -> float:
    remaining = list(evidence)
    dcg = 0.0
    for rank, cid in enumerate(ranked[:k], start=1):
        hits = [ids for ids in remaining if cid in ids]
        for ids in hits:
            remaining.remove(ids)
        dcg += len(hits) / math.log2(rank + 1)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(evidence), k) + 1))
    return min(dcg / ideal, 1.0)
