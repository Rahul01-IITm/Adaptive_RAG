"""Retrieval metrics. Pure functions, no LLM, so they're free, instant and deterministic.

For one question with gold spans G and ranked retrieved chunks C1..Ck:

  hit@k     1 if ANY of C1..Ck is relevant to ANY gold span, else 0.
            "Did the right evidence make it into the prompt at all?"
  recall@k  fraction of gold spans covered by at least one of C1..Ck.
            Matters for comparative questions that need evidence from 4 contracts:
            finding 1 of 4 is a hit, but recall is only 0.25.
  MRR       1 / rank of the first relevant chunk (0 if none). Rewards ranking the
            right evidence *first*. LLMs pay most attention to early passages.
  doc_recall@k  fraction of gold documents that appear in C1..Ck at all.
"""

from statistics import mean

from adaptive_rag.evaluation.dataset import EvalQuestion
from adaptive_rag.evaluation.matching import is_relevant
from adaptive_rag.schema import RetrievedChunk


def relevance_matrix(q: EvalQuestion, retrieved: list[RetrievedChunk]) -> list[list[bool]]:
    """rel[i][j] = retrieved chunk i is relevant to gold span j."""
    return [[is_relevant(r.chunk.doc_id, r.chunk.text, g.doc_id, g.text) for g in q.gold] for r in retrieved]


def retrieval_scores(q: EvalQuestion, retrieved: list[RetrievedChunk]) -> dict[str, float]:
    if not q.gold:
        return {}
    rel = relevance_matrix(q, retrieved)
    chunk_hit = [any(row) for row in rel]
    first = next((i for i, h in enumerate(chunk_hit) if h), None)
    gold_docs = {g.doc_id for g in q.gold}
    got_docs = {r.chunk.doc_id for r in retrieved}
    return {
        "hit": float(first is not None),
        "recall": mean(any(rel[i][j] for i in range(len(rel))) for j in range(len(q.gold))) if rel else 0.0,
        "mrr": 0.0 if first is None else 1.0 / (first + 1),
        "doc_recall": len(gold_docs & got_docs) / len(gold_docs),
    }


def relevant_ranks(q: EvalQuestion, retrieved: list[RetrievedChunk]) -> list[int]:
    """1-based ranks of relevant chunks. Stored per question, useful for debugging."""
    return [i + 1 for i, row in enumerate(relevance_matrix(q, retrieved)) if any(row)]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)
