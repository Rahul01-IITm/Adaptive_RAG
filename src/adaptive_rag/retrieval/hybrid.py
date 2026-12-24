"""Hybrid retrieval with Reciprocal Rank Fusion (RRF).

Dense and BM25 scores live on different scales (cosine ~0.5-0.9, BM25 ~0-40), so
adding them directly lets one dominate. RRF ignores the scores and fuses *ranks*:

    rrf(chunk) = sum over retrievers of  1 / (k + rank_in_that_retriever)

A chunk ranked high by either retriever gets a good fused score, and one ranked
decently by both beats one ranked well by only one. k (60 in the original paper,
Cormack et al. 2009) damps the gap between rank 1 and rank 2, so a single
retriever's top hit cannot overrule everything else.
"""

from typing import Protocol

from adaptive_rag.schema import RetrievedChunk


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[RetrievedChunk]: ...


def rrf(ranked_lists: list[list[RetrievedChunk]], k: int = 60, weights: list[float] | None = None):
    """Fuse ranked lists. Returns (chunk, fused_score) pairs, best first."""
    weights = weights or [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    best: dict[str, RetrievedChunk] = {}
    for lst, w in zip(ranked_lists, weights, strict=True):
        for rank, rc in enumerate(lst, start=1):
            cid = rc.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
            best.setdefault(cid, rc)
    order = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [(best[cid], scores[cid]) for cid in order]


class HybridRetriever:
    """Ask every retriever for `fetch_k` candidates, fuse with RRF, keep the top k."""

    def __init__(
        self,
        retrievers: list[Retriever],
        fetch_k: int = 20,
        rrf_k: int = 60,
        weights: list[float] | None = None,
        name: str = "hybrid",
    ):
        self.retrievers = retrievers
        self.fetch_k = fetch_k
        self.rrf_k = rrf_k
        self.weights = weights
        self.name = name

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[RetrievedChunk]:
        lists = [r.search(query, k=self.fetch_k, doc_id=doc_id) for r in self.retrievers]
        fused = rrf(lists, k=self.rrf_k, weights=self.weights)[:k]
        return [RetrievedChunk(chunk=rc.chunk, score=s, retriever=self.name) for rc, s in fused]
