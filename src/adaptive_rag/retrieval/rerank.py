"""Cross-encoder reranking: retrieve wide (top-20), then re-score precisely and keep the top 5.

Bi-encoder (our embeddings): query and chunk are embedded *separately*, compared by cosine.
  Fast (chunk vectors are precomputed), but the model never sees the two texts together.
Cross-encoder (reranker): query and chunk go through the transformer *together* as one
  input, so attention can match "non-compete" in the query against "shall not engage in a
  competing business" in the chunk. Much more accurate, but there is nothing to precompute:
  one forward pass per (query, chunk) pair at query time. Too slow for 1,135 chunks, fine for 20.

Hence the two-stage design every production search system uses:
  cheap retriever, high recall (fetch_k=20)  ->  expensive reranker, high precision (k=5)
The reranker can only reorder what the first stage found, so first-stage recall@20
sets the ceiling.
"""

from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder

from adaptive_rag.retrieval.bm25 import index_text
from adaptive_rag.retrieval.hybrid import Retriever
from adaptive_rag.schema import RetrievedChunk


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedReranker:
    """bge-reranker-base (ONNX, CPU). Scores are logits: higher = more relevant, not calibrated."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", batch_size: int = 8, cache_dir=None):
        self.model = TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None)
        self.batch_size = batch_size

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, texts, batch_size=self.batch_size)]


class RerankingRetriever:
    """Wraps any retriever: base.search(fetch_k) -> cross-encoder scores -> top k."""

    def __init__(self, base: Retriever, reranker: Reranker, fetch_k: int = 20):
        self.base = base
        self.reranker = reranker
        self.fetch_k = fetch_k
        self.name = f"{base.name}+rerank"

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[RetrievedChunk]:
        candidates = self.base.search(query, k=self.fetch_k, doc_id=doc_id)
        if not candidates:
            return []
        scores = self.reranker.score(query, [index_text(rc.chunk) for rc in candidates])
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)[:k]
        return [RetrievedChunk(chunk=rc.chunk, score=s, retriever=self.name) for rc, s in ranked]
