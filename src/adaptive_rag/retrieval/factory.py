"""Build a retriever by name, so the CLI/eval can switch strategies with a flag.

vector         dense embeddings only (what the frozen baseline uses)
bm25           rank_bm25 in memory (exact corpus statistics)
sparse         BM25 as Qdrant sparse vectors (scales, filters, lives with the data)
hybrid         vector + bm25, fused client-side with our own RRF
hybrid_qdrant  dense + sparse, fused server-side by Qdrant's RRF (one round trip)
"""

from adaptive_rag.retrieval.bm25 import BM25Retriever
from adaptive_rag.retrieval.hybrid import HybridRetriever, Retriever
from adaptive_rag.retrieval.vector_store import QdrantVectorStore
from adaptive_rag.schema import RetrievedChunk

RETRIEVERS = ("vector", "bm25", "sparse", "hybrid", "hybrid_qdrant")


class _StoreMethod:
    """Adapts one QdrantVectorStore search method to the Retriever protocol."""

    def __init__(self, name: str, fn, **kwargs):
        self.name, self.fn, self.kwargs = name, fn, kwargs

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[RetrievedChunk]:
        return self.fn(query, k=k, doc_id=doc_id, **self.kwargs)


def build_retriever(
    name: str, store: QdrantVectorStore, fetch_k: int = 20, rrf_k: int = 60, bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
) -> Retriever:  # fmt: skip
    if name == "vector":
        return _StoreMethod("vector", store.search)
    if name == "sparse":
        return _StoreMethod("sparse", store.search_sparse)
    if name == "hybrid_qdrant":
        return _StoreMethod("hybrid_qdrant", store.search_hybrid, fetch_k=fetch_k, rrf_k=rrf_k)
    if name in ("bm25", "hybrid"):
        bm25 = BM25Retriever(store.all_chunks(), k1=bm25_k1, b=bm25_b)
        if name == "bm25":
            return bm25
        return HybridRetriever([_StoreMethod("vector", store.search), bm25], fetch_k=fetch_k, rrf_k=rrf_k)
    raise ValueError(f"unknown retriever {name!r}; choose from {RETRIEVERS}")
