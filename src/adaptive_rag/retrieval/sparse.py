"""Sparse (keyword) vectors for Qdrant: BM25 computed by fastembed, scored by Qdrant.

A sparse vector has one dimension per vocabulary term, and almost all of them are 0.
fastembed's `Qdrant/bm25` turns a chunk into {term_id: BM25 term-frequency weight}.
The IDF half of BM25 depends on the whole corpus, so Qdrant computes it at query
time (`Modifier.IDF` on the collection). That split means new chunks can be added
without recomputing every other chunk's vector.
"""

from typing import Protocol

from fastembed import SparseTextEmbedding

SparseVec = tuple[list[int], list[float]]  # (indices, values)


class SparseEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[SparseVec]: ...
    def embed_query(self, text: str) -> SparseVec: ...


class FastEmbedSparse:
    def __init__(self, model_name: str = "Qdrant/bm25", avg_len: float = 256.0, cache_dir=None):
        # avg_len is BM25's average document length (in tokens) used for length normalization.
        self.model = SparseTextEmbedding(
            model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None, avg_len=avg_len
        )

    def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        return [(e.indices.tolist(), e.values.tolist()) for e in self.model.embed(texts)]

    def embed_query(self, text: str) -> SparseVec:
        e = next(iter(self.model.query_embed(text)))
        return e.indices.tolist(), e.values.tolist()
