"""Dense embeddings (bi-encoder).

A bi-encoder embeds the query and each chunk *independently* into vectors;
relevance = cosine similarity. That independence is what makes it fast (chunk
vectors are precomputed at ingest time) and also what limits it: the model never
sees query and chunk together. The cross-encoder reranker in a later stage fixes
that, at a higher cost per pair.
"""

from typing import Protocol

from fastembed import TextEmbedding


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """bge-small-en-v1.5 via ONNX: no PyTorch, runs fine on a laptop CPU."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32, cache_dir=None):
        self.model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None)
        self.batch_size = batch_size
        self.dim = len(next(iter(self.model.embed(["probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()
