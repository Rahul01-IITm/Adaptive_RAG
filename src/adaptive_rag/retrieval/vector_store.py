"""Qdrant store: each chunk is one point with a named "dense" vector and, when a sparse
embedder is given, a named "sparse" BM25 vector. Both live on the same point, so
hybrid search is one Qdrant query (prefetch dense + prefetch sparse -> RRF fusion).
"""

import uuid
import warnings
from collections.abc import Iterable

from qdrant_client import QdrantClient, models

from adaptive_rag.retrieval.bm25 import index_text
from adaptive_rag.retrieval.embeddings import Embedder
from adaptive_rag.retrieval.sparse import SparseEmbedder
from adaptive_rag.schema import Chunk, RetrievedChunk

DENSE = "dense"
SPARSE = "sparse"


def make_client(url: str) -> QdrantClient:
    """':memory:' -> in-process (tests), 'http(s)://...' -> server, anything else -> local folder."""
    if url == ":memory:":
        return QdrantClient(location=":memory:")
    if url.startswith(("http://", "https://")):
        return QdrantClient(url=url)
    return QdrantClient(path=url)


def point_id(chunk_id: str) -> str:
    # Qdrant ids must be ints or UUIDs; uuid5 is deterministic, so re-ingesting
    # the same chunk overwrites it instead of duplicating it.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _batched(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class QdrantVectorStore:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        embedder: Embedder,
        sparse_embedder: SparseEmbedder | None = None,
    ):
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self.sparse_embedder = sparse_embedder

    def recreate(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE)
            },
            # IDF is corpus-level, so Qdrant computes it at query time from the stored vectors.
            sparse_vectors_config=(
                {SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)}
                if self.sparse_embedder
                else None
            ),
        )
        # Payload index so we can later filter by document (multi-hop, comparisons).
        with warnings.catch_warnings():  # embedded Qdrant warns that it doesn't need indexes
            warnings.simplefilter("ignore")
            self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        for batch in _batched(chunks, batch_size):
            texts = [self._embed_text(c) for c in batch]
            dense = self.embedder.embed_documents(texts)
            sparse = self.sparse_embedder.embed_documents(texts) if self.sparse_embedder else None
            points = []
            for i, c in enumerate(batch):
                vector: dict = {DENSE: dense[i]}
                if sparse:
                    vector[SPARSE] = models.SparseVector(indices=sparse[i][0], values=sparse[i][1])
                points.append(
                    models.PointStruct(id=point_id(c.chunk_id), vector=vector, payload=c.model_dump())
                )
            self.client.upsert(self.collection, points=points)

    @staticmethod
    def _filter(doc_id: str | None) -> models.Filter | None:
        if not doc_id:
            return None
        return models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        )

    @staticmethod
    def _wrap(points, retriever: str) -> list[RetrievedChunk]:
        return [RetrievedChunk(chunk=Chunk(**p.payload), score=p.score, retriever=retriever) for p in points]

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[RetrievedChunk]:
        """Dense (embedding) search. Used by the frozen baseline."""
        res = self.client.query_points(
            self.collection,
            query=self.embedder.embed_query(query),
            using=DENSE,
            limit=k,
            query_filter=self._filter(doc_id),
            with_payload=True,
        )
        return self._wrap(res.points, "vector")

    def _sparse_query(self, query: str) -> models.SparseVector:
        if not self.sparse_embedder:
            raise RuntimeError("This store has no sparse embedder; sparse/hybrid search is unavailable.")
        idx, val = self.sparse_embedder.embed_query(query)
        return models.SparseVector(indices=idx, values=val)

    def search_sparse(self, query: str, k: int = 5, doc_id: str | None = None) -> list[RetrievedChunk]:
        """BM25 keyword search, scored inside Qdrant."""
        res = self.client.query_points(
            self.collection,
            query=self._sparse_query(query),
            using=SPARSE,
            limit=k,
            query_filter=self._filter(doc_id),
            with_payload=True,
        )
        return self._wrap(res.points, "sparse")

    def search_hybrid(
        self, query: str, k: int = 5, fetch_k: int = 20, rrf_k: int = 60, doc_id: str | None = None
    ) -> list[RetrievedChunk]:
        """Server-side hybrid: dense top-fetch_k + sparse top-fetch_k, fused by Qdrant's RRF.

        rrf_k is passed explicitly: Qdrant's default is k=2 (not the paper's 60), which
        makes the top rank of each list count much more. Same knob as HybridRetriever.
        """
        flt = self._filter(doc_id)
        res = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(
                    query=self.embedder.embed_query(query), using=DENSE, limit=fetch_k, filter=flt
                ),
                models.Prefetch(query=self._sparse_query(query), using=SPARSE, limit=fetch_k, filter=flt),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=rrf_k)),
            limit=k,
            with_payload=True,
        )
        return self._wrap(res.points, "hybrid_qdrant")

    def all_chunks(self, batch: int = 512) -> list[Chunk]:
        """Every stored chunk (used to build the in-memory BM25 index without re-parsing PDFs)."""
        out, offset = [], None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=batch, offset=offset, with_payload=True, with_vectors=False
            )
            out += [Chunk(**p.payload) for p in points]
            if offset is None:
                return sorted(out, key=lambda c: c.chunk_id)

    def count(self) -> int:
        return self.client.count(self.collection).count

    @staticmethod
    def _embed_text(c: Chunk) -> str:
        # Prepending title + section gives the embedding context the raw chunk
        # lacks ("this text is from the Termination section of X's agreement").
        # The same text feeds every retriever, so comparisons between them are fair.
        return index_text(c)
