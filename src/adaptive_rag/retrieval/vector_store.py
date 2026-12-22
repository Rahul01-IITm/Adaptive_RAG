"""Qdrant-backed dense retrieval.

The dense vector is stored under the *name* "dense" (rather than as the single
unnamed vector) so a later stage can add a "sparse" BM25 vector to the same
points and do hybrid search without re-ingesting.
"""

import uuid
import warnings
from collections.abc import Iterable

from qdrant_client import QdrantClient, models

from adaptive_rag.retrieval.embeddings import Embedder
from adaptive_rag.schema import Chunk, RetrievedChunk

DENSE = "dense"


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
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder):
        self.client = client
        self.collection = collection
        self.embedder = embedder

    def recreate(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE)
            },
        )
        # Payload index so we can later filter by document (multi-hop, comparisons).
        with warnings.catch_warnings():  # embedded Qdrant warns that it doesn't need indexes
            warnings.simplefilter("ignore")
            self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        for batch in _batched(chunks, batch_size):
            vectors = self.embedder.embed_documents([self._embed_text(c) for c in batch])
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(id=point_id(c.chunk_id), vector={DENSE: v}, payload=c.model_dump())
                    for c, v in zip(batch, vectors, strict=True)
                ],
            )

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[RetrievedChunk]:
        flt = None
        if doc_id:
            flt = models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
        res = self.client.query_points(
            self.collection,
            query=self.embedder.embed_query(query),
            using=DENSE,
            limit=k,
            query_filter=flt,
            with_payload=True,
        )
        return [
            RetrievedChunk(chunk=Chunk(**p.payload), score=p.score, retriever="vector") for p in res.points
        ]

    def count(self) -> int:
        return self.client.count(self.collection).count

    @staticmethod
    def _embed_text(c: Chunk) -> str:
        # Prepending title + section gives the embedding context the raw chunk
        # lacks ("this text is from the Termination section of X's agreement").
        header = " | ".join(x for x in (c.doc_title, c.section) if x)
        return f"{header}\n{c.text}"
