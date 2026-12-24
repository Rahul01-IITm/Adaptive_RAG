"""Test doubles, so unit tests need no model download, network, or API key."""

import hashlib
import math
import re

import pytest

from adaptive_rag.retrieval.vector_store import QdrantVectorStore, make_client


class HashEmbedder:
    """Bag-of-words hashed into a fixed-size vector. Shared words -> similar
    vectors, which is enough to test the plumbing deterministically."""

    dim = 64
    stopwords = frozenset("a an the of to is and or by in on for this that which how what".split())

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"[a-z]+", text.lower()):
            if tok in self.stopwords:
                continue
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class HashSparseEmbedder:
    """Term counts with hashed term ids: a stand-in for fastembed's Qdrant/bm25."""

    def _vec(self, text: str):
        counts: dict[int, float] = {}
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in HashEmbedder.stopwords:
                continue
            i = int(hashlib.md5(tok.encode()).hexdigest(), 16) % 100_000
            counts[i] = counts.get(i, 0.0) + 1.0
        return list(counts), list(counts.values())

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        idx, _ = self._vec(text)
        return idx, [1.0] * len(idx)


class OverlapReranker:
    """Fake cross-encoder: score = number of distinct query words in the text."""

    def __init__(self):
        self.calls = 0

    def score(self, query, texts):
        self.calls += 1
        q = set(re.findall(r"[a-z0-9]+", query.lower())) - HashEmbedder.stopwords
        return [float(len(q & set(re.findall(r"[a-z0-9]+", t.lower())))) for t in texts]


class FakeLLM:
    def __init__(self, reply: str = "The term is five years [1]."):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user, model=None, temperature=0.0):
        self.calls.append((system, user))
        return self.reply


@pytest.fixture
def store():
    s = QdrantVectorStore(make_client(":memory:"), "test", HashEmbedder())
    s.recreate()
    return s


@pytest.fixture
def hybrid_store():
    s = QdrantVectorStore(make_client(":memory:"), "test_hybrid", HashEmbedder(), HashSparseEmbedder())
    s.recreate()
    return s
