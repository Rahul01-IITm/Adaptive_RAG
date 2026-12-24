from adaptive_rag.retrieval.rerank import RerankingRetriever
from adaptive_rag.schema import Chunk, RetrievedChunk
from tests.conftest import OverlapReranker


def _rc(i: int, text: str) -> RetrievedChunk:
    c = Chunk(chunk_id=f"d::{i}", doc_id="d", doc_title="", section="", page_start=1, page_end=1, text=text)
    return RetrievedChunk(chunk=c, score=1.0 / i, retriever="fake")


class ListRetriever:
    """First stage that returns a fixed, deliberately badly ordered list."""

    name = "fake"

    def __init__(self, items):
        self.items = items
        self.asked_k = None

    def search(self, query, k=5, doc_id=None):
        self.asked_k = k
        return self.items[:k]


ITEMS = [
    _rc(1, "Payment terms are net thirty days."),
    _rc(2, "Notices must be in writing."),
    _rc(3, "Licensee shall not engage in any competing business during the term."),
    _rc(4, "Confidential information must be protected."),
]


def test_rerank_reorders_and_truncates():
    base = ListRetriever(ITEMS)
    r = RerankingRetriever(base, OverlapReranker(), fetch_k=4)
    hits = r.search("may licensee engage in a competing business", k=2)
    assert hits[0].chunk.chunk_id == "d::3"  # was rank 3 in the first stage
    assert len(hits) == 2
    assert hits[0].retriever == "fake+rerank"
    assert hits[0].score >= hits[1].score


def test_rerank_fetches_wide_from_first_stage():
    base = ListRetriever(ITEMS)
    RerankingRetriever(base, OverlapReranker(), fetch_k=20).search("payment", k=1)
    assert base.asked_k == 20  # reranker sees 20 candidates even though only 1 is returned


def test_rerank_empty_first_stage_skips_model():
    reranker = OverlapReranker()
    assert RerankingRetriever(ListRetriever([]), reranker).search("anything") == []
    assert reranker.calls == 0


def test_rerank_wraps_real_store(hybrid_store):
    from adaptive_rag.retrieval.factory import build_retriever
    from tests.test_hybrid import CHUNKS

    hybrid_store.upsert(CHUNKS)
    r = RerankingRetriever(build_retriever("hybrid_qdrant", hybrid_store, fetch_k=5), OverlapReranker(), 5)
    hits = r.search("royalties of ten percent of net sales", k=1)
    assert hits[0].chunk.chunk_id == "acme::3"
    assert r.name == "hybrid_qdrant+rerank"
