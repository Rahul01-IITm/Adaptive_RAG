import pytest

from adaptive_rag.pipelines.rag import RetrieverRAG
from adaptive_rag.retrieval.bm25 import BM25Retriever, tokenize
from adaptive_rag.retrieval.factory import RETRIEVERS, build_retriever
from adaptive_rag.retrieval.hybrid import HybridRetriever, rrf
from adaptive_rag.schema import Chunk, RetrievedChunk
from tests.conftest import FakeLLM


def _chunk(i: int, text: str, doc: str = "acme") -> Chunk:
    return Chunk(
        chunk_id=f"{doc}::{i}", doc_id=doc, doc_title=f"{doc} - License", section="",
        page_start=i, page_end=i, text=text,
    )  # fmt: skip


CHUNKS = [
    _chunk(1, "This agreement has an initial term of five years and renews automatically."),
    _chunk(2, "This agreement is governed by the laws of the State of Delaware."),
    _chunk(3, "Licensee shall pay royalties of ten percent of net sales quarterly."),
    _chunk(4, "Licensor grants most favored nation pricing under Section 7.2."),
    _chunk(9, "Governed by the laws of New York.", doc="other"),
]


def _rc(cid: str) -> RetrievedChunk:
    return RetrievedChunk(chunk=_chunk(int(cid), f"text {cid}"), score=0.0, retriever="x")


# --- tokenizer -----------------------------------------------------------------


def test_tokenize_stems_drops_stopwords_keeps_section_numbers():
    toks = tokenize("The Licensee's terminating rights under Section 7.2")
    assert "the" not in toks
    assert "7.2" in toks
    assert tokenize("terminating") == tokenize("terminates")  # both stem to "termin"


def test_tokenize_keeps_negation():
    assert "not" in tokenize("Licensee shall not assign")


# --- RRF -----------------------------------------------------------------------


def test_rrf_math():
    fused = dict((rc.chunk.chunk_id, s) for rc, s in rrf([[_rc("1"), _rc("2")], [_rc("2"), _rc("3")]], k=60))
    assert fused["acme::2"] == pytest.approx(1 / 62 + 1 / 61)  # rank 2 in list A, rank 1 in list B
    assert fused["acme::1"] == pytest.approx(1 / 61)
    assert fused["acme::3"] == pytest.approx(1 / 62)


def test_rrf_prefers_agreement_between_retrievers():
    order = [rc.chunk.chunk_id for rc, _ in rrf([[_rc("1"), _rc("2")], [_rc("3"), _rc("2")]])]
    assert order[0] == "acme::2"  # 2nd in both beats 1st in only one


def test_rrf_weights():
    order = [rc.chunk.chunk_id for rc, _ in rrf([[_rc("1")], [_rc("3")]], weights=[1.0, 2.0])]
    assert order == ["acme::3", "acme::1"]


# --- BM25 ------------------------------------------------------------------------


def test_bm25_finds_exact_term():
    hits = BM25Retriever(CHUNKS).search("most favored nation", k=3)
    assert hits[0].chunk.chunk_id == "acme::4"
    assert hits[0].retriever == "bm25"


def test_bm25_returns_nothing_without_term_overlap():
    assert BM25Retriever(CHUNKS).search("cryptocurrency blockchain", k=3) == []


def test_bm25_doc_filter():
    hits = BM25Retriever(CHUNKS).search("governed laws", k=5, doc_id="other")
    assert [h.chunk.doc_id for h in hits] == ["other"]


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25Retriever([])


# --- Qdrant sparse + native hybrid ---------------------------------------------------


def test_sparse_search(hybrid_store):
    hybrid_store.upsert(CHUNKS)
    hits = hybrid_store.search_sparse("royalties net sales", k=2)
    assert hits[0].chunk.chunk_id == "acme::3"
    assert hits[0].retriever == "sparse"


def test_native_hybrid_search(hybrid_store):
    hybrid_store.upsert(CHUNKS)
    hits = hybrid_store.search_hybrid("Delaware governing laws", k=3, fetch_k=5)
    assert hits[0].chunk.chunk_id == "acme::2"
    assert len({h.chunk.chunk_id for h in hits}) == len(hits)  # fused, no duplicates


def test_sparse_unavailable_without_sparse_embedder(store):
    store.upsert(CHUNKS)
    with pytest.raises(RuntimeError):
        store.search_sparse("anything")


def test_all_chunks_roundtrip(hybrid_store):
    hybrid_store.upsert(CHUNKS)
    assert {c.chunk_id for c in hybrid_store.all_chunks(batch=2)} == {c.chunk_id for c in CHUNKS}


# --- client-side hybrid + factory + pipeline -------------------------------------------


def test_hybrid_retriever_dedupes_and_truncates(hybrid_store):
    hybrid_store.upsert(CHUNKS)
    h = HybridRetriever([build_retriever("vector", hybrid_store), BM25Retriever(CHUNKS)], fetch_k=5)
    hits = h.search("laws governing the agreement", k=3)
    assert len(hits) == 3
    assert len({x.chunk.chunk_id for x in hits}) == 3
    assert all(x.retriever == "hybrid" for x in hits)


@pytest.mark.parametrize("name", RETRIEVERS)
def test_factory_builds_every_retriever(hybrid_store, name):
    hybrid_store.upsert(CHUNKS)
    r = build_retriever(name, hybrid_store, fetch_k=5)
    assert r.name == name
    assert r.search("royalties on net sales", k=2)


def test_factory_rejects_unknown(hybrid_store):
    with pytest.raises(ValueError):
        build_retriever("magic", hybrid_store)


def test_retriever_rag_answers_with_citations(hybrid_store):
    hybrid_store.upsert(CHUNKS)
    rag = RetrieverRAG(build_retriever("hybrid", hybrid_store), FakeLLM("Ten percent [1]."), top_k=2)
    ans = rag.answer("What royalty rate applies to net sales?")
    assert ans.pipeline == "hybrid"
    assert ans.citations == [1]
    assert len(ans.contexts) == 2
