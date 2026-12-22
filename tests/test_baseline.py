from adaptive_rag.pipelines.baseline import BaselineRAG, format_context, parse_citations
from adaptive_rag.schema import Chunk
from tests.conftest import FakeLLM


def _chunk(i: int, text: str, doc: str = "acme") -> Chunk:
    return Chunk(
        chunk_id=f"{doc}::{i}",
        doc_id=doc,
        doc_title=f"{doc} - License",
        section=f"S{i}",
        page_start=i,
        page_end=i,
        text=text,
    )


CHUNKS = [
    _chunk(1, "This agreement has an initial term of five years and renews automatically."),
    _chunk(2, "This agreement is governed by the laws of the State of Delaware."),
    _chunk(3, "Licensee shall pay royalties of ten percent of net sales quarterly."),
]


def test_vector_search_ranks_relevant_chunk_first(store):
    store.upsert(CHUNKS)
    assert store.count() == 3
    hits = store.search("which state laws govern the agreement", k=2)
    assert hits[0].chunk.chunk_id == "acme::2"
    assert hits[0].retriever == "vector"


def test_reingest_is_idempotent(store):
    store.upsert(CHUNKS)
    store.upsert(CHUNKS)
    assert store.count() == 3


def test_search_can_filter_by_document(store):
    store.upsert(CHUNKS + [_chunk(9, "Governed by the laws of New York.", doc="other")])
    hits = store.search("governing law", k=5, doc_id="other")
    assert {h.chunk.doc_id for h in hits} == {"other"}


def test_parse_citations_dedupes_and_drops_out_of_range():
    assert parse_citations("A [2] B [1][2] C [9] D [0]", n_contexts=3) == [2, 1]


def test_format_context_numbers_and_labels():
    from adaptive_rag.schema import RetrievedChunk

    out = format_context([RetrievedChunk(chunk=CHUNKS[0], score=0.9, retriever="vector")])
    assert out.startswith("[1] (acme - License | S1 | p.1)")


def test_baseline_end_to_end(store):
    store.upsert(CHUNKS)
    llm = FakeLLM("The initial term is five years [1].")
    ans = BaselineRAG(store, llm, top_k=2).answer("How long is the term of the agreement?")
    assert ans.citations == [1]
    assert ans.contexts[0].chunk.chunk_id == "acme::1"
    assert "Question: How long is the term" in llm.calls[0][1]
    assert ans.pipeline == "baseline" and ans.latency_ms >= 0
