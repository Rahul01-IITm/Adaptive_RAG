"""Data types shared by every pipeline stage."""

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A piece of a document, plus the metadata we need to cite it."""

    chunk_id: str  # stable: f"{doc_id}::{index}"
    doc_id: str
    doc_title: str
    section: str  # nearest heading above the chunk, "" if none
    page_start: int  # 1-based
    page_end: int
    text: str


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    retriever: str  # "vector", "bm25", "hybrid", ... useful when debugging routes


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[int] = Field(default_factory=list)  # 1-based indexes into `contexts`
    contexts: list[RetrievedChunk] = Field(default_factory=list)
    pipeline: str = "baseline"
    latency_ms: float = 0.0
