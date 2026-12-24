"""Plain RAG: embed the query -> top-k vector search -> answer with citations.

This pipeline stays FIXED for the rest of the project. Every later improvement
(BM25, hybrid, reranking, routing, grading) is measured against it on the same
question set. Without a frozen baseline, "AdaptiveRAG is better" is just a claim.
"""

import re
import time

from adaptive_rag.llm import LLM
from adaptive_rag.retrieval.vector_store import QdrantVectorStore
from adaptive_rag.schema import Answer, RetrievedChunk

SYSTEM_PROMPT = """You answer questions about legal contracts using ONLY the numbered context passages.
Rules:
- Cite every claim with the passage number in square brackets, e.g. [2] or [1][3].
- Quote exact contract language when the question asks for specific terms.
- If the passages do not contain the answer, reply exactly: "I don't know based on the provided contracts."
- Be concise."""

ABSTAIN = "I don't know based on the provided contracts."


def format_context(contexts: list[RetrievedChunk]) -> str:
    blocks = []
    for i, rc in enumerate(contexts, start=1):
        c = rc.chunk
        pages = f"p.{c.page_start}" if c.page_start == c.page_end else f"pp.{c.page_start}-{c.page_end}"
        where = " | ".join(x for x in (c.doc_title, c.section, pages) if x)
        blocks.append(f"[{i}] ({where})\n{c.text}")
    return "\n\n".join(blocks)


def parse_citations(text: str, n_contexts: int) -> list[int]:
    """Valid, de-duplicated citation numbers in order of first appearance."""
    seen: list[int] = []
    for m in re.findall(r"\[(\d+)\]", text):
        i = int(m)
        if 1 <= i <= n_contexts and i not in seen:
            seen.append(i)
    return seen


class BaselineRAG:
    name = "baseline"

    def __init__(self, store: QdrantVectorStore, llm: LLM, top_k: int = 5, model: str | None = None):
        self.store = store
        self.llm = llm
        self.top_k = top_k
        self.model = model

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        return self.store.search(question, k=self.top_k)

    def answer(self, question: str) -> Answer:
        t0 = time.perf_counter()
        contexts = self.retrieve(question)
        user = f"Context passages:\n\n{format_context(contexts)}\n\nQuestion: {question}"
        text = self.llm.complete(SYSTEM_PROMPT, user, model=self.model).strip()
        return Answer(
            question=question,
            answer=text,
            citations=parse_citations(text, len(contexts)),
            contexts=contexts,
            pipeline=self.name,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
