"""RAG with a pluggable retriever: same prompt and generation as the baseline, only
retrieval differs. Keeping everything else identical is what makes an eval
difference attributable to the retriever.
"""

import time

from adaptive_rag.llm import LLM
from adaptive_rag.pipelines.baseline import SYSTEM_PROMPT, format_context, parse_citations
from adaptive_rag.retrieval.hybrid import Retriever
from adaptive_rag.schema import Answer, RetrievedChunk


class RetrieverRAG:
    def __init__(self, retriever: Retriever, llm: LLM | None, top_k: int = 5, model: str | None = None):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.model = model
        self.name = retriever.name

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        return self.retriever.search(question, k=self.top_k)

    def answer(self, question: str) -> Answer:
        if self.llm is None:
            raise RuntimeError("No LLM configured (set OPENROUTER_API_KEY).")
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
