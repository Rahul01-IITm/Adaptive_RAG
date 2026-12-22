# AdaptiveRAG

Query-adaptive retrieval-augmented generation over legal contracts ([CUAD](https://www.atticusprojectai.org/cuad)).
Instead of one fixed retrieve-then-answer path, AdaptiveRAG classifies each question, routes it to the retrieval
strategy that fits (vector, BM25, hybrid, decomposition, multi-hop), grades the evidence, retries with a rewritten
query when the evidence is weak, and abstains rather than guess. Every change is measured against a frozen plain-RAG baseline.

> Status: **Stage 1: plain RAG baseline** ✅. See the roadmap in [CLAUDE.md](CLAUDE.md).

## Quickstart

```bash
uv sync
cp .env.example .env            # add your OPENROUTER_API_KEY
docker compose up -d            # Qdrant on :6333 (dashboard: http://localhost:6333/dashboard)

uv run arag download            # 20 CUAD contracts (5 categories x 4) + expert annotations
uv run arag ingest              # parse -> chunk -> embed -> Qdrant
uv run arag ask "What is the governing law of the Franchise agreements?" --context

uv run pytest                   # unit tests: no network, no API key needed
```

No Docker? Set `QDRANT_URL=data/qdrant_local` in `.env` to run Qdrant embedded in-process.

## Architecture (so far)

```
PDF ──PyMuPDF──> pages ──section-aware chunker──> chunks{doc, section, pages}
                                                      │ bge-small-en-v1.5 (fastembed / ONNX)
                                                      ▼
question ──embed──> Qdrant top-k (cosine) ──> numbered context ──LLM (OpenRouter)──> cited answer
```

| Module | Responsibility |
|---|---|
| `ingest/parse.py` | PDF → per-page text |
| `ingest/chunk.py` | heading detection, small-section merging, overlapping windows, page tracking |
| `retrieval/embeddings.py` | bi-encoder embeddings |
| `retrieval/vector_store.py` | Qdrant collection (named `dense` vector, ready for hybrid), search with doc filter |
| `llm.py` | OpenRouter via OpenAI SDK |
| `pipelines/baseline.py` | the frozen plain-RAG baseline |
