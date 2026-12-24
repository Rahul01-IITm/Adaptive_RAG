# AdaptiveRAG

Query-adaptive retrieval-augmented generation over legal contracts ([CUAD](https://www.atticusprojectai.org/cuad)).
Instead of one fixed retrieve-then-answer path, AdaptiveRAG classifies each question, routes it to the retrieval
strategy that fits (vector, BM25, hybrid, decomposition, multi-hop), grades the evidence, retries with a rewritten
query when the evidence is weak, and abstains rather than guess. Every change is measured against a frozen plain-RAG baseline.

> Status: **Stage 4: cross-encoder reranking** ✅. See the roadmap in [CLAUDE.md](CLAUDE.md).

## Quickstart

```bash
uv sync
cp .env.example .env            # add your OPENROUTER_API_KEY
docker compose up -d            # Qdrant on :6333 (dashboard: http://localhost:6333/dashboard)

uv run arag download            # 20 CUAD contracts (5 categories x 4) + expert annotations
uv run arag ingest              # parse -> chunk -> embed -> Qdrant
uv run arag ask "What is the governing law of the Franchise agreements?" --context
uv run arag search "most favored nation" --retriever bm25   # retrieval only: vector|bm25|sparse|hybrid|hybrid_qdrant

uv run arag eval                # score retrieval on the 75-question eval set (free, no API key)
uv run arag eval --retriever hybrid_qdrant   # same eval, another retriever
uv run arag eval --retriever hybrid_qdrant --rerank   # + cross-encoder reranking
uv run arag eval --mode full    # + LLM answers, judged for correctness / faithfulness / abstention
uv run pytest                   # unit tests: no network, no API key needed
```

## Results

| Pipeline | hit@5 | recall@5 | MRR | comparative recall | correctness | faithfulness |
|---|---|---|---|---|---|---|
| Plain RAG baseline (bge-small, top-5) | 0.702 | 0.563 | 0.523 | 0.424 | *pending* | *pending* |
| BM25 only (rank_bm25) | 0.612 | 0.483 | 0.453 | 0.333 | | |
| Hybrid: dense + BM25 sparse, RRF (Qdrant, k=2) | 0.746 | 0.611 | 0.556 | 0.535 | | |
| **Hybrid → bge-reranker-base (top-20 → 5)** | **0.881** | **0.740** | **0.747** | **0.590** | | |
| Hybrid → MiniLM-L6 reranker (CPU-cheap) | 0.851 | 0.703 | 0.685 | 0.674 | | |
| AdaptiveRAG | *in progress* | | | | | |

75 questions over 20 CUAD contracts: factual, comparative, exact-term, multi-hop and out-of-scope. Gold evidence comes from
CUAD's lawyer-annotated spans. Method and caveats: [docs/02-evaluation.md](docs/02-evaluation.md).

No Docker? Set `QDRANT_URL=data/qdrant_local` in `.env` to run Qdrant embedded in-process.

## Architecture (so far)

```
PDF ──PyMuPDF──> pages ──section-aware chunker──> chunks{doc, section, pages}
                                                      │ bge-small-en-v1.5 (fastembed / ONNX)
                                                      ▼
                                                      │ + Qdrant/bm25 sparse vectors (same point)
                                                      ▼
question ──┬─ dense  top-20 ─┐
           └─ sparse top-20 ─┴─ RRF fusion ─> top-20 ─> cross-encoder rerank ─> top-5
                                                      ─> numbered context ──LLM (OpenRouter)──> cited answer
```

| Module | Responsibility |
|---|---|
| `ingest/parse.py` | PDF → per-page text |
| `ingest/chunk.py` | heading detection, small-section merging, overlapping windows, page tracking |
| `retrieval/embeddings.py` | bi-encoder embeddings |
| `retrieval/vector_store.py` | Qdrant collection with named `dense` + `sparse` vectors; dense, sparse and native hybrid search |
| `retrieval/sparse.py`, `bm25.py` | BM25 two ways: Qdrant sparse vectors, and in-memory `rank_bm25` |
| `retrieval/hybrid.py`, `factory.py` | Reciprocal Rank Fusion; build any retriever by name |
| `retrieval/rerank.py` | cross-encoder reranker wrapping any retriever (retrieve wide, rerank narrow) |
| `pipelines/rag.py` | same prompt as the baseline, pluggable retriever |
| `llm.py` | OpenRouter via OpenAI SDK |
| `pipelines/baseline.py` | the frozen plain-RAG baseline |
| `evaluation/` | eval set schema, span matching, retrieval metrics, LLM judge, CUAD question seeding, runner |
