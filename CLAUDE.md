# AdaptiveRAG: project guide

Query-adaptive RAG over legal contracts (CUAD). A portfolio/resume project: the owner is building it **to learn**,
so explain trade-offs, keep modules small and readable, and build one pipeline stage at a time with tests.

## Working rules
- One stage per session/PR. Each stage = code + unit tests + a short note in `docs/` (what, why, trade-offs, interview questions).
- Unit tests must run offline: use the fakes in `tests/conftest.py` (`HashEmbedder`, `FakeLLM`, in-memory Qdrant). No API keys or model downloads in `pytest`.
- `pipelines/baseline.py` is FROZEN after Stage 1. It is the control group for every eval. Don't "improve" it.
- Every retrieval change gets measured on the eval set before moving on (`uv run arag eval`, which appends to `eval/results.csv`).
  After any chunking change run `uv run arag eval-check`. Compare configs at equal context budget; with ~70 questions
  differences under ~0.06 hit@5 are noise.
- All tunable knobs go in `config.py` (env-overridable) so eval runs are reproducible.
- Commands: `uv run pytest`, `uv run ruff check . && uv run ruff format .`, CLI is `uv run arag --help`.

## Stack
Python 3.12 + uv · FastAPI/Pydantic · LangGraph (router → retrieve → grade → retry) · OpenRouter via OpenAI SDK
(fast model for routing/grading, strong model for answers) · fastembed: `bge-small-en-v1.5` embeddings,
`bge-reranker-base` cross-encoder, `Qdrant/bm25` sparse · Qdrant (Docker) dense+sparse hybrid · `rank_bm25` keyword baseline ·
PyMuPDF parsing + section-aware chunking · RAGAS + own routing-accuracy/latency metrics · Langfuse tracing ·
Streamlit/Gradio UI · Docker Compose · GitHub Actions (tests + small eval) · HF Spaces/Render.

fastembed (ONNX) is used instead of sentence-transformers/PyTorch: same BGE models, ~10x smaller install, CPU-friendly, deployable to free tiers.

## Pipeline (target)
1. Ingest: parse → chunk with metadata (doc, section, pages) → embed into Qdrant (dense + sparse) and BM25
2. Classify query: factual | exact-term | complex | comparative | out-of-scope
3. Route: vector | BM25 | hybrid (RRF) | decomposition into sub-queries | multi-hop across documents
4. Rerank: cross-encoder keeps top 5
5. Grade evidence (LLM): if insufficient → rewrite query and retry (max 2) → else abstain
6. Generate: cited answer + confidence score
7. Evaluate: same question set through frozen baseline vs AdaptiveRAG; compare metrics

## Roadmap / status
- [x] **Stage 1: plain RAG baseline.** parse, section-aware chunking, bge-small → Qdrant, top-k, cited answer. (`docs/01-baseline.md`)
- [x] **Stage 2: eval set + harness.** 75 questions (`eval/questions.jsonl`: 40 factual + 12 comparative from CUAD
      labels, 23 hand-written in `eval/build_manual.py`); gold = text spans (chunking-independent); `arag eval
      --mode retrieval|full`, `arag eval-check`; results in `eval/results.csv`. (`docs/02-evaluation.md`)
      Baseline retrieval: hit@5 0.702, recall@5 0.563, MRR 0.523. TODO(owner): review CUAD drafts, add questions, run full mode.
- [x] **Stage 3: BM25 + hybrid.** `--retriever vector|bm25|sparse|hybrid|hybrid_qdrant`; Qdrant sparse
      (`Qdrant/bm25`, IDF modifier) + RRF. hybrid_qdrant k=2: hit@5 0.746 (+0.044, 6 wins / 3 losses vs baseline:
      within noise overall; big gains on exact-term, losses on factual → motivates routing). (`docs/03-hybrid.md`)
- [x] **Stage 4: reranker.** `--rerank` wraps any retriever (fetch 20 → cross-encoder → top-5). hybrid_qdrant +
      bge-reranker-base: hit@5 0.881, MRR 0.747 (12 wins / 0 losses vs baseline, significant) at ~3.5 s/query CPU;
      MiniLM-L6: 0.851 at ~0.7 s. First-stage hit@20 = 0.955 is the ceiling. (`docs/04-reranking.md`)
- [ ] **Stage 5: query classifier + router** (LangGraph). Measure routing accuracy on labeled types.
- [ ] **Stage 6: decomposition + multi-hop** for comparative/complex questions.
- [ ] **Stage 7: grade → rewrite → retry → abstain loop** (CRAG / Self-RAG ideas) + confidence score.
- [ ] **Stage 8: FastAPI service + Langfuse tracing.**
- [ ] **Stage 9: UI (Streamlit/Gradio), Docker Compose, GitHub Actions (tests + mini-eval), deploy.**

## Layout
```
src/adaptive_rag/
  config.py            settings (env / .env)
  schema.py            Chunk, RetrievedChunk, Answer
  ingest/parse.py      PDF -> pages (PyMuPDF)
  ingest/chunk.py      section-aware chunker
  retrieval/           embeddings, sparse (BM25 vectors), bm25 (rank_bm25), hybrid (RRF), rerank, factory, Qdrant
  llm.py               OpenRouter client
  pipelines/baseline.py  FROZEN plain RAG
  pipelines/rag.py     baseline prompt + any retriever
  evaluation/          dataset, span matching, metrics, LLM judge, seed (CUAD -> drafts), runner
  cli.py               `arag download | ingest | search | ask | eval-seed | eval | eval-check`
eval/                  questions.jsonl, build_manual.py, results.csv, runs/
tests/                 offline unit tests
docs/                  per-stage learning notes
```

## Reading list
Embeddings & cosine similarity · BM25 · Reciprocal Rank Fusion · cross-encoders vs bi-encoders ·
Corrective RAG (CRAG, Yan et al. 2024) · Self-RAG (Asai et al. 2023) · Adaptive-RAG (Jeong et al. 2024) · LangGraph quickstart.
