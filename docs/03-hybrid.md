# Stage 3: BM25 + hybrid retrieval

## What was built
| Retriever (`--retriever`) | How it works | Where it runs |
|---|---|---|
| `vector` | bge-small embeddings, cosine similarity (the frozen baseline) | Qdrant, `dense` vector |
| `bm25` | `rank_bm25` BM25Okapi over stemmed tokens | in RAM, built from Qdrant payloads at startup |
| `sparse` | BM25 as sparse vectors (`Qdrant/bm25` via fastembed); Qdrant applies IDF at query time | Qdrant, `sparse` vector |
| `hybrid` | `vector` + `bm25`, top-20 each, fused with **our own** RRF (`retrieval/hybrid.py`) | client side |
| `hybrid_qdrant` | dense + sparse prefetch, fused by **Qdrant's** RRF in one query | server side |

Every retriever indexes the same text (`title | section` header plus the chunk text) and returns the same top-5 to the
LLM, so the context budget is equal. `pipelines/rag.py` reuses the baseline's prompt word for word, so retrieval
is the only thing that changes. `pipelines/baseline.py` is untouched.

## Why
Stage 2's misses had two causes:
1. **Exact terms:** section numbers, dollar amounts, names like "most favored nation". An embedding blurs
   "Section 3.3.2" into "some section about obligations". BM25 matches it literally.
2. **Vocabulary mismatch:** "non-compete" vs a clause titled "Exclusivity". This needs meaning, which BM25 lacks.

Each retriever covers the other's weakness. Hybrid search is the standard fix.

## Results (75 questions, top-5, chunk 1200/200)
| Retriever | hit@5 | recall@5 | MRR | factual | exact | comparative | multi-hop | p50 ms |
|---|---|---|---|---|---|---|---|---|
| vector (baseline) | 0.702 | 0.563 | 0.523 | 0.625 | 0.750 | 0.833 | 0.857 | 8 |
| bm25 | 0.612 | 0.483 | 0.453 | 0.475 | 0.875 | 0.667 | 1.000 | 2 |
| sparse (Qdrant BM25) | 0.582 | 0.469 | 0.439 | 0.450 | 0.875 | 0.583 | 1.000 | 5 |
| hybrid, RRF k=60 | 0.702 | 0.567 | 0.515 | 0.525 | 0.875 | 1.000 | 1.000 | 15 |
| hybrid, RRF k=2 | 0.746 | 0.596 | 0.549 | 0.600 | 1.000 | 0.917 | 1.000 | 13 |
| **hybrid_qdrant, RRF k=2** | **0.746** | **0.611** | **0.556** | 0.600 | **1.000** | 0.917 | 1.000 | 17 |
| hybrid_qdrant, RRF k=60 | 0.716 | 0.601 | 0.528 | 0.550 | 0.875 | 1.000 | 1.000 | 38 |

Paired comparison against the baseline (questions whose hit flipped):
- hybrid_qdrant k=2: **6 wins, 3 losses**. Wins: an exact section number, a dollar-amount clause, a cross-document
  question. Losses: "what date was it signed" and "when does it expire" questions.
- bm25 alone: 7 wins, 13 losses.

## How to read this honestly
- **Overall +0.044 hit@5 is within noise.** With n=75 the standard error is about 0.056, and 6 vs 3 is far from a
  significant sign test. Don't claim "hybrid is 6% better".
- **The per-type pattern is the real finding.** Exact-term questions go 0.75 → 1.00 and multi-hop 0.86 → 1.00, but
  factual questions *drop* (0.625 → 0.600; to 0.525 with k=60). Factual questions from CUAD templates are
  phrased semantically ("does the contract restrict competition?"), and BM25 pulls in chunks that just repeat the
  question's words. **No single retriever is best for every query type. That is the motivation for the router in Stage 5.**
- **RRF's k matters, and the two implementations agree once k is equal.** At first, Qdrant hybrid (0.746) beat our
  hybrid (0.702). The cause was not "Qdrant is better": Qdrant's default RRF k is **2**, ours was the paper's **60**.
  With k matched, both score 0.746. Lesson: when two "identical" systems disagree, diff their defaults.
- **k=2 was picked on the eval set, which is tuning on the test set.** It is the default now (it is also Qdrant's
  default), but treat it as a hypothesis until it holds on new questions.
- **Why the two BM25 versions differ (0.612 vs 0.582):** different tokenizers and stopword lists, k1 (1.5 vs 1.2), and
  length normalization. rank_bm25 uses the true average chunk length; fastembed uses a fixed `avg_len=256`.
  Both knobs are in `config.py`.

## Trade-offs
| | rank_bm25 (in memory) | Qdrant sparse |
|---|---|---|
| Scale | rebuilt at startup, everything in RAM: fine for 1k chunks, not 10M | indexed and persisted with the data |
| Filters | manual loop | native payload filters (doc_id) |
| Corpus statistics | exact | IDF exact (computed by Qdrant), avg length approximate |
| Debuggability | easy to inspect scores | opaque hashed term ids |

Client-side vs server-side fusion: server-side is one round trip and scales. Client-side lets you fuse any
retrievers, including ones outside Qdrant, with custom weights. Stage 4's reranker will consume the fused top-20.

Latency went from 8 ms to about 17 ms. That's negligible next to an LLM call (1–3 s).

## Interview questions
1. *Why not just add the dense and BM25 scores?* They are on different scales and distributions. You'd need
   normalization (min-max, z-score) that is fragile per query. RRF uses only ranks.
2. *What does the k in RRF do?* It sets how much more rank 1 counts than rank 5. Small k means top hits dominate.
   Large k flattens the curve and rewards agreement between lists.
3. *Why is IDF computed by Qdrant rather than stored in the vector?* IDF depends on the whole corpus. Storing it
   would mean rewriting every vector whenever a document is added.
4. *Hybrid only moved the average by 0.044. Was it worth it?* The average hides a split: large gains on exact-term
   and multi-hop, a loss on factual. That justifies routing per query type rather than one global choice.
5. *Your two hybrids disagreed. How did you debug it?* Matched every parameter. The difference was the RRF k
   default (2 vs 60).
6. *How would you know k=2 isn't overfit?* A held-out question set, or cross-validation over question subsets.

## Your tasks
- Run `uv run arag search "<a query>" --retriever bm25` and then `--retriever vector` on a few queries of your own.
  Find one where BM25 wins and one where vector wins, and explain why.
- Look at the losses (`cuad_fact_01`, `cuad_fact_34`, `cuad_fact_36`) in the latest `eval/runs/*hybrid_qdrant*` file.
  What did BM25 push into the top 5?
- Optional: try `RRF_K=10 FETCH_K=40 uv run arag eval --retriever hybrid_qdrant` and note the result in the table.
