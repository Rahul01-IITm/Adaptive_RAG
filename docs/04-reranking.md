# Stage 4: cross-encoder reranking

## What was built
`retrieval/rerank.py`: `RerankingRetriever(base, reranker, fetch_k=20)` wraps **any** retriever. It asks the base
retriever for 20 candidates, scores each (question, chunk) pair with a cross-encoder, and keeps the best 5.

```bash
uv run arag eval   --retriever hybrid_qdrant --rerank
uv run arag search "non-compete obligations" --retriever hybrid_qdrant --rerank
RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 RERANK_FETCH_K=10 uv run arag eval --retriever hybrid_qdrant --rerank
```
Defaults live in `config.py` (`rerank=False`, `reranker_model`, `rerank_fetch_k`). Reranking is off by default, so plain
`arag eval` still runs the frozen baseline.

## Why: bi-encoder vs cross-encoder
| | Bi-encoder (bge-small, Stage 1) | Cross-encoder (bge-reranker-base) |
|---|---|---|
| Input | query and chunk embedded **separately** | `[query] [SEP] [chunk]` in **one** pass |
| Precompute | chunk vectors at ingest time | nothing; each pair is scored at query time |
| Cost per query | 1 embedding + vector lookup (ms) | one transformer pass **per candidate** |
| Accuracy | good recall, coarse ordering | attention across both texts gives precise ordering |

A cross-encoder over all 1,135 chunks would take minutes per question, so it's used only to re-order a short list.
That's the classic **retrieve → rerank** two-stage design.

## Step 1: measure the ceiling first
The reranker can only re-order what the first stage found. So before building it, we checked how often the gold
evidence was anywhere in the top 20:

| first stage | hit@5 | hit@20 |
|---|---|---|
| vector | 0.702 | 0.955 |
| hybrid_qdrant | 0.746 | 0.955 |

The evidence was found 95% of the time but **ranked too low** 25% of the time. That's exactly the problem a reranker
fixes, so the stage was worth building. (These top-20 rows in `results.csv` are diagnostics, not a fair comparison.)

## Results (75 questions, all at the same context budget of 5 chunks)
| Pipeline | hit@5 | recall@5 | MRR | factual | exact | comp. | multi-hop | p50 latency* |
|---|---|---|---|---|---|---|---|---|
| vector (baseline) | 0.702 | 0.563 | 0.523 | 0.625 | 0.750 | 0.833 | 0.857 | 8 ms |
| hybrid_qdrant | 0.746 | 0.611 | 0.556 | 0.600 | 1.000 | 0.917 | 1.000 | 17 ms |
| vector → bge rerank | 0.851 | 0.725 | 0.729 | 0.775 | 1.000 | 0.917 | 1.000 | ~3.5 s |
| **hybrid → bge rerank (20)** | **0.881** | **0.740** | **0.747** | **0.800** | 1.000 | 1.000 | 1.000 | ~3.5 s |
| hybrid → bge rerank (10) | 0.821 | 0.690 | 0.736 | 0.700 | 1.000 | 1.000 | 1.000 | ~1.8 s |
| hybrid → MiniLM-L12 (20) | 0.851 | 0.703 | 0.703 | 0.775 | 1.000 | 0.917 | 1.000 | ~1.1 s |
| hybrid → MiniLM-L6 (20) | 0.851 | 0.703 | 0.685 | 0.775 | 0.875 | 1.000 | 1.000 | ~0.7 s |

\*Laptop CPU, 8 cores, with other programs keeping it busy. The eval table showed about 7 s for bge at 20 candidates
while the load average was ~6. A warm, isolated benchmark gave 3.5 s (20 candidates) and 1.85 s (10). Cost grows
linearly, about 175 ms per pair. On a GPU it would be about 50 ms.

Paired comparison against the baseline (questions whose hit flipped):
- hybrid → bge (20): **12 wins, 0 losses.** A sign test gives p ≈ 0.0002, so this one is **not noise**, unlike Stage 3's +0.044.
- vector → bge: 10 wins, 0 losses. MiniLM-L6: 11 wins, 1 loss.

## What we learned
- **The reranker fixed the factual questions** that hybrid had hurt (0.60 → 0.80). The cross-encoder reads the clause
  and judges whether it actually answers "does the contract restrict competition?", which neither cosine similarity
  nor keyword overlap can do.
- **Hybrid + rerank beats vector + rerank (0.881 vs 0.851).** Both have the same hit@20, but hybrid's candidate list
  holds more distinct relevant chunks (recall@20 is similar, MRR after reranking is higher). A diverse first stage
  pays off once a precise second stage sorts it.
- **Candidates matter:** 10 instead of 20 halves latency but loses 0.06 hit@5. That's the recall/latency dial.
- **Model size:** MiniLM-L6 (80 MB) gets 0.851 at about 1/5 of the latency of bge-base (1 GB). The 0.03 gap is within noise.
  For a free-tier CPU deployment (Stage 9) MiniLM-L6 is the sensible default. For quality runs, use bge-base.
- **Remaining misses (8):** 3 of them (fact_08, 22, 25) are the questions already flagged in Stage 2 as having doubtful
  CUAD labels. The others need legal inference ("challenging IP" phrased as a covenant not to contest), which is
  where query rewriting (Stage 7) can help.
- Reranker scores are **uncalibrated logits**. They order well, but "score > 0" doesn't mean "relevant". Don't use them
  as a confidence score without calibration (Stage 7).

## Trade-offs
- Latency: 17 ms → ~1–3.5 s. Next to an LLM answer (1–3 s) this is now a real share of the response time.
- Memory: bge-reranker-base needs about 1 GB on disk and 2 GB RSS while running, which is too big for some free tiers.
  MiniLM-L6 needs 80 MB.
- Could the LLM rerank instead (ask the LLM to pick the best passages)? It's often more accurate, but it costs tokens,
  is slower and isn't deterministic. A cross-encoder is local, free and repeatable.

## Interview questions
1. *Why not use the cross-encoder for retrieval directly?* There's nothing to precompute: scoring 1M chunks means 1M
   transformer passes per query. Bi-encoders make retrieval sub-linear (ANN index). Cross-encoders only re-order.
2. *How did you choose fetch_k?* By measuring the first-stage ceiling (hit@20 = 0.955) and then the recall/latency
   curve (10 vs 20).
3. *Your hybrid gain was noise but the reranker gain isn't. How do you know?* A paired sign test on per-question
   flips: 12–0 vs 6–3.
4. *What would you do in production with a 3.5 s reranker?* Use a smaller model (MiniLM), a GPU, a quantized ONNX
   model, fewer candidates, rerank only for query types that benefit (the router), or cache frequent queries.
5. *Is the reranker's top score a good confidence signal?* Not raw. It's an uncalibrated logit. Calibrate it on
   labelled data (Platt scaling), or combine it with an LLM evidence grade.

## Your tasks
- `uv run arag search "<query>" --retriever hybrid_qdrant` and then the same with `--rerank`. Compare how the order
  changes.
- Open the latest `eval/runs/*hybrid_qdrant+rerank*` file and look at `cuad_fact_06` and `cuad_fact_31`. Read the gold
  span in `eval/questions.jsonl`. Would *you* have found it from that question?
