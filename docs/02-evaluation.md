# Stage 2: Evaluation set + harness

> "How do you know your RAG system is any good?" This stage is the answer.

## What was built
```
CUAD expert labels ──seed.py──> 40 factual + 12 comparative drafts ─┐
eval/build_manual.py (verified spans) ──> 23 manual questions ──────┼──> eval/questions.jsonl (75 Qs)
                                                                    │
`arag eval --mode retrieval` ─> pipeline.retrieve() ─> hit / recall / MRR / doc_recall   (free, ~1 s)
`arag eval --mode full`      ─> pipeline.answer() + LLM judge ─> + correctness, faithfulness,
                                                                  citation_hit, abstention   (API calls)
         └─> eval/runs/<time>_<pipeline>_<mode>.jsonl (per question) + eval/results.csv (one row per run)
`arag eval-check` ─> every gold span still reachable after chunking changes?
```

| Type | n | Source | Tests |
|---|---|---|---|
| factual | 40 | CUAD labels, 25 clause types, ≤3 per contract | one clause in one named contract |
| comparative | 12 | CUAD labels, one clause type across a category | needs evidence from 3–4 contracts |
| exact_term | 8 | hand-written | amounts, section numbers, defined terms (BM25 territory) |
| multi_hop | 7 | hand-written | definition → section, clause → clause, person → contract, cross-contract |
| out_of_scope | 8 | hand-written | not in the corpus, or clause confirmed absent by CUAD lawyers, so it should abstain |

## Key design decisions (interview material)

**Gold evidence = text spans, not chunk IDs.** Chunk IDs change whenever chunking changes, so a chunk-ID gold set
would have to be rebuilt for every experiment. Spans are independent of chunking. A chunk is relevant if it's from the right
contract and contains the span after normalization (lowercase, words only). Long spans split across chunks count if one chunk
covers ≥50% of the span's 5-word shingles.

**Validated before trusted.**
- 468/472 (99%) CUAD spans match our PyMuPDF text after normalization, so the matching works.
- `arag eval-check` confirms 125/125 gold spans are reachable in the index, so a perfect retriever would score 1.0.
  If chunking made a span unreachable, the metric would penalize retrieval for the chunker's fault.
- Hand-written spans are verified verbatim by `build_manual.py`, so a typo can't create an impossible question.
- Inspected the misses by hand: they're genuine (vocabulary mismatch, noisy CUAD labels), not matching bugs.

**Corpus fix found while building the eval:** the original download took the first 4 files per category alphabetically, and
all 4 "manufacturing" contracts were parts of *one* BellRing Brands deal. Comparative questions across them would be meaningless.
Now it takes one contract per company. *Building the eval set forces you to look at the data, and that alone catches bugs.*

**Two modes.** Retrieval metrics need no LLM: free, deterministic, instant. That makes it cheap to try many retrieval ideas
(Stages 3–4). LLM-judged metrics are slower, cost money, and have variance, so run them at milestones.

**Metrics and what each one catches**
| Metric | Question it answers | Why it exists |
|---|---|---|
| hit@k | Did *any* correct evidence reach the LLM? | If not, no LLM can answer correctly |
| recall@k | What fraction of the needed evidence arrived? | Comparative: finding 1 of 4 contracts is a "hit" but recall 0.25 |
| MRR | How high was the first correct chunk? | LLMs weigh early passages more ("lost in the middle") |
| doc_recall | Did we at least find the right contracts? | Separates "wrong document" from "right document, wrong clause" |
| correctness | Does the answer match the reference? (LLM judge, 0/0.5/1) | End-to-end quality |
| faithfulness | Fraction of claims supported by the passages | Correct-but-unsupported = hallucinated luck |
| citation_hit | Do the cited passages contain the gold evidence? | Are citations real or decorative? |
| oos_abstain / false_abstain | Abstains when it should / when it shouldn't | Over-abstaining is also a failure |

**Why our own judge instead of RAGAS (for now)?** Every metric is a ~5-line prompt you can read and explain. RAGAS
computes similar metrics (faithfulness = supported claims / claims) and can be added later as a cross-check. Judge pitfalls:
self-preference (same model generating and judging), verbosity bias, non-determinism (use temperature 0 and JSON output).

## Baseline results (retrieval mode, top-5, bge-small, chunk 1200/200)
| type | n | hit@5 | recall@5 | MRR | doc_recall |
|---|---|---|---|---|---|
| factual | 40 | 0.625 | 0.529 | 0.443 | 1.000 |
| exact_term | 8 | 0.750 | 0.750 | 0.604 | 0.875 |
| comparative | 12 | 0.833 | 0.424 | 0.625 | 0.715 |
| multi_hop | 7 | 0.857 | 0.786 | 0.714 | 1.000 |
| **all** | 75 | **0.702** | **0.563** | **0.523** | 0.934 |

**What the numbers say. These are the problems later stages must fix:**
1. **Right contract, wrong clause.** Factual doc_recall is 1.0 (the contract name in the question always finds the right
   document) but hit is only 0.625. Inside a contract, all chunks look similar to a bi-encoder. Expected fixes: the **reranker** (Stage 4),
   which reads query and chunk together, and BM25 for keyword overlap (Stage 3).
2. **Vocabulary mismatch.** "Non-compete" retrieves *Confidentiality*. The real clause says "Talent will not endorse
   … competing products" and never uses the word. Fixes: query rewriting (Stage 7) and hybrid search.
3. **Comparative recall is 0.42.** Top-5 can't cover 4 contracts, so the LLM sees evidence for about half of them. Fix: decomposition
   into one sub-query per contract (Stage 6).
4. **Exact-term doc_recall 0.875.** Dense search sometimes misses the right *contract* for "$98,196"-style queries. Fix: BM25 (Stage 3).

## Experiment: chunk size (retrieval mode)
| chunk / overlap | chunks | hit@5 | recall@5 | MRR |
|---|---|---|---|---|
| 800 / 133 | 1515 | 0.672 | 0.535 | 0.521 |
| **1200 / 200 (baseline)** | 1135 | 0.702 | 0.563 | 0.523 |
| 1600 / 266 | 945 | 0.776 | 0.602 | 0.577 |

1600 looks best, **but we keep 1200**, for two reasons worth knowing:
- **Unequal context budget.** Top-5 × 1600 chars puts a third more text in the prompt than top-5 × 1200, and a bigger chunk contains
  a span more easily just by being bigger. A fair comparison fixes the budget (e.g. top-4 @1600 vs top-5 @1200).
- **Statistical noise.** With 67 answerable questions, the standard error of hit@5 ≈ √(0.7·0.3/67) ≈ 0.056. A difference of
  0.07 is ~5 questions, barely more than 1 SE. Growing the eval set to 100+ shrinks this.

## Your tasks for this stage (this is what makes it *your* eval set)
1. **Review the 52 CUAD drafts** in `eval/questions.jsonl` (`"reviewed": false`). For each: is the question natural? Does the
   gold span really answer it? Some CUAD labels are indirect (e.g. `cuad_fact_08`, `cuad_fact_22`, `cuad_fact_25`). Fix the wording
   or delete the question, then set `"reviewed": true`.
2. **Write 10–25 more questions** in `eval/build_manual.py`, especially exact_term and multi_hop (the smallest groups). Open
   the PDFs, find a clause, copy the span exactly. Then run `uv run python eval/build_manual.py`. Note that `arag eval-seed --force`
   overwrites `questions.jsonl`, so do step 2 *before* your step-1 edits, or add your edits to `build_manual.py`.
3. Add your OpenRouter key and run the full eval: `uv run arag eval --mode full`.

## Questions to be able to answer
1. Why store gold evidence as spans instead of chunk IDs?
2. What's the difference between hit@k, recall@k and MRR, and when does each matter?
3. Your hit@5 went from 0.70 to 0.78. Is that a real improvement? How would you know?
4. What can go wrong with LLM-as-judge, and how do you mitigate it?
5. Why include out-of-scope questions, and why measure *false* abstention too?
6. How did you make sure the eval itself wasn't buggy?
