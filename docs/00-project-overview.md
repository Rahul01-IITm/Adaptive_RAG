# Project overview: what, why, where everything comes from

## 1. The 30-second pitch
> "Most RAG systems send every question down the same path: embed, top-k, answer. That breaks on real questions.
> Exact clause lookups need keyword search, comparisons across contracts need decomposition, and questions the corpus
> can't answer should be refused, not hallucinated. I built AdaptiveRAG over 20+ real commercial contracts from SEC filings.
> It classifies each question, routes it to the right retrieval strategy, reranks, checks whether the evidence actually
> answers the question, retries or abstains, and cites page numbers. I measured every component against a frozen
> plain-RAG baseline on a hand-built question set, so every claimed improvement has a number behind it."

## 2. Why legal contracts?
The project's whole point is that **different questions need different retrieval**. So the corpus must naturally produce
all the query types we route between, *and* it must let us prove the routing helps. Contracts do both:

| What the project needs | Why contracts provide it |
|---|---|
| **Exact-term** questions (where BM25 beats embeddings) | Defined terms ("Territory", "Net Sales"), section numbers ("Section 7.2"), amounts ("$98,196"), dates |
| **Comparative** questions (decomposition) | Many contracts share the same clause types: compare governing law, term or exclusivity across 20 agreements |
| **Multi-hop** questions | Clauses refer to definitions and other sections: "the Territory as defined in Section 1" |
| **Out-of-scope** questions (abstention) | Easy to ask things the contracts don't say. Wrong answers are costly, so refusing is the right behavior |
| **Ground truth for evaluation** | CUAD ships ~13,000 expert-labelled clause spans, so we can check retrieval against known correct answers |
| **Structure** (section-aware chunking) | Contracts have ARTICLE / Section / numbered-clause headings |
| **Realistic messiness** | Real PDFs with headers, page numbers and odd layouts, unlike clean text datasets |
| **A good story** | Legal is high-stakes: citations, page numbers and "I don't know" are requirements, not extras |

### Could we use something else?
Yes. **The architecture is domain-agnostic.** Only three things are domain-specific: the download command, the heading
patterns in the chunker, and the eval questions. Alternatives and their trade-offs:

| Corpus | Pros | Cons |
|---|---|---|
| **CUAD contracts** (chosen) | All 5 query types occur naturally; expert labels; public licence | Legal language is dense; you have to learn a bit of contract vocabulary |
| SEC 10-K filings (FinanceBench) | Numeric questions, tables, finance jobs love it | Table-heavy, so harder parsing; fewer natural comparatives |
| Research papers (QASPER) | Labelled QA set, multi-section docs | Less exact-term variety; academic feel |
| Wikipedia multi-hop (HotpotQA, MuSiQue) | What the Adaptive-RAG paper itself used; strong multi-hop labels | Clean text with no PDF parsing; doesn't look like a real product |
| Company docs/policies (HR, product manuals) | Very "enterprise", relatable | Usually no public ground truth, so you must write all evals yourself |
| Medical guidelines | High impact | Risky domain; harder to evaluate correctness responsibly |

**Interview answer:** "I chose CUAD because it produces every query type my router handles and comes with expert labels
for evaluation. The pipeline isn't tied to legal data: swapping the corpus means changing the loader, the heading patterns
and the eval set." A strong extension later: run the same pipeline on a second corpus (e.g. FinanceBench) to *prove* that.

## 3. Where the data comes from
**CUAD = Contract Understanding Atticus Dataset**
- Made by **The Atticus Project** (a non-profit of legal experts). Paper: Hendrycks et al., *"CUAD: An Expert-Annotated NLP
  Dataset for Legal Contract Review"*, NeurIPS 2021.
- **510 real commercial contracts** taken from **SEC EDGAR**, the US Securities and Exchange Commission's public database. Public
  companies must file material contracts as *exhibits* to their filings, which is why these are public.
- **41 clause categories** (Governing Law, Non-Compete, Exclusivity, Termination for Convenience, Cap on Liability, …),
  **~13,000 annotations** by law students, reviewed by experienced lawyers.
- Licence: **CC BY 4.0** (free to use with attribution).
- We download it from the **Hugging Face Hub** (`theatticusproject/cuad`). The HF copy has 199 of the PDFs; we take 20.

**Reading a CUAD filename:** `RgcResourcesInc_20151216_8-K_EX-10.3_9372751_EX-10.3_Franchise Agreement.pdf`

| Part | Meaning |
|---|---|
| `RgcResourcesInc` | the company that filed it |
| `20151216` | filing date (16 Dec 2015) |
| `8-K` | SEC form type (8-K = current report, 10-K = annual, S-1 = IPO registration) |
| `EX-10.3` | exhibit number (exhibit 10.x = material contracts) |
| `Franchise Agreement` | contract type (our category) |

**`CUAD_v1.json`** holds the expert labels in SQuAD format: for each contract and each of the 41 categories, a question
("Highlight the parts related to Governing Law") plus the exact text spans that answer it. In Stage 2 we turn these into
eval questions with known correct sources.

## 4. Every component, where it comes from, where it runs

| Component | What it is | Source | Runs where | Why this choice |
|---|---|---|---|---|
| **uv** | Python package/env manager | Astral | your machine | Fast, lockfile (`uv.lock`) gives reproducible installs |
| **huggingface_hub** | downloads files from HF | Hugging Face | your machine → internet (once) | CUAD is hosted there |
| **PyMuPDF** | PDF text extraction | Artifex (open source) | local | Fast, keeps page boundaries, so page citations are possible |
| **Our chunker** | `ingest/chunk.py` | we wrote it | local | Splits at contract headings, not arbitrary windows |
| **bge-small-en-v1.5** | embedding model (text → 384 numbers) | **BAAI**, Beijing Academy of AI, MIT licence | **local CPU** | Small (67 MB), strong on retrieval benchmarks, fast |
| **fastembed** | runs embedding models via ONNX | **Qdrant** (the company) | local | No PyTorch; downloads a quantized ONNX copy (`Qdrant/bge-small-en-v1.5-onnx-Q`) from HF once, then works offline |
| **Qdrant** | vector database | Qdrant, open source (Rust) | Docker container or embedded in Python | Dense + sparse (hybrid) search in one DB, metadata filters, free |
| **OpenRouter** | one API for many LLM providers | openrouter.ai | **cloud** (the only paid part) | Swap Claude/GPT/Qwen by changing one string; compare cheap vs strong models |
| **OpenAI SDK** | HTTP client for the chat API | OpenAI | local | OpenRouter speaks the same API format |
| **Claude Haiku / Sonnet** | the LLMs | Anthropic, via OpenRouter | cloud | Haiku = cheap/fast (routing, grading); Sonnet = strong (final answers) |
| **pydantic / pydantic-settings** | typed data + config from `.env` | open source | local | Catches bad data early; every knob is in one place |
| **typer + rich** | CLI + pretty output | open source | local | `arag download / ingest / ask` |
| **pytest + fakes** | tests | open source | local | Tests run in <1 s, offline, no API key |

Coming in later stages: **rank_bm25** (keyword search), **bge-reranker-base** (cross-encoder, BAAI, via fastembed),
**LangGraph** (the router/grade/retry state machine, by LangChain), **RAGAS** (eval metrics), **Langfuse** (tracing),
**FastAPI**, **Streamlit/Gradio**, **GitHub Actions**.

## 5. How it all connects
There are two phases. **Indexing** happens once, offline. **Querying** happens on every question.

```
 ─────────────────────────── INDEXING (once: `arag download`, `arag ingest`) ───────────────────────────

 Hugging Face Hub ──download──> data/cuad/pdfs/*.pdf
                                      │
                                      ▼  PyMuPDF           (ingest/parse.py)
                                 [page 1 text, page 2 text, ...]
                                      │
                                      ▼  section-aware chunker   (ingest/chunk.py)
                     Chunk{doc_id, doc_title, section, page_start, page_end, text}   ← schema.py
                                      │
                                      ▼  "title | section\ntext" → bge-small (local CPU)   (retrieval/embeddings.py)
                               384-number vector per chunk
                                      │
                                      ▼  upsert               (retrieval/vector_store.py)
                ┌────────────────────────────────────────────────┐
                │ QDRANT collection "cuad"                        │
                │  point = { id: uuid5(chunk_id),                 │
                │            vector "dense": [384 floats],        │
                │            payload: chunk text + metadata }     │
                └────────────────────────────────────────────────┘

 ─────────────────────────── QUERYING (every question: `arag ask`) ───────────────────────────

 "How long is the Vinton gas franchise?"
        │
        ▼  same bge-small model → query vector
        │
        ▼  Qdrant: cosine similarity vs all chunk vectors → top 5 chunks (+ their metadata)
        │
        ▼  format_context:  [1] (RgcResources - Franchise | 2. TERM | p.1)  "The term ... twenty (20) years"
        │                   [2] ...
        ▼  OpenRouter → Claude: "answer ONLY from these passages, cite [n], else say I don't know"
        │
        ▼  "The franchise term is twenty (20) years, starting January 1, 2016 [1]."
           + citations [1] → mapped back to doc + section + page
```

**Key insight to say in interviews:** *the knowledge lives in Qdrant, not in the LLM.* The LLM only reads and writes;
it's told to use only the passages we hand it. That's why RAG answers can be updated (re-ingest), checked (citations) and
restricted (abstain), and why **retrieval quality is the main lever on answer quality**. If the right chunk isn't in the
top 5, no LLM can answer correctly. That's why most of this project improves retrieval.

**What leaves your machine?** Only at query time: the question plus 5 chunk texts go to OpenRouter. Parsing, embedding
and search are all local. That's a real selling point for legal data, which is often confidential.

## 6. How later stages plug in
```
question → [classify] → [route] → vector | BM25 | hybrid | decompose | multi-hop
                                        ↓
                                   [rerank top 20 → 5]
                                        ↓
                                   [grade evidence] ── weak ──> [rewrite query] ──> retry (max 2) ──> abstain
                                        ↓ good
                                   [generate cited answer + confidence]
```
Everything inside the brackets is a node in a **LangGraph** state graph. The baseline from Stage 1 stays untouched as the
control group, and **the eval set (Stage 2) is the judge of every change**.

## 7. Numbers to know about your own system
- 20 contracts (5 categories × 4), one contract per company → **1,135 chunks** (chunk size 1,200 chars)
- Chunk size 1,200 chars / 200 overlap; bge-small truncates at 512 tokens, so chunks fit comfortably
- Embedding dimension **384**; distance **cosine**; top-k **5**
- Ingest time ~100 s on a laptop CPU (embedding is the slow part)
