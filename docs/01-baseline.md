# Stage 1: Plain RAG baseline

## What was built
```
PDF ──parse_pdf──> [page texts] ──chunk_document──> [Chunk{doc, section, pages, text}]
     ──FastEmbedEmbedder (bge-small, 384-d)──> Qdrant "cuad" collection (cosine)

question ──embed_query──> Qdrant top-5 ──format_context ([1] (doc | section | p.3) ...)──> LLM ──> answer + [n] citations
```
Try it: `uv run arag ask "What is the royalty rate in the Zynga license?" --context`

## Read the code in this order
1. `schema.py`: the three data types everything passes around.
2. `ingest/chunk.py`: the most interesting part. Start at `chunk_document`, then `_split_sections`, `heading_label`, `split_windows`.
3. `retrieval/vector_store.py`: `upsert` and `search`.
4. `pipelines/baseline.py`: the whole RAG loop in ~20 lines.
5. `tests/`: see how each piece is tested *without* models or network.

## Key decisions and trade-offs (interview material)

**Why section-aware chunking instead of fixed windows?**
A fixed 1000-char window glues the end of one clause to the start of the next, so its embedding is an average of
two topics and matches neither query sharply. Splitting at contract headings first keeps each chunk about one clause.
We found a real bug this way: many CUAD contracts use *inline* headings (`1. GRANT. Grantor hereby grants...`).
The first version missed them. After fixing, chunks went from 711 to 810, and labels became clause-level (`3. Term`, `5. Royalty`).
*Lesson: always look at your chunks on real data. Unit tests only check what you thought of.*

**Chunk size 1200 chars, overlap 200.**
Bigger means more context per hit but blurrier embeddings and fewer distinct documents in top-k. Smaller means precise but
answers get cut in half. Overlap is cheap insurance against the cut. These are tunable in `.env` (`CHUNK_SIZE`, `CHUNK_OVERLAP`) and
should be *chosen by eval*, not by feel. That's a Stage 2 experiment.

**Why prepend "doc title | section" to the text before embedding?**
A chunk saying "The term shall be twenty (20) years" doesn't say *whose* term. Adding the header lets
"term of the Vinton gas franchise" match it. (This is a light version of Anthropic's "contextual retrieval".)
The stored payload keeps the raw text; only the embedded string gets the header.

**Bi-encoder (bge-small) properties.**
Query and chunk are embedded *separately*, so chunk vectors are precomputed, and search is one vector plus an ANN lookup (fast).
The cost: the model never sees query and chunk together, so fine-grained relevance is weaker. That's why Stage 4 adds a
cross-encoder reranker, which reads (query, chunk) jointly. It's more accurate but too slow to run over the whole corpus, so it only
reranks the top ~20.

**Why cosine distance?** BGE vectors are trained for cosine similarity. Qdrant normalizes them, so cosine = dot product.

**Deterministic point IDs (uuid5 of chunk_id).** Re-ingesting overwrites instead of duplicating (see `test_reingest_is_idempotent`).

**Named vector `dense`.** Lets Stage 3 add a `sparse` (BM25) vector to the *same* points for hybrid search.

**Citations as `[n]` + abstention string.** Makes answers checkable. Evals can verify the cited passage is actually the
gold one, and count how often the model correctly says "I don't know".

**Why freeze this baseline?** Every later stage claims "better". Without a fixed control on a fixed question set, that's
unfalsifiable. This is the single thing that makes the project credible to an interviewer.

## Known weaknesses (we'll fix these, and measure the fix)
- **Aggregate/comparative questions** ("Which agreements are governed by NY law?"): top-5 can't list all matches → Stage 6 decomposition.
- **Exact terms** (defined terms, section numbers, dollar amounts): dense embeddings are fuzzy on exact strings → Stage 3 BM25/hybrid.
- **Similar clauses across contracts**: "governing law" chunks from many docs compete. Ranking can't tell which contract the
  user meant → doc filter / router.
- **No relevance check**: if retrieval is bad, the LLM still answers from bad context → Stage 7 grading and abstention.
- Scanned PDFs have no text layer (needs OCR). CUAD is mostly text-based, so we skip OCR.

## Questions to be able to answer
1. Walk me through what happens when a question comes in.
2. How did you choose chunk size? How would you choose it properly?
3. Bi-encoder vs cross-encoder: when do you use each?
4. Why does dense retrieval struggle with "Section 7.2" or "$98,196"?
5. How do you know your RAG system is any good? (→ Stage 2)
