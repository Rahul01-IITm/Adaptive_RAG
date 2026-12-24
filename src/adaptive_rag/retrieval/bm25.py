"""In-memory BM25 keyword retriever (rank_bm25). The reference keyword baseline.

BM25 scores a chunk by how often the query's words appear in it, weighted by how
rare each word is across the corpus (IDF), with diminishing returns for repeats (k1)
and a penalty for long chunks (b). It knows nothing about meaning: "terminate" and
"cancel" are unrelated words to it. But it never misses an exact term like
"Section 7.2", "most favored nation" or a company name, which is where dense
embeddings are weakest.

Trade-off vs Qdrant sparse vectors (retrieval/sparse.py): this index is rebuilt in
RAM from the stored chunks at startup (fine for ~1k chunks, not for 10M), but it
uses the exact corpus statistics and is easy to inspect.
"""

import re

from rank_bm25 import BM25Okapi

from adaptive_rag.schema import Chunk, RetrievedChunk

# Small English stopword list. Legal words like "shall", "not" and "any" are kept on
# purpose: "shall not" vs "shall" changes the meaning of a clause.
STOPWORDS = frozenset(
    "a an the of to in on at by for from with as is are was were be been this that these those "
    "it its and or which who whom what when where how there here such into than then".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")


def _stemmer():
    try:  # installed with fastembed; same Snowball stemmer that Qdrant/bm25 uses
        import py_rust_stemmers

        return py_rust_stemmers.SnowballStemmer("english").stem_word
    except ImportError:  # pragma: no cover
        return lambda w: w


_stem = _stemmer()


def tokenize(text: str) -> list[str]:
    """lowercase -> word tokens (keeps '7.2', "licensee's") -> drop stopwords -> stem."""
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def index_text(c: Chunk) -> str:
    """What every retriever indexes: title + section header, then the chunk text."""
    header = " | ".join(x for x in (c.doc_title, c.section) if x)
    return f"{header}\n{c.text}"


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("BM25Retriever needs at least one chunk (run `arag ingest`).")
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(index_text(c)) for c in chunks], k1=k1, b=b)

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[RetrievedChunk]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[RetrievedChunk] = []
        for i in order:
            if scores[i] <= 0:  # no query term in this chunk: not a keyword match at all
                break
            if doc_id and self.chunks[i].doc_id != doc_id:
                continue
            out.append(RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), retriever=self.name))
            if len(out) == k:
                break
        return out
