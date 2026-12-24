"""Deciding whether a retrieved chunk "contains" a gold span.

CUAD's text and our PyMuPDF text differ in whitespace, line breaks and punctuation, so we
compare *normalized* text: lowercase alphanumeric words only. (Measured on our 20 docs:
468/472 = 99% of expert spans are found verbatim after normalization.)

A chunk is relevant to a gold span if it is from the same document AND either:
  * the chunk contains the whole span (the common case), or
  * the span is long and was split across chunks: the chunk covers >= `min_coverage`
    of the span's word 5-grams (shingles).
"""

import re

SHINGLE = 5


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _shingles(words: list[str], n: int = SHINGLE) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def span_coverage(span: str, chunk_text: str) -> float:
    """Fraction of the span found in the chunk, from 0 to 1."""
    s, c = normalize(span), normalize(chunk_text)
    if not s:
        return 0.0
    if s in c:
        return 1.0
    sw = s.split()
    if len(sw) < SHINGLE * 2:  # short span: all-or-nothing
        return 0.0
    span_sh = _shingles(sw)
    return len(span_sh & _shingles(c.split())) / len(span_sh)


def is_relevant(
    chunk_doc_id: str, chunk_text: str, gold_doc_id: str, gold_text: str, min_coverage=0.5
) -> bool:
    return chunk_doc_id == gold_doc_id and span_coverage(gold_text, chunk_text) >= min_coverage


def find_page(pages: list[str], span: str) -> int | None:
    """1-based page where the span starts (best effort), for human-readable gold records."""
    s = normalize(span)
    head = " ".join(s.split()[:8])
    for i, p in enumerate(pages, start=1):
        if head and head in normalize(p):
            return i
    return None


def unreachable_gold(
    questions, chunks_by_doc: dict[str, list[str]], min_coverage=0.5
) -> list[tuple[str, str]]:
    """(question_id, span) pairs that NO indexed chunk covers. These make a question impossible,
    so hit@k would be capped below 1.0 by the chunker rather than by retrieval. Should be empty."""
    bad = []
    for q in questions:
        for g in q.gold:
            texts = chunks_by_doc.get(g.doc_id, [])
            if not any(span_coverage(g.text, t) >= min_coverage for t in texts):
                bad.append((q.id, g.text))
    return bad
