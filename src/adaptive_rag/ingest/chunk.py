"""Section-aware chunking for contracts.

Why not just fixed-size windows? A fixed window happily glues the end of
"Termination" onto the start of "Governing Law". The embedding of that chunk is
then a blur of two topics and matches neither query well. Contracts have a
strong structure (ARTICLE / Section 2.1 / ALL-CAPS headings), so we:

1. Split the document into sections at heading lines.
2. Merge tiny sections forward (a lone "ARTICLE I" line is not a useful chunk).
3. Split long sections into overlapping windows that end on sentence/line
   boundaries where possible.
4. Track which page every character came from, so chunks know their pages.

Trade-off to remember for interviews: bigger chunks = more context per hit but
noisier embeddings and fewer distinct hits in top-k; smaller chunks = precise
matches but answers can be cut in half. Overlap is the cheap insurance against
the cut.
"""

import bisect
import re
from dataclasses import dataclass, field

from adaptive_rag.schema import Chunk

_HEADING_PATTERNS = [
    # "ARTICLE IV", "Section 3.", "SECTION 12 - TERM"
    re.compile(r"^(article|section)\s+[ivxlc\d]+(\.\d+)*\b", re.IGNORECASE),
    # "1. DEFINITIONS", "2.1 Term of Agreement", "10. Governing Law."
    re.compile(r"^\d{1,2}(\.\d{1,2})*\.?\s+[A-Z][^.]{1,80}\.?$"),
    # "EXCLUSIVITY", "TERMINATION AND RENEWAL"
    re.compile(r"^[A-Z][A-Z0-9 ,&/\-().']{3,80}$"),
]
# Inline heading: "1. GRANT. Grantor hereby grants..." / "Section 2.1 Term of Agreement. The term..."
_INLINE_HEADING = re.compile(
    r"^((?:(?:article|section)\s+)?\d{1,2}(?:\.\d{1,2})*\.?)\s+([A-Z][A-Za-z ,&/\-']{1,60}?)\.\s+\S",
    re.IGNORECASE,
)
_SMALL_WORDS = {"of", "and", "or", "the", "to", "for", "in", "on", "a", "an", "by", "with"}
_NOISE = re.compile(r"^(page\s+)?\d+(\s+of\s+\d+)?$|^-\s*\d+\s*-$", re.IGNORECASE)

MIN_SECTION_CHARS = 300


def _is_caption(text: str) -> bool:
    """'GRANT', 'Term of Agreement' -> True; 'The Company shall pay' -> False."""
    words = text.split()
    return 0 < len(words) <= 8 and all(w[0].isupper() or w.lower() in _SMALL_WORDS for w in words)


def heading_label(line: str) -> str | None:
    """Return a section label if `line` starts a new section, else None."""
    line = line.strip()
    if sum(c.isalpha() for c in line) < 3:
        return None
    m = _INLINE_HEADING.match(line)
    if m and _is_caption(m.group(2)):
        return f"{m.group(1)} {m.group(2)}"
    if len(line) <= 100 and any(p.match(line) for p in _HEADING_PATTERNS):
        return line[:80]
    return None


def is_heading(line: str) -> bool:
    return heading_label(line) is not None


@dataclass
class _Section:
    heading: str
    lines: list[str] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)  # page of each line

    def char_len(self) -> int:
        return sum(len(line) + 1 for line in self.lines)


def _split_sections(pages: list[str]) -> list[_Section]:
    sections = [_Section(heading="")]
    for page_no, page_text in enumerate(pages, start=1):
        for raw in page_text.splitlines():
            line = " ".join(raw.split())  # collapse whitespace
            if not line or _NOISE.match(line):
                continue
            label = heading_label(line)
            if label:
                sections.append(_Section(heading=label))
            sections[-1].lines.append(line)
            sections[-1].pages.append(page_no)
    return [s for s in sections if s.lines]


def _merge_small(sections: list[_Section]) -> list[_Section]:
    merged: list[_Section] = []
    carry: _Section | None = None
    for sec in sections:
        if carry is not None:
            heading = " / ".join(h for h in (carry.heading, sec.heading) if h)
            sec = _Section(heading[:120], carry.lines + sec.lines, carry.pages + sec.pages)
            carry = None
        if sec.char_len() < MIN_SECTION_CHARS:
            carry = sec
        else:
            merged.append(sec)
    if carry is not None:  # leftover tail: attach to the previous section
        if merged:
            merged[-1].lines += carry.lines
            merged[-1].pages += carry.pages
        else:
            merged.append(carry)
    return merged


def split_windows(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) spans of at most `size` chars, overlapping by ~`overlap`,
    preferring to end at a sentence end or newline in the second half of a window."""
    if size <= overlap:
        raise ValueError("chunk size must be larger than overlap")
    n = len(text)
    if n <= size:
        return [(0, n)]
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + size, n)
        if end < n:
            lo = start + size // 2
            cut = max(text.rfind(". ", lo, end), text.rfind("\n", lo, end))
            if cut != -1:
                end = cut + 1
        spans.append((start, end))
        if end >= n:
            return spans
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)  # don't start mid-word
        start = space + 1 if space != -1 else next_start


def chunk_document(
    pages: list[str],
    doc_id: str,
    doc_title: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in _merge_small(_split_sections(pages)):
        # Join lines and remember the char offset where each line starts,
        # so we can map any span back to its pages.
        offsets, pos = [], 0
        for line in sec.lines:
            offsets.append(pos)
            pos += len(line) + 1
        text = "\n".join(sec.lines)

        for start, end in split_windows(text, chunk_size, chunk_overlap):
            body = text[start:end].strip()
            if not body:
                continue
            first = bisect.bisect_right(offsets, start) - 1
            last = bisect.bisect_right(offsets, max(start, end - 1)) - 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{len(chunks)}",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    section=sec.heading,
                    page_start=sec.pages[first],
                    page_end=sec.pages[last],
                    text=body,
                )
            )
    return chunks
