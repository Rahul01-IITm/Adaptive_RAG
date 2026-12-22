import pytest

from adaptive_rag.ingest.chunk import chunk_document, heading_label, is_heading, split_windows

FILLER = "The parties agree to the terms set out herein. " * 12  # ~570 chars


@pytest.mark.parametrize(
    "line",
    [
        "ARTICLE IV",
        "Section 3.2 Payment",
        "1. DEFINITIONS",
        "2.1 Term of Agreement",
        "TERMINATION AND RENEWAL",
    ],
)
def test_detects_contract_headings(line):
    assert is_heading(line)


@pytest.mark.parametrize(
    "line",
    ["the Distributor shall pay all fees within thirty days.", "12", "Page 3 of 10", "A" * 150, ""],
)
def test_ignores_non_headings(line):
    assert not is_heading(line)


@pytest.mark.parametrize(
    ("line", "label"),
    [
        (
            "1. GRANT. Grantor hereby grants to Grantee a franchise to construct and operate a system.",
            "1. GRANT",
        ),
        (
            "2.1 Term of Agreement. This Agreement shall remain in force for five (5) years from now.",
            "2.1 Term of Agreement",
        ),
        (
            "Section 4 Payment. Licensee shall pay all amounts due within thirty days of the invoice date.",
            "Section 4 Payment",
        ),
    ],
)
def test_detects_inline_headings(line, label):
    assert heading_label(line) == label


def test_numbered_sentence_is_not_an_inline_heading():
    line = "2. The Company shall pay. All fees are due within thirty days of the invoice date, net of taxes."
    assert heading_label(line) is None


def test_windows_cover_text_and_respect_size():
    text = ("Sentence number one is here. " * 200).strip()
    spans = split_windows(text, size=500, overlap=100)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(e - s <= 500 for s, e in spans)
    # consecutive windows overlap (no gaps)
    assert all(nxt[0] < cur[1] for cur, nxt in zip(spans, spans[1:], strict=False))


def test_windows_reject_bad_config():
    with pytest.raises(ValueError):
        split_windows("abc", size=100, overlap=100)


def test_chunks_follow_sections_and_pages():
    pages = [
        f"1. DEFINITIONS\n{FILLER}\n2. TERM\n{FILLER}",
        f"3. TERMINATION\n{FILLER}\n7\n",  # "7" is a page number -> dropped
    ]
    chunks = chunk_document(pages, "doc", "Acme - License", chunk_size=2000, chunk_overlap=200)
    assert [c.section for c in chunks] == ["1. DEFINITIONS", "2. TERM", "3. TERMINATION"]
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (1, 1), (2, 2)]
    assert chunks[2].text.endswith("herein.")  # page-number noise removed
    assert len({c.chunk_id for c in chunks}) == 3


def test_tiny_sections_merge_forward():
    pages = ["ARTICLE I\nDEFINITIONS\n" + FILLER]
    chunks = chunk_document(pages, "doc", "t")
    assert len(chunks) == 1
    assert chunks[0].section == "ARTICLE I / DEFINITIONS"


def test_section_spanning_pages():
    pages = [f"5. INDEMNIFICATION\n{FILLER}", FILLER]
    chunks = chunk_document(pages, "doc", "t", chunk_size=5000, chunk_overlap=200)
    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_long_section_is_split_with_overlap():
    pages = [f"4. PAYMENT\n{FILLER * 5}"]
    chunks = chunk_document(pages, "doc", "t", chunk_size=800, chunk_overlap=150)
    assert len(chunks) > 3
    assert all(len(c.text) <= 800 for c in chunks)
    assert all(c.section == "4. PAYMENT" for c in chunks)
