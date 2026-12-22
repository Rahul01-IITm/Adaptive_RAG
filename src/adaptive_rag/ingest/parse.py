"""PDF -> list of page texts, using PyMuPDF.

We keep pages separate (instead of one big string) so every chunk can carry
page numbers for citations.
"""

import re
from pathlib import Path

import pymupdf


def parse_pdf(path: Path) -> list[str]:
    """Return the text of each page, in order (index 0 = page 1)."""
    with pymupdf.open(path) as doc:
        # sort=True orders text blocks top-left -> bottom-right, which fixes
        # most multi-column / out-of-order extraction issues.
        return [page.get_text("text", sort=True) for page in doc]


def doc_id_from_path(path: Path) -> str:
    """A short, stable, filesystem-safe id."""
    return re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_")[:120]


def title_from_cuad_filename(path: Path) -> str:
    """CUAD names look like
    'CreditcardscomInc_20070810_S-1_EX-10.33_362297_EX-10.33_Affiliate Agreement.pdf'.
    We turn that into 'CreditcardscomInc - Affiliate Agreement'.
    """
    parts = path.stem.split("_")
    if len(parts) >= 3:
        return f"{parts[0]} - {parts[-1]}"
    return path.stem
