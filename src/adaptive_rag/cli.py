"""Command line: `uv run arag download | ingest | ask`."""

import shutil
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from adaptive_rag.config import get_settings

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()

CUAD_REPO = "theatticusproject/cuad"
DEFAULT_CATEGORIES = ["License_Agreements", "Distributor", "Franchise", "Endorsement", "Manufacturing"]


@app.command()
def download(
    per_category: int = typer.Option(4, help="Contracts to take from each category."),
    categories: list[str] = typer.Option(DEFAULT_CATEGORIES, "--category", "-c"),
    annotations: bool = typer.Option(
        True, help="Also fetch CUAD_v1.json (expert labels; seeds the eval set)."
    ),
):
    """Download a subset of CUAD contract PDFs from Hugging Face.

    Several contracts per category means comparative questions
    ("which distributor agreements allow termination for convenience?") have
    something to compare.
    """
    from huggingface_hub import HfApi, hf_hub_download

    s = get_settings()
    s.pdf_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        f
        for f in HfApi().list_repo_files(CUAD_REPO, repo_type="dataset")
        if f.endswith(".pdf") and "full_contract_pdf" in f
    )
    picked = [f for cat in categories for f in [f for f in files if f"/{cat}/" in f][:per_category]]
    for f in picked:
        local = hf_hub_download(CUAD_REPO, f, repo_type="dataset")
        shutil.copy(local, s.pdf_dir / Path(f).name)
        console.print(f"[green]✓[/] {Path(f).name}")
    if annotations:
        local = hf_hub_download(CUAD_REPO, "CUAD_v1/CUAD_v1.json", repo_type="dataset")
        shutil.copy(local, s.data_dir / "cuad" / "CUAD_v1.json")
    console.print(f"Downloaded {len(picked)} contracts to {s.pdf_dir}")


@app.command()
def ingest(pdf_dir: Path | None = typer.Option(None, help="Defaults to data/cuad/pdfs")):
    """Parse -> chunk -> embed -> upsert into Qdrant (recreates the collection)."""
    from adaptive_rag.ingest.chunk import chunk_document
    from adaptive_rag.ingest.parse import doc_id_from_path, parse_pdf, title_from_cuad_filename
    from adaptive_rag.retrieval.embeddings import FastEmbedEmbedder
    from adaptive_rag.retrieval.vector_store import QdrantVectorStore, make_client

    s = get_settings()
    pdf_dir = pdf_dir or s.pdf_dir
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise typer.BadParameter(f"No PDFs in {pdf_dir}. Run `uv run arag download` first.")

    t0 = time.perf_counter()
    all_chunks = []
    for pdf in pdfs:
        pages = parse_pdf(pdf)
        chunks = chunk_document(
            pages, doc_id_from_path(pdf), title_from_cuad_filename(pdf), s.chunk_size, s.chunk_overlap
        )
        if not chunks:
            console.print(f"[yellow]! no text extracted (scanned PDF?):[/] {pdf.name}")
        all_chunks += chunks
        console.print(f"{len(pages):>3} pages {len(chunks):>4} chunks  {pdf.name[:70]}")

    store = QdrantVectorStore(
        make_client(s.qdrant_url), s.qdrant_collection, FastEmbedEmbedder(s.embedding_model)
    )
    store.recreate()
    store.upsert(all_chunks)
    secs = time.perf_counter() - t0
    console.print(f"[bold green]Indexed {store.count()} chunks from {len(pdfs)} docs in {secs:.1f}s[/]")


@app.command()
def ask(question: str, show_context: bool = typer.Option(False, "--context", help="Print retrieved chunks.")):
    """Answer a question with the baseline RAG pipeline."""
    from adaptive_rag.llm import OpenRouterLLM
    from adaptive_rag.pipelines.baseline import BaselineRAG
    from adaptive_rag.retrieval.embeddings import FastEmbedEmbedder
    from adaptive_rag.retrieval.vector_store import QdrantVectorStore, make_client

    s = get_settings()
    store = QdrantVectorStore(
        make_client(s.qdrant_url), s.qdrant_collection, FastEmbedEmbedder(s.embedding_model)
    )
    ans = BaselineRAG(store, OpenRouterLLM(s), top_k=s.top_k).answer(question)

    console.print(f"\n[bold]Answer[/] ({ans.latency_ms:.0f} ms)\n{ans.answer}\n")
    table = Table("#", "score", "document", "section", "pages", show_lines=False)
    for i, rc in enumerate(ans.contexts, start=1):
        c = rc.chunk
        mark = "*" if i in ans.citations else ""
        table.add_row(
            f"{i}{mark}", f"{rc.score:.3f}", c.doc_title, c.section[:40], f"{c.page_start}-{c.page_end}"
        )
    console.print(table)
    if show_context:
        for i, rc in enumerate(ans.contexts, start=1):
            console.rule(f"[{i}]")
            console.print(rc.chunk.text)


if __name__ == "__main__":
    app()
