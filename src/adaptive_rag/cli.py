"""Command line: `uv run arag download | ingest | search | ask | eval-seed | eval | eval-check`."""

import shutil
import time
from collections import Counter
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import track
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
    if s.pdf_dir.exists():
        shutil.rmtree(s.pdf_dir)  # the corpus must be exactly the selection, nothing stale
    s.pdf_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        f
        for f in HfApi().list_repo_files(CUAD_REPO, repo_type="dataset")
        if f.endswith(".pdf") and "full_contract_pdf" in f
    )
    picked = []
    for cat in categories:
        # One contract per company: several files from one company are usually parts or
        # amendments of the same deal, which makes comparative questions meaningless.
        by_company: dict[str, str] = {}
        for f in files:
            if f"/{cat}/" in f:
                by_company.setdefault(Path(f).name.split("_")[0], f)
        picked += list(by_company.values())[:per_category]
    for f in picked:
        local = hf_hub_download(CUAD_REPO, f, repo_type="dataset")
        shutil.copyfile(local, s.pdf_dir / Path(f).name)
        console.print(f"[green]✓[/] {Path(f).name}")
    if annotations:
        local = hf_hub_download(CUAD_REPO, "CUAD_v1/CUAD_v1.json", repo_type="dataset")
        shutil.copyfile(local, s.data_dir / "cuad" / "CUAD_v1.json")
    console.print(f"Downloaded {len(picked)} contracts to {s.pdf_dir}")


def _store():
    from adaptive_rag.retrieval.embeddings import FastEmbedEmbedder
    from adaptive_rag.retrieval.sparse import FastEmbedSparse
    from adaptive_rag.retrieval.vector_store import QdrantVectorStore, make_client

    s = get_settings()
    embedder = FastEmbedEmbedder(s.embedding_model, cache_dir=s.model_cache_dir)
    sparse = FastEmbedSparse(s.sparse_model, avg_len=s.bm25_avg_len, cache_dir=s.model_cache_dir)
    return QdrantVectorStore(make_client(s.qdrant_url), s.qdrant_collection, embedder, sparse)


def _pipeline(retriever: str, llm, rerank: bool = False):
    """'vector' without rerank -> the frozen BaselineRAG (control group); anything else -> RetrieverRAG."""
    from adaptive_rag.pipelines.baseline import BaselineRAG
    from adaptive_rag.pipelines.rag import RetrieverRAG
    from adaptive_rag.retrieval.factory import RETRIEVERS, build_retriever

    s = get_settings()
    if retriever not in RETRIEVERS:
        raise typer.BadParameter(f"retriever must be one of {RETRIEVERS}")
    store = _store()
    if retriever == "vector" and not rerank:
        return BaselineRAG(store, llm, top_k=s.top_k)
    r = build_retriever(retriever, store, s.fetch_k, s.rrf_k, s.bm25_k1, s.bm25_b)
    if rerank:
        from adaptive_rag.retrieval.rerank import FastEmbedReranker, RerankingRetriever

        reranker = FastEmbedReranker(s.reranker_model, cache_dir=s.model_cache_dir)
        r = RerankingRetriever(r, reranker, fetch_k=s.rerank_fetch_k)
    return RetrieverRAG(r, llm, top_k=s.top_k)


@app.command()
def ingest(pdf_dir: Path | None = typer.Option(None, help="Defaults to data/cuad/pdfs")):
    """Parse -> chunk -> embed -> upsert into Qdrant (recreates the collection)."""
    from adaptive_rag.ingest.chunk import chunk_document
    from adaptive_rag.ingest.parse import doc_id_from_path, parse_pdf, title_from_cuad_filename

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

    store = _store()
    store.recreate()
    store.upsert(all_chunks)
    secs = time.perf_counter() - t0
    console.print(f"[bold green]Indexed {store.count()} chunks from {len(pdfs)} docs in {secs:.1f}s[/]")


@app.command()
def search(
    query: str,
    retriever: str = typer.Option("", help="vector|bm25|sparse|hybrid|hybrid_qdrant (default: config)."),
    rerank: bool = typer.Option(False, "--rerank", help="Cross-encoder rerank of the top candidates."),
    k: int = typer.Option(5),
):
    """Retrieval only, no LLM: see what each retriever returns for a query."""
    s = get_settings()
    pipe = _pipeline(retriever or s.retriever, None, rerank or s.rerank)
    pipe.top_k = k
    table = Table("#", "score", "document", "section", "pages", title=f"retriever={pipe.name}")
    for i, rc in enumerate(pipe.retrieve(query), start=1):
        c = rc.chunk
        table.add_row(str(i), f"{rc.score:.3f}", c.doc_title, c.section[:40], f"{c.page_start}-{c.page_end}")
    console.print(table)


@app.command()
def ask(
    question: str,
    show_context: bool = typer.Option(False, "--context", help="Print retrieved chunks."),
    retriever: str = typer.Option("", help="vector|bm25|sparse|hybrid|hybrid_qdrant (default: config)."),
    rerank: bool = typer.Option(False, "--rerank", help="Cross-encoder rerank of the top candidates."),
):
    """Answer a question (default retriever: vector = the frozen baseline)."""
    from adaptive_rag.llm import OpenRouterLLM

    s = get_settings()
    ans = _pipeline(retriever or s.retriever, OpenRouterLLM(s), rerank or s.rerank).answer(question)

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


@app.command("eval-seed")
def eval_seed(
    n_factual: int = typer.Option(40, help="Factual questions to sample from CUAD labels."),
    n_comparative: int = typer.Option(12),
    force: bool = typer.Option(False, help="Overwrite eval/questions.jsonl (your edits will be lost!)."),
):
    """Build eval/questions.jsonl = CUAD-generated drafts + eval/manual_questions.jsonl."""
    from adaptive_rag.evaluation.dataset import load_questions, save_questions
    from adaptive_rag.evaluation.seed import generate

    s = get_settings()
    out = s.eval_dir / "questions.jsonl"
    if out.exists() and not force:
        raise typer.BadParameter(f"{out} exists and may contain your edits. Use --force to overwrite.")
    factual, comparative = generate(s.data_dir / "cuad" / "CUAD_v1.json", s.pdf_dir, n_factual, n_comparative)
    for i, q in enumerate(factual, 1):
        q.id = f"cuad_fact_{i:02d}"
    for i, q in enumerate(comparative, 1):
        q.id = f"cuad_comp_{i:02d}"
    manual_path = s.eval_dir / "manual_questions.jsonl"
    manual = load_questions(manual_path) if manual_path.exists() else []
    questions = factual + comparative + manual
    save_questions(questions, out)
    counts = Counter(q.type for q in questions)
    console.print(f"Wrote {len(questions)} questions to {out}: {dict(counts)}")
    console.print("[yellow]Review the CUAD drafts (reviewed=false): fix wording, delete bad ones.[/]")


@app.command("eval")
def run_eval(
    mode: str = typer.Option("retrieval", help="retrieval (free, fast) or full (LLM answers + judge)."),
    limit: int = typer.Option(0, help="Only the first N questions (0 = all)."),
    qtype: str = typer.Option("", "--type", help="Only one question type."),
    notes: str = typer.Option("", help="Free text saved with the run, e.g. 'chunk 800'."),
    retriever: str = typer.Option("", help="vector|bm25|sparse|hybrid|hybrid_qdrant (default: config)."),
    rerank: bool = typer.Option(False, "--rerank", help="Cross-encoder rerank of the top candidates."),
):
    """Score a pipeline on eval/questions.jsonl and append a row to eval/results.csv."""
    from adaptive_rag.evaluation.dataset import load_questions
    from adaptive_rag.evaluation.judge import Judge
    from adaptive_rag.evaluation.runner import by_type, evaluate_question, summarize, write_outputs
    from adaptive_rag.llm import OpenRouterLLM

    if mode not in ("retrieval", "full"):
        raise typer.BadParameter("mode must be 'retrieval' or 'full'")
    s = get_settings()
    questions = load_questions(s.eval_dir / "questions.jsonl")
    if qtype:
        questions = [q for q in questions if q.type == qtype]
    if limit:
        questions = questions[:limit]

    llm = OpenRouterLLM(s) if mode == "full" else None
    retriever = retriever or s.retriever
    rerank = rerank or s.rerank
    pipeline = _pipeline(retriever, llm, rerank)
    if rerank:
        notes = f"reranker={s.reranker_model} fetch_k={s.rerank_fetch_k} {notes}".strip()
    if retriever in ("hybrid", "hybrid_qdrant"):
        notes = f"fetch_k={s.fetch_k} rrf_k={s.rrf_k} {notes}".strip()
    if retriever in ("bm25", "hybrid"):
        notes = f"bm25 k1={s.bm25_k1} b={s.bm25_b} {notes}".strip()
    judge = Judge(llm, model=s.judge_model) if llm else None

    rows = [evaluate_question(q, pipeline, judge) for q in track(questions, description="Evaluating")]
    summary = summarize(rows)
    meta = {
        "pipeline": pipeline.name, "mode": mode, "top_k": s.top_k, "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap, "embedding_model": s.embedding_model,
        "answer_model": s.answer_model if llm else "", "judge_model": s.judge_model if llm else "",
        "notes": notes,
    }  # fmt: skip
    run_file = write_outputs(rows, summary, meta, s.eval_dir)
    _print_report(by_type(rows), summary, mode)
    console.print(f"Per-question details: {run_file}\nSummary row appended to {s.eval_dir / 'results.csv'}")


@app.command("eval-check")
def eval_check():
    """Verify every gold span is reachable with the current chunking settings (run after changing them)."""
    from collections import defaultdict

    from adaptive_rag.evaluation.dataset import load_questions
    from adaptive_rag.evaluation.matching import unreachable_gold
    from adaptive_rag.ingest.chunk import chunk_document
    from adaptive_rag.ingest.parse import doc_id_from_path, parse_pdf, title_from_cuad_filename

    s = get_settings()
    questions = load_questions(s.eval_dir / "questions.jsonl")
    chunks: dict[str, list[str]] = defaultdict(list)
    for pdf in sorted(s.pdf_dir.glob("*.pdf")):
        pages = parse_pdf(pdf)
        for c in chunk_document(
            pages, doc_id_from_path(pdf), title_from_cuad_filename(pdf), s.chunk_size, s.chunk_overlap
        ):
            chunks[c.doc_id].append(c.text)
    bad = unreachable_gold(questions, chunks)
    n_gold = sum(len(q.gold) for q in questions)
    for qid, span in bad:
        console.print(f"[red]unreachable[/] {qid}: {span[:90]}")
    console.print(f"{n_gold - len(bad)}/{n_gold} gold spans reachable with chunk_size={s.chunk_size}")
    if bad:
        raise typer.Exit(1)


def _print_report(types: dict[str, dict], overall: dict, mode: str) -> None:
    cols = ["n", "hit", "recall", "mrr", "doc_recall"]
    if mode == "full":
        cols += ["correctness", "faithfulness", "citation_hit", "oos_abstain", "false_abstain"]
    cols += ["latency_p50_ms"]
    table = Table("type", *cols, title=f"Eval ({mode})")
    fmt = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    for t, m in types.items():
        table.add_row(t, *[fmt(m.get(c)) for c in cols])
    table.add_row("[bold]ALL[/]", *[f"[bold]{fmt(overall.get(c))}[/]" for c in cols])
    console.print(table)


if __name__ == "__main__":
    app()
