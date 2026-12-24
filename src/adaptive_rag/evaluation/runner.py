"""Run a pipeline over the eval set, score it, and record the results.

Two modes:
  retrieval  only calls pipeline.retrieve(): free, ~seconds, deterministic. Use it for every
             retrieval experiment (chunk size, BM25, hybrid, reranker).
  full       calls pipeline.answer() + the LLM judge. Costs API calls. Use it at milestones.

Outputs:
  eval/runs/<timestamp>_<pipeline>_<mode>.jsonl   one line per question (what was retrieved, scores)
  eval/results.csv                                 one summary row per run, so runs can be compared over time
"""

import csv
import json
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Protocol

from adaptive_rag.evaluation.dataset import QUESTION_TYPES, EvalQuestion
from adaptive_rag.evaluation.judge import Judge, is_abstention
from adaptive_rag.evaluation.metrics import percentile, relevance_matrix, relevant_ranks, retrieval_scores
from adaptive_rag.pipelines.baseline import format_context
from adaptive_rag.schema import Answer, RetrievedChunk

CSV_FIELDS = [
    "timestamp", "git_sha", "pipeline", "mode", "n", "top_k", "chunk_size", "chunk_overlap",
    "embedding_model", "answer_model", "judge_model",
    "hit", "recall", "mrr", "doc_recall",
    *[f"hit_{t}" for t in QUESTION_TYPES if t != "out_of_scope"],
    "recall_comparative", "recall_multi_hop",
    "correctness", "faithfulness", "citation_hit", "oos_abstain", "false_abstain",
    "latency_p50_ms", "latency_p95_ms", "notes",
]  # fmt: skip


class Pipeline(Protocol):
    name: str

    def retrieve(self, question: str) -> list[RetrievedChunk]: ...
    def answer(self, question: str) -> Answer: ...


def _avg(rows: list[dict], key: str, where: Callable[[dict], bool] = lambda r: True) -> float | None:
    vals = [r[key] for r in rows if where(r) and r.get(key) is not None]
    return round(mean(vals), 4) if vals else None


def evaluate_question(q: EvalQuestion, pipeline: Pipeline, judge: Judge | None) -> dict:
    t0 = time.perf_counter()
    ans = pipeline.answer(q.question) if judge else None
    retrieved = ans.contexts if ans else pipeline.retrieve(q.question)
    latency = (time.perf_counter() - t0) * 1000

    rec: dict = {
        "id": q.id,
        "type": q.type,
        "question": q.question,
        "latency_ms": round(latency, 1),
        "retrieved": [
            {"rank": i + 1, "doc_id": r.chunk.doc_id, "section": r.chunk.section, "score": round(r.score, 4)}
            for i, r in enumerate(retrieved)
        ],
        "relevant_ranks": relevant_ranks(q, retrieved),
        **retrieval_scores(q, retrieved),
    }
    if ans is None:
        return rec

    abstained = is_abstention(ans.answer)
    rec.update(answer=ans.answer, citations=ans.citations, abstained=abstained)
    if not q.answerable:
        rec["abstain_correct"] = float(abstained)
        return rec
    rel = relevance_matrix(q, retrieved)
    rec["citation_hit"] = float(any(any(rel[c - 1]) for c in ans.citations)) if ans.citations else 0.0
    if abstained:
        rec["correctness"], rec["correctness_reason"] = 0.0, "abstained"
    else:
        rec["correctness"], rec["correctness_reason"] = judge.correctness(
            q.question, q.reference_answer, ans.answer
        )
        rec["faithfulness"] = judge.faithfulness(ans.answer, format_context(retrieved))
    return rec


def summarize(rows: list[dict]) -> dict:
    answerable = lambda r: r["type"] != "out_of_scope"  # noqa: E731
    s: dict = {
        "n": len(rows),
        **{m: _avg(rows, m) for m in ("hit", "recall", "mrr", "doc_recall")},
        **{
            f"hit_{t}": _avg(rows, "hit", lambda r, t=t: r["type"] == t)
            for t in QUESTION_TYPES
            if t != "out_of_scope"
        },
        "recall_comparative": _avg(rows, "recall", lambda r: r["type"] == "comparative"),
        "recall_multi_hop": _avg(rows, "recall", lambda r: r["type"] == "multi_hop"),
        "correctness": _avg(rows, "correctness"),
        "faithfulness": _avg(rows, "faithfulness"),
        "citation_hit": _avg(rows, "citation_hit"),
        "oos_abstain": _avg(rows, "abstain_correct"),
        "latency_p50_ms": round(percentile([r["latency_ms"] for r in rows], 0.5), 1),
        "latency_p95_ms": round(percentile([r["latency_ms"] for r in rows], 0.95), 1),
    }
    answered = [r for r in rows if answerable(r) and "abstained" in r]
    s["false_abstain"] = round(mean(float(r["abstained"]) for r in answered), 4) if answered else None
    return s


def by_type(rows: list[dict]) -> dict[str, dict]:
    return {
        t: summarize([r for r in rows if r["type"] == t])
        for t in QUESTION_TYPES
        if any(r["type"] == t for r in rows)
    }


def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "src"], capture_output=True, text=True
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except OSError:
        return "unknown"


def write_outputs(rows: list[dict], summary: dict, meta: dict, out_dir: Path) -> Path:
    runs = out_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_file = runs / f"{stamp}_{meta['pipeline']}_{meta['mode']}.jsonl"
    run_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    csv_path = out_dir / "results.csv"
    new = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({"timestamp": stamp, "git_sha": git_sha(), **meta, **summary})
    return run_file
