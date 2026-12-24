"""Generate DRAFT eval questions from CUAD's expert annotations.

CUAD gives, for each contract and each of 41 clause categories, the exact spans a lawyer
highlighted. We turn those into natural questions with known gold evidence:

  * factual: one contract, one clause type, e.g. "Which law governs the Fuse Medical distributor agreement?"
  * comparative: one clause type across all contracts of a category, so every contract's span is gold.

Everything generated is marked reviewed=false: a human should read each one, fix awkward
wording, and delete questions that don't make sense. Exact-term, multi-hop and out-of-scope
questions need a human who has read the contracts; they live in eval/manual_questions.jsonl.
"""

import json
import random
import re
from pathlib import Path

from adaptive_rag.evaluation.dataset import EvalQuestion, Gold
from adaptive_rag.evaluation.matching import find_page, normalize
from adaptive_rag.ingest.parse import doc_id_from_path, parse_pdf

# CUAD category -> question template ({doc} = "the Fuse Medical distributor agreement").
# Only categories whose answers are clause-length text; "Parties"/"Document Name" spans are
# single words, which make poor retrieval targets.
FACTUAL_TEMPLATES: dict[str, str] = {
    "Governing Law": "Which jurisdiction's law governs {doc}?",
    "Expiration Date": "When does {doc} expire, or how long is its initial term?",
    "Renewal Term": "Does {doc} renew automatically, and for how long?",
    "Effective Date": "When does {doc} become effective?",
    "Agreement Date": "On what date was {doc} signed or dated?",
    "Anti-Assignment": "Can a party assign {doc} without the other party's consent?",
    "Non-Compete": "What non-compete restrictions does {doc} impose?",
    "Exclusivity": "What exclusivity obligations are in {doc}?",
    "Termination For Convenience": "Can {doc} be terminated for convenience, and with how much notice?",
    "Cap On Liability": "How is liability limited or capped under {doc}?",
    "Insurance": "What insurance must be maintained under {doc}?",
    "Audit Rights": "What audit or inspection rights exist under {doc}?",
    "Minimum Commitment": "What minimum purchase or performance commitments does {doc} require?",
    "Revenue/Profit Sharing": "How are revenues, royalties or profits shared under {doc}?",
    "License Grant": "What license is granted under {doc}?",
    "Change Of Control": "What happens under {doc} if a party undergoes a change of control?",
    "Ip Ownership Assignment": "Who owns intellectual property created under {doc}?",
    "Post-Termination Services": "What obligations continue after {doc} terminates?",
    "Covenant Not To Sue": "Does {doc} restrict a party from challenging or suing over the other's IP?",
    "Rofr/Rofo/Rofn": "Does {doc} give any right of first refusal, offer or negotiation?",
    "Liquidated Damages": "Does {doc} specify liquidated damages or termination fees?",
    "No-Solicit Of Employees": "Does {doc} restrict soliciting or hiring the other party's employees?",
    "Non-Disparagement": "Does {doc} contain a non-disparagement obligation?",
    "Volume Restriction": "Does {doc} limit the volume or quantity of products or use?",
    "Warranty Duration": "How long do warranties last under {doc}?",
}

# Clause types compared across every contract of one agreement category.
COMPARATIVE_TEMPLATES: dict[str, str] = {
    "Governing Law": "Compare the governing law of the {category} agreements.",
    "Expiration Date": "Compare the term length of the {category} agreements.",
    "Anti-Assignment": "Which {category} agreements restrict assignment, and how do they differ?",
    "Exclusivity": "Which {category} agreements grant exclusivity, and to whom?",
    "Insurance": "Compare the insurance requirements across the {category} agreements.",
    "Audit Rights": "Which {category} agreements give audit rights, and to which party?",
}

# Our download categories -> words used in questions.
CATEGORY_WORDS = {
    "License Agreement": "license",
    "Content License Agreement": "license",
    "Trademark License Agreement": "license",
    "Distributor Agreement": "distributor",
    "Franchise Agreement": "franchise",
    "Endorsement Agreement": "endorsement",
    "Manufacturing Agreement": "manufacturing",
}


def split_camel(name: str) -> str:
    """'InnerscopeHearingTechnologiesInc' -> 'Innerscope Hearing Technologies'."""
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).split()
    while words and words[-1] in {"Inc", "Corp", "Ltd", "Company", "Co", "LLC"}:
        words.pop()
    return " ".join(words)


def agreement_kind(pdf: Path) -> str:
    """Filename tail, e.g. 'Distributor Agreement' (trailing part numbers removed)."""
    return re.sub(r"\d+$", "", pdf.stem.split("_")[-1]).strip()


def doc_phrase(pdf: Path) -> str:
    """'the Fuse Medical distributor agreement'."""
    return f"the {split_camel(pdf.stem.split('_')[0])} {agreement_kind(pdf).lower()}"


def _clean_spans(answers: list[dict]) -> list[str]:
    seen, out = set(), []
    for a in answers:
        t = " ".join(a["text"].split())
        # >= 4 words: single words ("Delaware") would match too many chunks.
        # "___": unsigned template blanks are not real answers.
        if len(t.split()) >= 4 and "___" not in t and normalize(t) not in seen:
            seen.add(normalize(t))
            out.append(t)
    return out


def generate(
    cuad_json: Path,
    pdf_dir: Path,
    n_factual: int = 40,
    n_comparative: int = 12,
    max_per_doc: int = 3,
    seed: int = 13,
) -> tuple[list[EvalQuestion], list[EvalQuestion]]:
    labels = {d["title"]: d["paragraphs"][0]["qas"] for d in json.loads(cuad_json.read_text())["data"]}
    pdfs = sorted(pdf_dir.glob("*.pdf"))

    candidates: list[EvalQuestion] = []
    by_cat_kind: dict[tuple[str, str], list[tuple[Path, list[str], list[str]]]] = {}
    for pdf in pdfs:
        if pdf.stem not in labels:
            continue
        pages = parse_pdf(pdf)
        doc_text = normalize(" ".join(pages))
        doc_id = doc_id_from_path(pdf)
        for qa in labels[pdf.stem]:
            cat = qa["id"].split("__")[-1]
            spans = [s for s in _clean_spans(qa["answers"]) if normalize(s) in doc_text]
            if not spans:
                continue
            kind = CATEGORY_WORDS.get(agreement_kind(pdf), agreement_kind(pdf).lower())
            by_cat_kind.setdefault((cat, kind), []).append((pdf, spans, pages))
            if cat in FACTUAL_TEMPLATES:
                candidates.append(
                    EvalQuestion(
                        id="",
                        type="factual",
                        question=FACTUAL_TEMPLATES[cat].format(doc=doc_phrase(pdf)),
                        gold=[Gold(doc_id=doc_id, text=s, page=find_page(pages, s)) for s in spans[:3]],
                        reference_answer=" ... ".join(spans[:3]),
                        source=f"cuad:{cat}",
                    )
                )

    # Sample factual questions so no clause type or contract dominates: round-robin over
    # categories, shuffled with a fixed seed so the set is reproducible.
    rng = random.Random(seed)
    rng.shuffle(candidates)
    buckets: dict[str, list[EvalQuestion]] = {}
    for q in candidates:
        buckets.setdefault(q.source, []).append(q)
    factual: list[EvalQuestion] = []
    per_doc: dict[str, int] = {}
    while len(factual) < n_factual and any(buckets.values()):
        for src in sorted(buckets):
            while buckets[src] and len(factual) < n_factual:
                q = buckets[src].pop()
                doc = q.gold[0].doc_id
                if per_doc.get(doc, 0) < max_per_doc:  # long, heavily-annotated contracts would dominate
                    per_doc[doc] = per_doc.get(doc, 0) + 1
                    factual.append(q)
                    break

    comparative: list[EvalQuestion] = []
    for (cat, kind), docs in sorted(by_cat_kind.items()):
        if cat in COMPARATIVE_TEMPLATES and len(docs) >= 3:
            gold = [
                Gold(doc_id=doc_id_from_path(pdf), text=spans[0], page=find_page(pages, spans[0]))
                for pdf, spans, pages in docs
            ]
            comparative.append(
                EvalQuestion(
                    id="",
                    type="comparative",
                    question=COMPARATIVE_TEMPLATES[cat].format(category=kind),
                    gold=gold,
                    reference_answer=" | ".join(f"{doc_phrase(pdf)}: {spans[0]}" for pdf, spans, _ in docs),
                    source=f"cuad:{cat}",
                )
            )
    # Keep n_comparative, rotating across clause types.
    rng.shuffle(comparative)
    comp_buckets: dict[str, list[EvalQuestion]] = {}
    for q in comparative:
        comp_buckets.setdefault(q.source, []).append(q)
    picked: list[EvalQuestion] = []
    while len(picked) < n_comparative and any(comp_buckets.values()):
        for src in sorted(comp_buckets):
            if comp_buckets[src] and len(picked) < n_comparative:
                picked.append(comp_buckets[src].pop())
    return factual, picked
