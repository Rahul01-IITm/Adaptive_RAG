import json

import pymupdf
import pytest

from adaptive_rag.evaluation.dataset import EvalQuestion, Gold, load_questions, save_questions
from adaptive_rag.evaluation.judge import Judge, is_abstention
from adaptive_rag.evaluation.matching import is_relevant, normalize, span_coverage
from adaptive_rag.evaluation.metrics import percentile, relevant_ranks, retrieval_scores
from adaptive_rag.evaluation.runner import evaluate_question, summarize
from adaptive_rag.evaluation.seed import doc_phrase, generate, split_camel
from adaptive_rag.schema import Answer, Chunk, RetrievedChunk
from tests.conftest import FakeLLM

LAW = "This Agreement shall be governed by the laws of the State of Delaware."
TERM = "The initial term of this Agreement is five (5) years from the Effective Date."


def rc(doc: str, text: str, i: int = 0) -> RetrievedChunk:
    c = Chunk(
        chunk_id=f"{doc}::{i}", doc_id=doc, doc_title=doc, section="", page_start=1, page_end=1, text=text
    )
    return RetrievedChunk(chunk=c, score=1.0, retriever="vector")


# ---------- matching ----------
def test_normalize_ignores_case_punctuation_and_whitespace():
    assert normalize("The  “Term”,\nshall\tBE 5-years.") == "the term shall be 5 years"


def test_span_found_despite_formatting_differences():
    chunk = "12. GOVERNING LAW.\nThis Agreement shall be governed by the laws of the\nState of Delaware. X"
    assert span_coverage(LAW, chunk) == 1.0


def test_long_span_split_across_chunks_counts_partially():
    span = " ".join(f"word{i}" for i in range(40))
    first_half = " ".join(f"word{i}" for i in range(25))
    assert 0.4 < span_coverage(span, first_half) < 0.7


def test_relevance_requires_same_document():
    assert is_relevant("a", LAW, "a", LAW)
    assert not is_relevant("b", LAW, "a", LAW)  # same clause text in another contract is not evidence


# ---------- retrieval metrics ----------
def test_retrieval_scores_single_gold():
    q = EvalQuestion(id="q", type="factual", question="?", gold=[Gold(doc_id="a", text=LAW)])
    got = [rc("a", TERM), rc("a", LAW), rc("b", LAW)]
    s = retrieval_scores(q, got)
    assert s == {"hit": 1.0, "recall": 1.0, "mrr": 0.5, "doc_recall": 1.0}
    assert relevant_ranks(q, got) == [2]


def test_comparative_recall_counts_each_gold_span():
    gold = [Gold(doc_id=d, text=LAW) for d in ("a", "b", "c", "d")]
    q = EvalQuestion(id="q", type="comparative", question="?", gold=gold)
    s = retrieval_scores(q, [rc("a", LAW), rc("x", LAW)])
    assert s["hit"] == 1.0 and s["recall"] == 0.25 and s["doc_recall"] == 0.25


def test_miss_scores_zero():
    q = EvalQuestion(id="q", type="factual", question="?", gold=[Gold(doc_id="a", text=LAW)])
    assert retrieval_scores(q, [rc("a", TERM)]) == {"hit": 0.0, "recall": 0.0, "mrr": 0.0, "doc_recall": 1.0}


def test_out_of_scope_has_no_retrieval_scores():
    assert retrieval_scores(EvalQuestion(id="q", type="out_of_scope", question="?"), [rc("a", LAW)]) == {}


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([10, 20], 0.95) == pytest.approx(19.5)


# ---------- judge ----------
@pytest.mark.parametrize(
    "text",
    [
        "I don't know based on the provided contracts.",
        "The provided passages do not mention a termination fee.",
        "This information is not specified in the contracts provided.",
    ],
)
def test_abstention_detected(text):
    assert is_abstention(text)


def test_real_answer_is_not_abstention():
    assert not is_abstention("The agreement is governed by Delaware law [1].")


def test_judge_parses_json_even_with_surrounding_text():
    j = Judge(FakeLLM('Sure! {"score": 0.5, "reason": "missing the notice period"} hope that helps'))
    assert j.correctness("q", "ref", "ans") == (0.5, "missing the notice period")


def test_faithfulness_is_fraction_of_supported_claims():
    reply = json.dumps({"claims": [{"claim": "a", "supported": True}, {"claim": "b", "supported": False}]})
    assert Judge(FakeLLM(reply)).faithfulness("ans", "passages") == 0.5


# ---------- dataset ----------
def test_questions_roundtrip_and_reject_duplicates(tmp_path):
    qs = [EvalQuestion(id="a", type="factual", question="?", gold=[Gold(doc_id="d", text=LAW)])]
    p = tmp_path / "q.jsonl"
    save_questions(qs, p)
    assert load_questions(p) == qs
    save_questions(qs + qs, p)
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(p)


# ---------- runner ----------
class FakePipeline:
    name = "fake"

    def __init__(self, contexts, reply="Delaware law governs [1]."):
        self.contexts, self.reply = contexts, reply

    def retrieve(self, question):
        return self.contexts

    def answer(self, question):
        from adaptive_rag.pipelines.baseline import parse_citations

        return Answer(question=question, answer=self.reply, citations=parse_citations(self.reply, 5),
                      contexts=self.contexts)  # fmt: skip


def test_retrieval_mode_needs_no_llm():
    q = EvalQuestion(id="q", type="factual", question="law?", gold=[Gold(doc_id="a", text=LAW)])
    rec = evaluate_question(q, FakePipeline([rc("a", LAW)]), judge=None)
    assert rec["hit"] == 1.0 and "answer" not in rec


class SequenceLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, system, user, model=None, temperature=0.0):
        return self.replies.pop(0)


def test_full_mode_scores_answer_and_citation():
    q = EvalQuestion(id="q", type="factual", question="law?", gold=[Gold(doc_id="a", text=LAW)],
                     reference_answer="Delaware")  # fmt: skip
    judge = Judge(
        SequenceLLM(['{"score": 1, "reason": "ok"}', '{"claims": [{"claim": "x", "supported": true}]}'])
    )
    rec = evaluate_question(q, FakePipeline([rc("a", LAW), rc("b", TERM)]), judge)
    assert rec["correctness"] == 1.0 and rec["faithfulness"] == 1.0
    assert rec["citation_hit"] == 1.0 and rec["abstained"] is False


def test_out_of_scope_rewards_abstaining():
    q = EvalQuestion(id="q", type="out_of_scope", question="World Cup?")
    pipe = FakePipeline([rc("a", LAW)], reply="I don't know based on the provided contracts.")
    rec = evaluate_question(q, pipe, Judge(FakeLLM()))
    assert rec["abstain_correct"] == 1.0
    s = summarize([rec])
    assert s["oos_abstain"] == 1.0 and s["false_abstain"] is None


# ---------- seed ----------
def test_split_camel_and_doc_phrase(tmp_path):
    assert split_camel("InnerscopeHearingTechnologiesInc") == "Innerscope Hearing Technologies"
    p = tmp_path / "FuseMedicalInc_20190321_10-K_EX-10.43_11575454_EX-10.43_Distributor Agreement.pdf"
    assert doc_phrase(p) == "the Fuse Medical distributor agreement"


def test_generate_from_cuad_labels(tmp_path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    titles = []
    for name in ("AcmeInc", "BetaCorp", "GammaLtd"):
        title = f"{name}_20200101_8-K_EX-10.1_1_EX-10.1_Distributor Agreement"
        titles.append(title)
        doc = pymupdf.open()
        doc.new_page().insert_text((50, 72), f"{LAW}\n{TERM}", fontsize=9)
        doc.save(pdf_dir / f"{title}.pdf")
    cuad = {"data": [{"title": t, "paragraphs": [{"context": "", "qas": [
        {"id": f"{t}__Governing Law", "answers": [{"text": LAW}]},
        {"id": f"{t}__Parties", "answers": [{"text": "Acme"}]},          # no template -> skipped
        {"id": f"{t}__Expiration Date", "answers": [{"text": "text that is not in the pdf"}]},  # skipped
    ]}]} for t in titles]}  # fmt: skip
    (tmp_path / "cuad.json").write_text(json.dumps(cuad))

    factual, comparative = generate(tmp_path / "cuad.json", pdf_dir, n_factual=10)
    assert len(factual) == 3 and all(q.source == "cuad:Governing Law" for q in factual)
    assert factual[0].gold[0].page == 1 and not factual[0].reviewed
    assert len(comparative) == 1 and len(comparative[0].gold) == 3
    assert comparative[0].question == "Compare the governing law of the distributor agreements."


def test_unreachable_gold_detected():
    from adaptive_rag.evaluation.matching import unreachable_gold

    q = EvalQuestion(id="q", type="factual", question="?", gold=[Gold(doc_id="a", text=LAW)])
    assert unreachable_gold([q], {"a": [LAW]}) == []
    assert unreachable_gold([q], {"a": [TERM]}) == [("q", LAW)]
