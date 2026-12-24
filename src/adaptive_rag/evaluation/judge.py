"""LLM-as-judge metrics, for things string matching can't measure.

  correctness   Does the answer say what the reference answer says? 1 / 0.5 / 0
  faithfulness  What fraction of the answer's claims are supported by the retrieved passages?
                (The core RAGAS metric. An answer can be *correct* but *unfaithful*: right by luck
                or from the LLM's memory instead of the evidence. In legal RAG that's still a failure.)

These are implemented by hand, rather than imported from RAGAS, so every metric is a prompt you can
read and explain. Known judge pitfalls to mention in interviews:
  * self-preference: a model tends to rate its own outputs higher, so use a different judge model if you can;
  * position/verbosity bias: judges favour longer answers, so we score against a reference, not "quality";
  * temperature 0 + structured JSON output keeps scores stable across runs.
"""

import json
import re

from adaptive_rag.llm import LLM

CORRECTNESS_PROMPT = """You grade answers to questions about legal contracts.
Compare the CANDIDATE answer to the REFERENCE answer (the reference may be a raw contract excerpt).
Score:
  1   = the candidate states the key facts of the reference (wording may differ; extra correct detail is fine)
  0.5 = partially correct: some key facts present, others missing or vague
  0   = wrong, contradicts the reference, or refuses/says it doesn't know
Reply with JSON only: {"score": <1|0.5|0>, "reason": "<one sentence>"}"""

FAITHFULNESS_PROMPT = """You check whether an answer is supported by source passages.
1. Split the ANSWER into its distinct factual claims (ignore citation markers like [1]).
2. For each claim decide if the PASSAGES explicitly support it.
Reply with JSON only: {"claims": [{"claim": "...", "supported": true|false}, ...]}"""


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"judge returned no JSON: {text[:200]!r}")
    return json.loads(m.group(0))


class Judge:
    def __init__(self, llm: LLM, model: str | None = None):
        self.llm = llm
        self.model = model

    def correctness(self, question: str, reference: str, answer: str) -> tuple[float, str]:
        user = f"QUESTION: {question}\n\nREFERENCE: {reference}\n\nCANDIDATE: {answer}"
        data = _parse_json(self.llm.complete(CORRECTNESS_PROMPT, user, model=self.model))
        score = float(data["score"])
        return (score if score in (0.0, 0.5, 1.0) else 0.0), str(data.get("reason", ""))

    def faithfulness(self, answer: str, passages: str) -> float | None:
        """Fraction of claims supported; None if the answer makes no claims."""
        user = f"PASSAGES:\n{passages}\n\nANSWER: {answer}"
        claims = _parse_json(self.llm.complete(FAITHFULNESS_PROMPT, user, model=self.model)).get("claims", [])
        if not claims:
            return None
        return sum(bool(c.get("supported")) for c in claims) / len(claims)


_ABSTAIN_PATTERNS = re.compile(
    r"i don'?t know|do(es)? not (contain|mention|specify|include|provide|address)|"
    r"(not|no) (information|mention|details?) |cannot (be )?(answer|determine)|"
    r"not (stated|specified|mentioned|addressed|covered) in|"
    r"no .{0,40}(clause|provision) (is|was) (found|present)",
    re.IGNORECASE,
)


def is_abstention(answer: str) -> bool:
    """Deterministic: did the system decline to answer? Catches the exact abstain string plus
    common paraphrases ("the passages do not mention ..."), since LLMs don't always obey verbatim."""
    return bool(_ABSTAIN_PATTERNS.search(answer[:400]))
