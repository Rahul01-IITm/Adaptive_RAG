"""The eval set: questions with gold evidence, stored as JSONL (one question per line).

Gold evidence is stored as *text spans* (doc_id + the exact contract text an expert marked),
NOT as chunk ids. Chunk ids change whenever chunking changes; spans don't. That keeps the
eval set valid while we experiment with chunk size, parsers, etc.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

QuestionType = Literal["factual", "exact_term", "comparative", "multi_hop", "out_of_scope"]
QUESTION_TYPES: tuple[str, ...] = ("factual", "exact_term", "comparative", "multi_hop", "out_of_scope")


class Gold(BaseModel):
    doc_id: str
    text: str  # exact span from the contract that answers (part of) the question
    page: int | None = None  # informational, for humans reviewing the set


class EvalQuestion(BaseModel):
    id: str
    type: QuestionType
    question: str
    gold: list[Gold] = Field(default_factory=list)  # empty for out_of_scope
    reference_answer: str = ""  # what a correct answer should say
    source: str = "manual"  # "cuad:<category>" or "manual"
    reviewed: bool = False  # flip to true after a human has checked it

    @property
    def answerable(self) -> bool:
        return self.type != "out_of_scope"


def load_questions(path: Path) -> list[EvalQuestion]:
    out = []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        if line.strip() and not line.lstrip().startswith("//"):
            try:
                out.append(EvalQuestion.model_validate_json(line))
            except ValueError as e:
                raise ValueError(f"{path}:{i}: {e}") from e
    ids = [q.id for q in out]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate question ids")
    return out


def save_questions(questions: list[EvalQuestion], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(q.model_dump(), ensure_ascii=False) + "\n" for q in questions))
