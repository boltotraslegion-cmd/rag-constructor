"""Human rubric import (architecture section 7).

Manual 0/1/2 scores over groundedness, answer relevance, evidence use and
abstention, stored as `human-rubric.json` next to the dataset. RAGAS and
LLM-as-judge arrive later as separate evaluator plugins; the human rubric
is the POC ground truth for answer quality.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_constructor.domain.artifacts.evaluation import EvaluationDataset
from rag_constructor.evaluation.datasets import DatasetError

RUBRIC_FILE = "human-rubric.json"
RUBRIC_DIMENSIONS = ("groundedness", "answer_relevance", "evidence_use", "abstention")
RUBRIC_SCALE = (0, 1, 2)


@dataclass(frozen=True)
class RubricScore:
    question_id: str
    scores: dict[str, int]


@dataclass(frozen=True)
class HumanRubric:
    scores: tuple[RubricScore, ...] = field(default_factory=tuple)
    total_questions: int = 0

    @property
    def coverage(self) -> float:
        if not self.total_questions:
            return 0.0
        return len(self.scores) / self.total_questions

    def mean_by_dimension(self) -> dict[str, float]:
        means: dict[str, float] = {}
        for dimension in RUBRIC_DIMENSIONS:
            values = [s.scores[dimension] for s in self.scores if dimension in s.scores]
            if values:
                means[dimension] = sum(values) / len(values)
        return means


def load_rubric(path: str | Path, dataset: EvaluationDataset) -> HumanRubric:
    rubric_path = Path(path) / RUBRIC_FILE
    if not rubric_path.is_file():
        return HumanRubric(total_questions=len(dataset.questions))
    data = json.loads(rubric_path.read_text(encoding="utf-8"))
    known_questions = {q.question_id for q in dataset.questions}
    scores = tuple(_score(item, known_questions) for item in data.get("scores", []))
    return HumanRubric(scores=scores, total_questions=len(dataset.questions))


def _score(item: dict[str, Any], known_questions: set[str]) -> RubricScore:
    question_id = item.get("question_id")
    if question_id not in known_questions:
        raise DatasetError(
            code="RUBRIC_INVALID",
            message=f"Rubric score refers to unknown question '{question_id}'.",
        )
    scores: dict[str, int] = {}
    for dimension in RUBRIC_DIMENSIONS:
        if dimension not in item:
            continue
        value = item[dimension]
        if value not in RUBRIC_SCALE:
            raise DatasetError(
                code="RUBRIC_INVALID",
                message=(
                    f"Rubric score '{dimension}' of question '{question_id}' "
                    f"must be one of {RUBRIC_SCALE}, got {value!r}."
                ),
            )
        scores[dimension] = value
    if not scores:
        raise DatasetError(
            code="RUBRIC_INVALID",
            message=f"Rubric entry of question '{question_id}' has no scores.",
        )
    return RubricScore(question_id=question_id, scores=scores)
