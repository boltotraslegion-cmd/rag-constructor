"""Human rubric import (P0.8): 0/1/2 scores over groundedness, answer
relevance, evidence use and abstention (architecture section 7).

The rubric file lives next to dataset.json and is validated against the
dataset: unknown questions and out-of-scale scores are rejected.
"""

import json

import pytest

from rag_constructor.evaluation import DatasetError, load_dataset, load_rubric

from tests.unit.test_eval_datasets import valid_dataset, write_dataset


def write_rubric(tmp_path, rubric) -> None:
    (tmp_path / "dataset" / "human-rubric.json").write_text(
        json.dumps(rubric, ensure_ascii=False), encoding="utf-8"
    )


def valid_rubric() -> dict:
    return {
        "dataset_id": "scientific-manual-25",
        "dataset_version": "1.0.0",
        "scores": [
            {
                "question_id": "q01",
                "groundedness": 2,
                "answer_relevance": 2,
                "evidence_use": 1,
                "abstention": 0,
            }
        ],
    }


def test_loads_rubric_and_summarizes_dimensions(tmp_path) -> None:
    path = write_dataset(tmp_path, valid_dataset())
    write_rubric(tmp_path, valid_rubric())
    dataset = load_dataset(path)

    rubric = load_rubric(path, dataset)

    assert rubric.coverage == 0.5  # one of two questions graded
    assert rubric.mean_by_dimension()["groundedness"] == 2.0
    assert rubric.mean_by_dimension()["evidence_use"] == 1.0


def test_missing_rubric_file_is_an_empty_rubric(tmp_path) -> None:
    path = write_dataset(tmp_path, valid_dataset())
    dataset = load_dataset(path)

    rubric = load_rubric(path, dataset)

    assert rubric.coverage == 0.0
    assert rubric.mean_by_dimension() == {}


def test_score_outside_the_0_1_2_scale_is_rejected(tmp_path) -> None:
    path = write_dataset(tmp_path, valid_dataset())
    rubric = valid_rubric()
    rubric["scores"][0]["groundedness"] = 3
    write_rubric(tmp_path, rubric)
    dataset = load_dataset(path)

    with pytest.raises(DatasetError) as error:
        load_rubric(path, dataset)

    assert error.value.code == "RUBRIC_INVALID"


def test_unknown_question_in_rubric_is_rejected(tmp_path) -> None:
    path = write_dataset(tmp_path, valid_dataset())
    rubric = valid_rubric()
    rubric["scores"][0]["question_id"] = "q99"
    write_rubric(tmp_path, rubric)
    dataset = load_dataset(path)

    with pytest.raises(DatasetError) as error:
        load_rubric(path, dataset)

    assert error.value.code == "RUBRIC_INVALID"
