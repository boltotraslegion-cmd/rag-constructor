"""EvaluationRunner: build + dataset + suite → EvaluationReport (P0.8).

Runs reuse the autonomous build machinery: the compiler never runs on the
evaluation path, overrides remain the declared substitution seam.
"""

import json

import pytest

from rag_constructor.evaluation.runner import EvaluationError, run_evaluation

from tests.unit.test_cli_search import index_build_dir


def write_dataset(tmp_path, questions) -> str:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "dataset.json").write_text(
        json.dumps(
            {
                "kind": "evaluation-dataset/v1",
                "dataset_id": "scientific-manual-25",
                "dataset_version": "1.0.0",
                "questions": questions,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return str(dataset_dir)


def offline_questions() -> list[dict]:
    return [
        {
            "question_id": "q01",
            "text": "What happens to entropy?",
            "answerable": True,
            "gold_anchors": [{"document_id": "paper.pdf", "page": 1}],
        },
        {
            "question_id": "q02",
            "text": "unrelated alchemy question",
            "answerable": False,
            "gold_anchors": [],
        },
    ]


def test_eval_run_produces_report_with_retrieval_and_citation_metrics(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    dataset = write_dataset(tmp_path, offline_questions())

    outcome = run_evaluation(
        build_dir,
        "scientific-manual-25-v1",
        dataset_path=dataset,
        overrides={"pdf_parser": fake_docling_parser},
    )

    report = outcome.report
    assert report.kind == "evaluation-report/v1"
    assert report.suite["name"] == "scientific-manual-25-v1"
    assert report.build_hash
    assert report.dataset_hash
    assert report.passed is True
    hit = report.metrics["hit_rate_at_5"]
    assert hit["value"] == 1.0 and hit["passed"] is True
    citation = report.metrics["citation_validity"]
    assert citation["value"] == 1.0 and citation["passed"] is True
    assert report.metrics["mrr"]["value"] == 1.0
    assert report.metrics["latency_seconds_mean"]["value"] >= 0
    # two questions x (search + query)
    assert len(report.run_refs) == 4
    assert outcome.report_path.is_file()


def test_dataset_suite_requires_a_dataset(tmp_path, offline_spec, fake_docling_parser) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)

    with pytest.raises(EvaluationError) as error:
        run_evaluation(build_dir, "scientific-manual-25-v1")

    assert error.value.code == "DATASET_REQUIRED"


def test_dataset_id_must_match_the_suite(tmp_path, offline_spec, fake_docling_parser) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    dataset = write_dataset(tmp_path, offline_questions())
    data = json.loads((tmp_path / "dataset" / "dataset.json").read_text())
    data["dataset_id"] = "other-dataset"
    (tmp_path / "dataset" / "dataset.json").write_text(json.dumps(data))

    with pytest.raises(EvaluationError) as error:
        run_evaluation(
            build_dir,
            "scientific-manual-25-v1",
            dataset_path=dataset,
            overrides={"pdf_parser": fake_docling_parser},
        )

    assert error.value.code == "DATASET_MISMATCH"


def test_contract_suite_runs_without_a_dataset(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)

    outcome = run_evaluation(
        build_dir,
        "scientific-contract-v1",
        overrides={"pdf_parser": fake_docling_parser},
    )

    report = outcome.report
    assert report.passed is True
    checks = report.metrics["contract_checks"]
    assert checks["citations_resolve"]["passed"] is True
    assert checks["provenance_complete"]["passed"] is True
    assert checks["build_structure"]["passed"] is True


def test_human_rubric_is_merged_into_the_report(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    dataset = write_dataset(tmp_path, offline_questions())
    (tmp_path / "dataset" / "human-rubric.json").write_text(
        json.dumps(
            {
                "dataset_id": "scientific-manual-25",
                "dataset_version": "1.0.0",
                "scores": [
                    {
                        "question_id": "q01",
                        "groundedness": 2,
                        "answer_relevance": 1,
                        "evidence_use": 2,
                        "abstention": 0,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    outcome = run_evaluation(
        build_dir,
        "scientific-manual-25-v1",
        dataset_path=dataset,
        overrides={"pdf_parser": fake_docling_parser},
    )

    rubric = outcome.report.metrics["human_rubric"]
    assert rubric["coverage"]["value"] == 0.5
    assert rubric["groundedness"]["value"] == 2.0
    assert rubric["answer_relevance"]["value"] == 1.0


def test_failing_threshold_marks_report_not_passed(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    questions = offline_questions()
    questions[0]["gold_anchors"] = [{"document_id": "absent.pdf", "page": 1}]
    dataset = write_dataset(tmp_path, questions)

    outcome = run_evaluation(
        build_dir,
        "scientific-manual-25-v1",
        dataset_path=dataset,
        overrides={"pdf_parser": fake_docling_parser},
    )

    report = outcome.report
    assert report.metrics["hit_rate_at_5"]["value"] == 0.0
    assert report.metrics["hit_rate_at_5"]["passed"] is False
    assert report.passed is False
    assert any("hit_rate_at_5" in limitation for limitation in report.limitations)
