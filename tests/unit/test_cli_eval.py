"""CLI `rag eval run`: evaluate an autonomous build against a suite (P0.8)."""

import json

from rag_constructor.cli import main

from tests.unit.test_cli_search import index_build_dir
from tests.unit.test_eval_runner import offline_questions, write_dataset


def test_eval_run_prints_metrics_and_writes_report(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    dataset = write_dataset(tmp_path, offline_questions())
    capsys.readouterr()

    exit_code = main(
        [
            "eval",
            "run",
            str(build_dir),
            "--dataset",
            dataset,
            "--suite",
            "scientific-manual-25-v1",
        ],
        overrides={"pdf_parser": fake_docling_parser},
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "hit_rate_at_5" in out
    assert "citation_validity" in out
    reports = list((build_dir / "evaluations").glob("*/evaluation-report.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["suite"]["name"] == "scientific-manual-25-v1"


def test_eval_run_with_failing_threshold_exits_1(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    questions = offline_questions()
    questions[0]["gold_anchors"] = [{"document_id": "absent.pdf", "page": 1}]
    dataset = write_dataset(tmp_path, questions)
    capsys.readouterr()

    exit_code = main(
        [
            "eval",
            "run",
            str(build_dir),
            "--dataset",
            dataset,
            "--suite",
            "scientific-manual-25-v1",
        ],
        overrides={"pdf_parser": fake_docling_parser},
    )

    assert exit_code == 1
    assert "hit_rate_at_5" in capsys.readouterr().out


def test_eval_run_unknown_suite_is_a_usage_error(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    dataset = write_dataset(tmp_path, offline_questions())
    capsys.readouterr()

    exit_code = main(
        [
            "eval",
            "run",
            str(build_dir),
            "--dataset",
            dataset,
            "--suite",
            "no-such-suite",
        ],
        overrides={"pdf_parser": fake_docling_parser},
    )

    assert exit_code == 2
    assert "UNKNOWN_SUITE" in capsys.readouterr().out


def test_eval_run_without_dataset_for_dataset_suite_is_a_usage_error(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    capsys.readouterr()

    exit_code = main(
        [
            "eval",
            "run",
            str(build_dir),
            "--dataset",
            str(tmp_path / "nowhere"),
            "--suite",
            "scientific-manual-25-v1",
        ],
        overrides={"pdf_parser": fake_docling_parser},
    )

    assert exit_code == 2
    out = capsys.readouterr().out
    assert "DATASET_NOT_FOUND" in out or "DATASET_REQUIRED" in out
