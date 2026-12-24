"""`rag verify`: VerificationReport closes diagnostics only for the exact
build hash that produced the evidence (acceptance scenario 8).
"""

import pytest

from rag_constructor.cli import main
from rag_constructor.domain.artifacts.evaluation import VerificationReport
from rag_constructor.evaluation.verification import (
    VerificationError,
    verification_applies,
    verify_build,
)

from tests.unit.test_cli_search import index_build_dir
from tests.unit.test_eval_runner import offline_questions, write_dataset


def test_verify_passing_suite_writes_verification_report(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)

    outcome = verify_build(
        build_dir, "scientific-contract-v1", overrides={"pdf_parser": fake_docling_parser}
    )

    report = outcome.report
    assert report.kind == "verification-report/v1"
    assert report.suite == "scientific-contract-v1"
    assert report.closed_diagnostics == ["CITATION_UNKNOWN_EVIDENCE"]
    assert report.evidence_refs
    assert outcome.report_path.is_file()
    loaded = VerificationReport.load(outcome.report_path)
    assert loaded.build_hash == report.build_hash


def test_verify_failing_suite_closes_nothing(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    questions = offline_questions()
    questions[0]["gold_anchors"] = [{"document_id": "absent.pdf", "page": 1}]
    dataset = write_dataset(tmp_path, questions)

    with pytest.raises(VerificationError) as error:
        verify_build(
            build_dir,
            "scientific-manual-25-v1",
            dataset_path=dataset,
            overrides={"pdf_parser": fake_docling_parser},
        )

    assert error.value.code == "VERIFICATION_FAILED"
    assert list((build_dir / "verifications").glob("**/verification-report.json")) == []


def test_verification_applies_only_to_the_same_build_hash(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    outcome = verify_build(
        build_dir, "scientific-contract-v1", overrides={"pdf_parser": fake_docling_parser}
    )

    assert verification_applies(outcome.report, outcome.report.build_hash) is True
    assert verification_applies(outcome.report, "0" * 64) is False


def test_cli_verify_prints_report_path(
    tmp_path, offline_spec, fake_docling_parser, capsys
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    capsys.readouterr()

    exit_code = main(
        ["verify", str(build_dir), "--suite", "scientific-contract-v1"],
        overrides={"pdf_parser": fake_docling_parser},
    )

    assert exit_code == 0
    assert "verification-report.json" in capsys.readouterr().out
