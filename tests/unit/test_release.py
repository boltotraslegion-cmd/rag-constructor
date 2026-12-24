"""Release gate (P0.8, acceptance scenarios 7 and 8).

A release requires passing evaluations for every required suite and
verification evidence closing the open build warnings — for the same
build hash. A bare accepted=true never closes a required warning.
"""

import json

from rag_constructor.cli import main
from rag_constructor.domain.artifacts.evaluation import ReleaseManifest
from rag_constructor.evaluation.release import release_gate
from rag_constructor.evaluation.runner import run_evaluation
from rag_constructor.evaluation.verification import verify_build

from tests.unit.test_cli_search import index_build_dir
from tests.unit.test_eval_runner import offline_questions, write_dataset


def pass_required_suites(build_dir, tmp_path, fake_docling_parser) -> None:
    dataset = write_dataset(tmp_path, offline_questions())
    for suite in ("scientific-contract-v1", "scientific-manual-25-v1"):
        run_evaluation(
            build_dir,
            suite,
            dataset_path=dataset if "manual-25" in suite else None,
            overrides={"pdf_parser": fake_docling_parser},
        )


def add_build_warning(build_dir, code: str, accepted: bool = False) -> None:
    manifest_path = build_dir / "build-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    warning = {
        "code": code,
        "severity": "warning",
        "spec_path": "$.components",
        "message": "synthetic warning",
        "reason": "",
        "suggestions": [],
        "status": "open",
    }
    if accepted:
        warning["accepted"] = True
    manifest["warnings"].append(warning)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def test_release_passes_with_required_suites_evaluated(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    pass_required_suites(build_dir, tmp_path, fake_docling_parser)

    outcome = release_gate(build_dir, build_dir)

    manifest = outcome.manifest
    assert manifest.kind == "release-manifest/v1"
    assert manifest.gate_passed is True
    assert manifest.failures == []
    assert manifest.evidence_set_hash
    assert outcome.manifest_path.is_file()
    loaded = ReleaseManifest.load(outcome.manifest_path)
    assert loaded.build_hash == manifest.build_hash


def test_release_blocked_when_a_required_suite_has_no_evidence(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)

    outcome = release_gate(build_dir, build_dir)

    assert outcome.manifest.gate_passed is False
    assert any("scientific-contract-v1" in failure for failure in outcome.manifest.failures)
    assert any("scientific-manual-25-v1" in failure for failure in outcome.manifest.failures)


def test_release_rejects_accepted_true_as_warning_closure(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    pass_required_suites(build_dir, tmp_path, fake_docling_parser)
    add_build_warning(build_dir, "UNKNOWN_PLUGIN", accepted=True)

    outcome = release_gate(build_dir, build_dir)

    assert outcome.manifest.gate_passed is False
    assert any("UNKNOWN_PLUGIN" in failure for failure in outcome.manifest.failures)


def test_verification_report_closes_warning_only_for_same_build(
    tmp_path, offline_spec, fake_docling_parser
) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    pass_required_suites(build_dir, tmp_path, fake_docling_parser)
    add_build_warning(build_dir, "CITATION_UNKNOWN_EVIDENCE")

    blocked = release_gate(build_dir, build_dir)
    assert blocked.manifest.gate_passed is False

    verify_build(
        build_dir, "scientific-contract-v1", overrides={"pdf_parser": fake_docling_parser}
    )
    released = release_gate(build_dir, build_dir)
    assert released.manifest.gate_passed is True

    other = verify_build(
        build_dir, "scientific-contract-v1", overrides={"pdf_parser": fake_docling_parser}
    )
    foreign = json.loads(other.report_path.read_text(encoding="utf-8"))
    foreign["build_hash"] = "0" * 64
    other.report_path.write_text(json.dumps(foreign), encoding="utf-8")
    add_build_warning(build_dir, "SECOND_WARNING")
    # The doctored report does not close anything for this build hash.
    from rag_constructor.domain.artifacts.evaluation import VerificationReport
    from rag_constructor.evaluation.verification import verification_applies

    report = VerificationReport.load(other.report_path)
    assert verification_applies(report, released.manifest.build_hash) is False


def test_cli_release_exit_codes(tmp_path, offline_spec, fake_docling_parser, capsys) -> None:
    build_dir = index_build_dir(tmp_path, offline_spec, fake_docling_parser)
    capsys.readouterr()

    blocked = main(["release", str(build_dir), "--evidence", str(build_dir)])
    assert blocked == 1
    assert "release: blocked" in capsys.readouterr().out

    pass_required_suites(build_dir, tmp_path, fake_docling_parser)
    capsys.readouterr()
    passed = main(["release", str(build_dir), "--evidence", str(build_dir)])
    assert passed == 0
    assert "release: passed" in capsys.readouterr().out
