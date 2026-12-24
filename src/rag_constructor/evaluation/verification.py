"""VerificationReport: proof that diagnostics are closed for one build.

A verification reruns a suite over the build and closes only the
diagnostics the suite declares — and only for the exact build hash that
produced the evidence (acceptance scenario 8). A failed suite closes
nothing; there is no silent fallback.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_constructor.assembly.runs import load_build
from rag_constructor.domain.artifacts.evaluation import (
    VERIFICATION_REPORT_KIND,
    VerificationReport,
)
from rag_constructor.evaluation.runner import run_evaluation
from rag_constructor.evaluation.suites import get_suite

VERIFICATION_FILE = "verification-report.json"


class VerificationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class VerificationOutcome:
    report: VerificationReport
    report_path: Path


def verify_build(
    build_dir: str | Path,
    suite_name: str,
    *,
    dataset_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> VerificationOutcome:
    loaded = load_build(build_dir)
    suite = get_suite(suite_name)
    evaluation = run_evaluation(
        loaded.path, suite_name, dataset_path=dataset_path, overrides=overrides
    )
    if not evaluation.report.passed:
        raise VerificationError(
            code="VERIFICATION_FAILED",
            message=(
                f"Suite '{suite_name}' did not pass; no diagnostics are closed. "
                f"Limitations: {'; '.join(evaluation.report.limitations) or 'none'}."
            ),
        )
    verification_id = f"verify-{uuid.uuid4().hex[:12]}"
    report = VerificationReport(
        kind=VERIFICATION_REPORT_KIND,
        verification_id=verification_id,
        build_hash=loaded.manifest.build_hash,
        suite=suite.name,
        closed_diagnostics=list(suite.closes_diagnostics),
        evidence_refs=[
            str(evaluation.report_path.relative_to(loaded.path)),
            *evaluation.report.run_refs,
        ],
        scope=suite.applicability,
    )
    report_dir = loaded.path / "verifications" / verification_id
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / VERIFICATION_FILE
    report.save(report_path)
    return VerificationOutcome(report=report, report_path=report_path)


def verification_applies(report: VerificationReport, build_hash: str) -> bool:
    """A VerificationReport closes diagnostics only for its own build hash."""
    return report.build_hash == build_hash
