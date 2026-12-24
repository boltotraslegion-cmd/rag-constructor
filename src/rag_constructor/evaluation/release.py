"""Release gate (architecture sections 4.7, 5.3; scenarios 7-8).

The gate evaluates a build against an evidence set — evaluation reports
and verification reports — and materializes a ReleaseManifest either way:

- every suite of the spec's release.required_suites needs a passing
  EvaluationReport produced for this exact build hash;
- every open build warning needs a VerificationReport closing its code
  for this exact build hash — a bare accepted=true closes nothing.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from rag_constructor.assembly.runs import load_build
from rag_constructor.domain.artifacts.evaluation import (
    RELEASE_MANIFEST_KIND,
    EvaluationReport,
    ReleaseManifest,
    VerificationReport,
)
from rag_constructor.evaluation.runner import REPORT_FILE
from rag_constructor.evaluation.verification import VERIFICATION_FILE, verification_applies
from rag_constructor.hashing import hash_canonical

RELEASE_FILE = "release-manifest.json"


class ReleaseError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ReleaseOutcome:
    manifest: ReleaseManifest
    manifest_path: Path


def release_gate(build_dir: str | Path, evidence_dir: str | Path) -> ReleaseOutcome:
    loaded = load_build(build_dir)
    build_hash = loaded.manifest.build_hash
    evaluations, verifications = _collect_evidence(Path(evidence_dir))

    failures: list[str] = []
    required = loaded.resolved_spec.get("release", {}).get("required_suites", [])
    for suite_name in required:
        passing = [
            report
            for report in evaluations
            if report.suite.get("name") == suite_name
            and report.build_hash == build_hash
            and report.passed
        ]
        if not passing:
            failures.append(
                f"required suite '{suite_name}' has no passing evaluation "
                "for this build hash."
            )

    closed_codes = {
        code
        for report in verifications
        if verification_applies(report, build_hash)
        for code in report.closed_diagnostics
    }
    for warning in loaded.manifest.warnings:
        code = warning.get("code", "")
        if code in closed_codes:
            continue
        failures.append(
            f"open warning '{code}' is not closed by a verification report "
            "for this build hash (accepted=true is not evidence)."
        )

    limitations = sorted(
        {
            limitation
            for report in evaluations
            if report.build_hash == build_hash
            for limitation in report.limitations
        }
    )
    release_id = f"release-{uuid.uuid4().hex[:12]}"
    manifest = ReleaseManifest(
        kind=RELEASE_MANIFEST_KIND,
        release_id=release_id,
        build_hash=build_hash,
        evidence_set_hash=_evidence_set_hash(evaluations, verifications),
        gate_passed=not failures,
        supported_scope=loaded.resolved_spec.get("product", {}).get("name", ""),
        known_limitations=limitations,
        failures=failures,
    )
    manifest_dir = loaded.path / "releases" / release_id
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / RELEASE_FILE
    manifest.save(manifest_path)
    return ReleaseOutcome(manifest=manifest, manifest_path=manifest_path)


def _collect_evidence(
    evidence_dir: Path,
) -> tuple[list[EvaluationReport], list[VerificationReport]]:
    if not evidence_dir.is_dir():
        raise ReleaseError(
            code="EVIDENCE_NOT_FOUND",
            message=f"Evidence set '{evidence_dir}' is not a directory.",
        )
    evaluations: list[EvaluationReport] = []
    verifications: list[VerificationReport] = []
    for path in sorted(evidence_dir.rglob(REPORT_FILE)):
        evaluations.append(EvaluationReport.load(path))
    for path in sorted(evidence_dir.rglob(VERIFICATION_FILE)):
        verifications.append(VerificationReport.load(path))
    return evaluations, verifications


def _evidence_set_hash(
    evaluations: list[EvaluationReport], verifications: list[VerificationReport]
) -> str:
    entries = [
        {"kind": report.kind, "id": report.evaluation_id}
        for report in evaluations
    ] + [
        {"kind": report.kind, "id": report.verification_id}
        for report in verifications
    ]
    return hash_canonical(sorted(entries, key=lambda entry: (entry["kind"], entry["id"])))
