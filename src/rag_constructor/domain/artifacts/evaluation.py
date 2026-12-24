"""Evaluation domain objects (architecture sections 5 and 7).

EvaluationDataset is a versioned, content-hashed value: gold anchors bind
to document, page and quote/span, never to a temporary chunk ID.
EvaluationReport, VerificationReport and ReleaseManifest follow the
manifest persistence pattern of Build/Index/Run manifests.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rag_constructor.hashing import hash_canonical

EVALUATION_DATASET_KIND = "evaluation-dataset/v1"
EVALUATION_REPORT_KIND = "evaluation-report/v1"
VERIFICATION_REPORT_KIND = "verification-report/v1"
RELEASE_MANIFEST_KIND = "release-manifest/v1"


@dataclass(frozen=True)
class GoldAnchor:
    document_id: str
    page: int
    quote: str | None = None
    span: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"document_id": self.document_id, "page": self.page}
        if self.quote is not None:
            data["quote"] = self.quote
        if self.span is not None:
            data["span"] = self.span
        return data


@dataclass(frozen=True)
class DatasetQuestion:
    question_id: str
    text: str
    answerable: bool
    gold_anchors: tuple[GoldAnchor, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "text": self.text,
            "answerable": self.answerable,
            "gold_anchors": [anchor.to_dict() for anchor in self.gold_anchors],
        }


@dataclass(frozen=True)
class EvaluationDataset:
    dataset_id: str
    dataset_version: str
    questions: tuple[DatasetQuestion, ...]
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hash_canonical(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": EVALUATION_DATASET_KIND,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "questions": [question.to_dict() for question in self.questions],
        }


@dataclass(frozen=True)
class EvaluationSuite:
    """Suite definition: evaluators, thresholds, pipelines, dataset ref."""

    name: str
    version: str
    dataset_id: str | None
    pipelines: tuple[str, ...]
    thresholds: dict[str, float]
    closes_diagnostics: tuple[str, ...] = field(default_factory=tuple)
    applicability: str = ""

    @property
    def suite_id(self) -> str:
        return f"{self.name}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "dataset_id": self.dataset_id,
            "pipelines": list(self.pipelines),
            "thresholds": dict(self.thresholds),
            "closes_diagnostics": list(self.closes_diagnostics),
            "applicability": self.applicability,
        }


class _JsonReport:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class EvaluationReport(_JsonReport):
    """Metric measurements of one suite over one build (section 7)."""

    kind: str
    evaluation_id: str
    suite: dict[str, Any]
    dataset_hash: str
    build_hash: str
    metrics: dict[str, Any]
    thresholds: dict[str, float]
    passed: bool
    run_refs: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationReport:
        return cls(**data)


@dataclass(frozen=True)
class VerificationReport(_JsonReport):
    """Proof that diagnostics are closed for one exact build hash."""

    kind: str
    verification_id: str
    build_hash: str
    suite: str
    closed_diagnostics: list[str]
    evidence_refs: list[str] = field(default_factory=list)
    scope: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationReport:
        return cls(**data)


@dataclass(frozen=True)
class ReleaseManifest(_JsonReport):
    """Release gate result over a build and an evidence set."""

    kind: str
    release_id: str
    build_hash: str
    evidence_set_hash: str
    gate_passed: bool
    supported_scope: str = ""
    known_limitations: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReleaseManifest:
        return cls(**data)
