"""Extensible versioned Evidence envelope and provenance (sections 5.1-5.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag_constructor.domain.artifacts.base import KIND_PATTERN
from rag_constructor.hashing import hash_canonical


@dataclass(frozen=True)
class Evidence:
    kind: str
    evidence_id: str
    payload: dict[str, Any]
    provenance: dict[str, Any]
    scores: dict[str, Any] = field(default_factory=dict)
    relations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "evidence_id": self.evidence_id,
            "payload": self.payload,
            "provenance": self.provenance,
            "scores": self.scores,
            "relations": self.relations,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Evidence:
        return cls(
            kind=data["kind"],
            evidence_id=data["evidence_id"],
            payload=data["payload"],
            provenance=data["provenance"],
            scores=data.get("scores", {}),
            relations=data.get("relations", []),
        )


def build_evidence(
    kind: str,
    payload: dict[str, Any],
    provenance: dict[str, Any],
    scores: dict[str, Any] | None = None,
    relations: list[dict[str, Any]] | None = None,
) -> Evidence:
    if not KIND_PATTERN.match(kind):
        msg = f"Evidence kind '{kind}' must be versioned, e.g. 'text-chunk/v1'."
        raise ValueError(msg)
    evidence_id = hash_canonical(
        {"kind": kind, "payload": payload, "provenance": provenance}
    )
    return Evidence(
        kind=kind,
        evidence_id=evidence_id,
        payload=payload,
        provenance=provenance,
        scores=scores or {},
        relations=relations or [],
    )


def scientific_provenance(
    source_document_id: str,
    source_pdf: str,
    chunk_id: str,
    page_range: list[int],
    section_path: list[str] | None = None,
    metadata_origin: str | None = None,
) -> dict[str, Any]:
    for field_name, value in (
        ("source_document_id", source_document_id),
        ("source_pdf", source_pdf),
        ("chunk_id", chunk_id),
    ):
        if not value:
            msg = f"{field_name} is required for scientific text evidence."
            raise ValueError(msg)
    if len(page_range) != 2 or page_range[0] > page_range[1]:
        msg = f"page_range must be [start, end] with start <= end, got {page_range}."
        raise ValueError(msg)
    provenance: dict[str, Any] = {
        "source_document_id": source_document_id,
        "source_pdf": source_pdf,
        "chunk_id": chunk_id,
        "page_range": page_range,
    }
    if section_path is not None:
        provenance["section_path"] = section_path
    if metadata_origin is not None:
        provenance["metadata_origin"] = metadata_origin
    return provenance
