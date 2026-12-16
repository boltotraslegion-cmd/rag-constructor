"""Query-path exchange artifacts (architecture section 5).

These objects travel between pipelines and their components. Like Evidence,
they are plain immutable values with explicit serialization; long-term
persistence uses the Artifact envelope and the run/build manifests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag_constructor.domain.artifacts.evidence import Evidence
from rag_constructor.hashing import hash_canonical


@dataclass(frozen=True)
class Query:
    text: str
    language: str | None = None
    filters: dict[str, Any] = field(default_factory=dict)
    mode: str | None = None

    def __post_init__(self) -> None:
        if not self.text:
            msg = "Query text must be non-empty."
            raise ValueError(msg)

    @property
    def query_hash(self) -> str:
        return hash_canonical(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "filters": self.filters,
            "mode": self.mode,
        }


@dataclass(frozen=True)
class RetrievalResult:
    candidates: list[Evidence]
    retriever: dict[str, Any]
    index_id: str
    query_hash: str
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "retriever": self.retriever,
            "index_id": self.index_id,
            "query_hash": self.query_hash,
            "diagnostics": self.diagnostics,
        }


def retrieval_result(
    candidates: list[Evidence],
    retriever: dict[str, Any],
    index_id: str,
    query_hash: str,
    diagnostics: list[dict[str, Any]] | None = None,
) -> RetrievalResult:
    missing = {"plugin", "version"} - set(retriever)
    if missing:
        msg = f"retriever identity misses required keys: {sorted(missing)}."
        raise ValueError(msg)
    return RetrievalResult(
        candidates=list(candidates),
        retriever=dict(retriever),
        index_id=index_id,
        query_hash=query_hash,
        diagnostics=list(diagnostics) if diagnostics else [],
    )


@dataclass(frozen=True)
class BuiltContext:
    text: str
    evidence_ids: list[str]
    selection_policy: dict[str, Any]
    token_budget: int | None
    context_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "evidence_ids": self.evidence_ids,
            "selection_policy": self.selection_policy,
            "token_budget": self.token_budget,
            "context_hash": self.context_hash,
        }


def built_context(
    text: str,
    evidence_ids: list[str],
    selection_policy: dict[str, Any],
    token_budget: int | None = None,
) -> BuiltContext:
    context_hash = hash_canonical(
        {
            "text": text,
            "evidence_ids": evidence_ids,
            "selection_policy": selection_policy,
            "token_budget": token_budget,
        }
    )
    return BuiltContext(
        text=text,
        evidence_ids=list(evidence_ids),
        selection_policy=dict(selection_policy),
        token_budget=token_budget,
        context_hash=context_hash,
    )


@dataclass(frozen=True)
class GenerationResult:
    text: str
    model: dict[str, Any]
    params: dict[str, Any]
    usage: dict[str, Any]
    citations: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.model:
            msg = "GenerationResult requires model identity."
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "params": self.params,
            "usage": self.usage,
            "citations": self.citations,
        }


@dataclass(frozen=True)
class SearchResult:
    results: list[dict[str, Any]]
    presentation: dict[str, Any]
    pipeline: dict[str, Any]
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": self.results,
            "presentation": self.presentation,
            "pipeline": self.pipeline,
            "provenance": self.provenance,
        }


INSUFFICIENCY_STATUSES = ("none", "no_results", "insufficient_evidence")


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[dict[str, Any]]
    evidence_refs: list[str]
    insufficiency: str
    pipeline: dict[str, Any]

    def __post_init__(self) -> None:
        if self.insufficiency not in INSUFFICIENCY_STATUSES:
            msg = (
                f"Answer insufficiency must be one of {INSUFFICIENCY_STATUSES}, "
                f"got '{self.insufficiency}'."
            )
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "citations": self.citations,
            "evidence_refs": self.evidence_refs,
            "insufficiency": self.insufficiency,
            "pipeline": self.pipeline,
        }
