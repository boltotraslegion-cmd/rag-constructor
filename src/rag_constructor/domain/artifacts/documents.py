"""Constructors for the document pipeline artifacts of section 5."""

from __future__ import annotations

from typing import Any

from rag_constructor.domain.artifacts.base import Artifact, build_artifact

SCHEMA_VERSION = "1.0"


def source_document(
    source_id: str,
    uri: str,
    content_hash: str,
    metadata: dict[str, Any] | None = None,
    created_at: str | None = None,
) -> Artifact:
    if not source_id:
        msg = "source_id must be a non-empty stable identifier."
        raise ValueError(msg)
    return build_artifact(
        kind="source-document/v1",
        schema_version=SCHEMA_VERSION,
        payload={
            "source_id": source_id,
            "uri": uri,
            "content_hash": content_hash,
            "metadata": metadata or {},
        },
        created_at=created_at,
    )


def parsed_document_artifact(
    source_artifact_id: str,
    parser: dict[str, Any],
    content: dict[str, Any],
    provenance: dict[str, Any],
    raw_artifact_ref: str | None = None,
    created_at: str | None = None,
) -> Artifact:
    missing = {"plugin", "version", "params"} - set(parser)
    if missing:
        msg = f"parser identity misses required keys: {sorted(missing)}."
        raise ValueError(msg)
    return build_artifact(
        kind="parsed-document/v1",
        schema_version=SCHEMA_VERSION,
        payload={
            "source_artifact_id": source_artifact_id,
            "parser": parser,
            "content": content,
            "provenance": provenance,
            "raw_artifact_ref": raw_artifact_ref,
        },
        created_at=created_at,
    )


def normalized_document(
    parsed_artifact_id: str,
    source_artifact_id: str,
    normalizer: dict[str, Any],
    sections: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
    excluded: list[dict[str, Any]] | None = None,
    created_at: str | None = None,
) -> Artifact:
    missing = {"plugin", "version", "params"} - set(normalizer)
    if missing:
        msg = f"normalizer identity misses required keys: {sorted(missing)}."
        raise ValueError(msg)
    return build_artifact(
        kind="normalized-document/v1",
        schema_version=SCHEMA_VERSION,
        payload={
            "parsed_artifact_id": parsed_artifact_id,
            "source_artifact_id": source_artifact_id,
            "normalizer": normalizer,
            "sections": sections,
            "metadata": metadata or {},
            "excluded": excluded or [],
        },
        created_at=created_at,
    )


def chunk_artifact(
    document_id: str,
    chunk_id: str,
    content: str,
    section_path: list[str],
    page_range: list[int],
    source_span: dict[str, Any],
    chunker_fingerprint: str,
    created_at: str | None = None,
) -> Artifact:
    if len(page_range) != 2 or page_range[0] > page_range[1]:
        msg = f"page_range must be [start, end] with start <= end, got {page_range}."
        raise ValueError(msg)
    return build_artifact(
        kind="chunk/v1",
        schema_version=SCHEMA_VERSION,
        payload={
            "document_id": document_id,
            "chunk_id": chunk_id,
            "content": content,
            "section_path": section_path,
            "page_range": page_range,
            "source_span": source_span,
            "chunker_fingerprint": chunker_fingerprint,
        },
        created_at=created_at,
    )
