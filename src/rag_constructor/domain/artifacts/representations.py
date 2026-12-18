"""Representation and index artifact constructors (architecture section 5)."""

from __future__ import annotations

from typing import Any

from rag_constructor.domain.artifacts.base import Artifact, build_artifact
from rag_constructor.hashing import hash_canonical

SCHEMA_VERSION = "1.0"


def representation_artifact(
    model: dict[str, Any],
    dimensions: int,
    items: list[dict[str, Any]],
    normalization: str = "l2",
    created_at: str | None = None,
) -> Artifact:
    missing = {"plugin", "version"} - set(model)
    if missing:
        msg = f"model identity misses required keys: {sorted(missing)}."
        raise ValueError(msg)
    return build_artifact(
        kind="dense-representation/v1",
        schema_version=SCHEMA_VERSION,
        payload={
            "model": model,
            "dimensions": dimensions,
            "normalization": normalization,
            "items": items,
            "model_config_hash": hash_canonical(
                {"model": model, "dimensions": dimensions, "normalization": normalization}
            ),
        },
        created_at=created_at,
    )


def index_artifact(
    index_id: str,
    backend: dict[str, Any],
    representation_refs: list[str],
    dimensions: int,
    *,
    corpus_refs: list[str] | None = None,
    capabilities: dict[str, Any] | None = None,
    embedding_fingerprint: str = "",
    build_config_hash: str = "",
    created_at: str | None = None,
) -> Artifact:
    missing = {"plugin", "version"} - set(backend)
    if missing:
        msg = f"backend identity misses required keys: {sorted(missing)}."
        raise ValueError(msg)
    return build_artifact(
        kind="dense-vector-index/v1",
        schema_version=SCHEMA_VERSION,
        payload={
            "index_id": index_id,
            "backend": backend,
            "corpus_refs": corpus_refs or [],
            "representation_refs": representation_refs,
            "dimensions": dimensions,
            "capabilities": capabilities or {},
            "embedding_fingerprint": embedding_fingerprint,
            "build_config_hash": build_config_hash,
        },
        created_at=created_at,
    )
