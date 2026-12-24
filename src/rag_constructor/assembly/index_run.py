"""`rag index`: run the declared IndexBuilder of an autonomous build.

Each index build is a traced run: the produced IndexArtifact goes to the
build artifact store, indexes/<name>/index-manifest.json describes the
materialized index, and runs/<run-id>/ records manifest and events.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_constructor.assembly.factory import ComponentFactory
from rag_constructor.assembly.runs import load_build, write_run
from rag_constructor.diagnostics import Diagnostic
from rag_constructor.domain.artifacts import IndexManifest, RunManifest
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.hashing import hash_canonical
from rag_constructor.storage.artifact_store import ArtifactStore


@dataclass(frozen=True)
class IndexRunOutcome:
    build_dir: Path
    indexes: tuple[str, ...]
    run_ids: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]


def index_build(
    build_dir: str | Path,
    *,
    index_name: str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> IndexRunOutcome:
    loaded = load_build(build_dir)
    factory = ComponentFactory(
        loaded.resolved_spec, build_dir=loaded.path, overrides=overrides
    )
    names = (
        (index_name,)
        if index_name is not None
        else tuple(loaded.resolved_spec.get("indexes", {}))
    )
    store = ArtifactStore(loaded.path / "runtime" / "artifacts")

    run_ids: list[str] = []
    diagnostics: list[Diagnostic] = []
    for name in names:
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        ctx = ExecutionContext(
            run_id=run_id,
            build_id=loaded.manifest.build_id,
            artifact_store=store,
        )
        builder = factory.index_builder(name)

        started = time.monotonic()
        artifact = builder.build(ctx)
        elapsed = time.monotonic() - started

        store.put(artifact)
        _write_index_manifest(loaded.path, name, artifact)
        run_manifest = RunManifest(
            run_id=run_id,
            build_id=loaded.manifest.build_id,
            pipeline={
                "plugin": "standard-index-builder",
                "version": "0.1.0",
                "name": name,
                "stage": "index",
            },
            resolved_config_hash=hash_canonical(
                loaded.resolved_spec["indexes"][name]
            ),
            index_ids=[name],
            timings={"build_seconds": elapsed},
            artifact_refs=[artifact.artifact_id],
            diagnostics=[d.to_dict() for d in ctx.diagnostics],
        )
        write_run(loaded.path, run_id, run_manifest, ctx)
        run_ids.append(run_id)
        diagnostics.extend(ctx.diagnostics)

    return IndexRunOutcome(
        build_dir=loaded.path,
        indexes=tuple(names),
        run_ids=tuple(run_ids),
        diagnostics=tuple(diagnostics),
    )


def _write_index_manifest(build_dir: Path, name: str, artifact: Any) -> None:
    payload = artifact.payload
    manifest = IndexManifest(
        index_id=payload["index_id"],
        artifact_kind=artifact.kind,
        corpus_refs=payload["corpus_refs"],
        representation_refs=payload["representation_refs"],
        backend=payload["backend"],
        capabilities=payload["capabilities"],
        embedding_fingerprint=payload["embedding_fingerprint"],
        build_config_hash=payload["build_config_hash"],
    )
    manifest_path = build_dir / "indexes" / name / "index-manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.save(manifest_path)
