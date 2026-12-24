"""`rag search` / `rag query`: run a pipeline of an autonomous build.

Runs read only the build directory — the compiler never runs on the
query path (architecture section 8). A pipeline requires its declared
index to be materialized; a missing index manifest is a contract error,
never silently skipped. NoResults is a correct domain outcome: it
becomes an empty result with an info diagnostic, never a failure.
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
from rag_constructor.domain.artifacts import Query, RunManifest
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import ContractError, NoResults
from rag_constructor.hashing import hash_canonical
from rag_constructor.storage.artifact_store import ArtifactStore


@dataclass(frozen=True)
class PipelineRunOutcome:
    build_dir: Path
    pipeline: str
    run_id: str
    result: dict[str, Any]
    diagnostics: tuple[Diagnostic, ...]


def run_pipeline(
    build_dir: str | Path,
    pipeline_name: str,
    question: str,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> PipelineRunOutcome:
    loaded = load_build(build_dir)
    entry = _pipeline_entry(loaded.resolved_spec, pipeline_name)
    index_name = entry["config"]["index"]["index"]
    _require_built_index(loaded.path, index_name)

    factory = ComponentFactory(
        loaded.resolved_spec, build_dir=loaded.path, overrides=overrides
    )
    pipeline = factory.pipeline(pipeline_name)

    run_id = f"run-{uuid.uuid4().hex[:12]}"
    ctx = ExecutionContext(
        run_id=run_id,
        build_id=loaded.manifest.build_id,
        artifact_store=ArtifactStore(loaded.path / "runtime" / "artifacts"),
    )
    identity = {
        "plugin": entry["plugin"],
        "version": entry["version"],
        "name": pipeline_name,
    }

    started = time.monotonic()
    try:
        result = pipeline.run(Query(text=question), ctx).to_dict()
    except NoResults as outcome:
        diagnostic = ctx.report_error(outcome)
        result = _no_results_dict(identity, diagnostic)
    elapsed = time.monotonic() - started

    run_manifest = RunManifest(
        run_id=run_id,
        build_id=loaded.manifest.build_id,
        pipeline=identity,
        resolved_config_hash=hash_canonical(entry),
        index_ids=[index_name],
        timings={"run_seconds": elapsed},
        diagnostics=[d.to_dict() for d in ctx.diagnostics],
    )
    write_run(loaded.path, run_id, run_manifest, ctx, result)
    return PipelineRunOutcome(
        build_dir=loaded.path,
        pipeline=pipeline_name,
        run_id=run_id,
        result=result,
        diagnostics=tuple(ctx.diagnostics),
    )


def _pipeline_entry(spec: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    pipelines = spec.get("pipelines", {})
    if name not in pipelines:
        raise ContractError(
            f"Pipeline '{name}' is not declared in the build.",
            code="UNKNOWN_PIPELINE",
            component=name,
        )
    return pipelines[name]


def _require_built_index(build_dir: Path, index_name: str) -> None:
    manifest = build_dir / "indexes" / index_name / "index-manifest.json"
    if not manifest.is_file():
        raise ContractError(
            f"Index '{index_name}' is not materialized in this build. "
            "Run 'rag index' first.",
            code="INDEX_NOT_BUILT",
            component=index_name,
        )


def _no_results_dict(identity: dict[str, Any], diagnostic: Diagnostic) -> dict[str, Any]:
    return {
        "results": [],
        "presentation": {"documents_returned": 0},
        "pipeline": identity,
        "provenance": {},
        "diagnostics": [diagnostic.to_dict()],
    }
