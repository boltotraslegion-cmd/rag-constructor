"""Loading an autonomous build directory and writing run records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_constructor.assembly.build import BUILD_MANIFEST_FILE, RESOLVED_SPEC_FILE
from rag_constructor.domain.artifacts import BuildManifest, RunManifest
from rag_constructor.execution.context import ExecutionContext


class BuildDirError(Exception):
    """The directory is not a materialized autonomous build."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class LoadedBuild:
    path: Path
    manifest: BuildManifest
    resolved_spec: dict[str, Any]


def load_build(build_dir: str | Path) -> LoadedBuild:
    path = Path(build_dir)
    manifest_path = path / BUILD_MANIFEST_FILE
    spec_path = path / RESOLVED_SPEC_FILE
    if not manifest_path.is_file() or not spec_path.is_file():
        raise BuildDirError(
            code="BUILD_DIR_INVALID",
            message=(
                f"'{path}' is not a build directory: expected "
                f"{BUILD_MANIFEST_FILE} and {RESOLVED_SPEC_FILE}. "
                "Run 'rag build' first."
            ),
        )
    return LoadedBuild(
        path=path,
        manifest=BuildManifest.load(manifest_path),
        resolved_spec=json.loads(spec_path.read_text(encoding="utf-8")),
    )


def write_run(
    build_dir: Path,
    run_id: str,
    manifest: RunManifest,
    ctx: ExecutionContext,
    result: dict[str, Any] | None = None,
) -> Path:
    run_dir = build_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest.save(run_dir / "run-manifest.json")
    ctx.tracer.dump_jsonl(run_dir / "events.jsonl")
    if result is not None:
        (run_dir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return run_dir
