"""`rag build`: compile a SystemSpec into the autonomous build directory.

On success the build directory contains build-manifest.json,
resolved-system-spec.json, plugins.lock.json and diagnostics.json
(architecture section 8). On failure nothing is written: a failed build
never leaves a half-materialized directory behind.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_constructor import __version__
from rag_constructor.compiler import CompileResult, compile_system_spec
from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.domain.artifacts import BuildManifest

RESOLVED_SPEC_FILE = "resolved-system-spec.json"
PLUGINS_LOCK_FILE = "plugins.lock.json"
DIAGNOSTICS_FILE = "diagnostics.json"
BUILD_MANIFEST_FILE = "build-manifest.json"


@dataclass(frozen=True)
class BuildOutcome:
    diagnostics: tuple[Diagnostic, ...]
    manifest: BuildManifest | None = None
    build_dir: Path | None = None

    @property
    def ok(self) -> bool:
        return self.manifest is not None


def build_system(spec: Mapping[str, Any], output_dir: str | Path) -> BuildOutcome:
    result = compile_system_spec(spec)
    if not result.ok or result.resolved is None:
        return BuildOutcome(diagnostics=result.diagnostics)
    return _materialize(result, Path(output_dir))


def _materialize(result: CompileResult, output_dir: Path) -> BuildOutcome:
    resolved = result.resolved
    assert resolved is not None
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / RESOLVED_SPEC_FILE).write_text(
        resolved.canonical_json + "\n", encoding="utf-8"
    )
    (output_dir / PLUGINS_LOCK_FILE).write_text(
        json.dumps(list(resolved.plugin_lock), indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / DIAGNOSTICS_FILE).write_text(
        json.dumps([d.to_dict() for d in result.diagnostics], indent=2) + "\n",
        encoding="utf-8",
    )

    warnings = [
        d.to_dict() for d in result.diagnostics if d.severity == Severity.WARNING
    ]
    manifest = BuildManifest(
        build_id=f"build-{resolved.build_hash[:16]}",
        build_hash=resolved.build_hash,
        resolved_spec_ref=RESOLVED_SPEC_FILE,
        plugin_lock=resolved.plugin_lock,
        environment_fingerprint={
            "python": platform.python_version(),
            "rag_constructor": __version__,
        },
        warnings=warnings,
    )
    manifest.save(output_dir / BUILD_MANIFEST_FILE)
    return BuildOutcome(
        diagnostics=result.diagnostics, manifest=manifest, build_dir=output_dir
    )
