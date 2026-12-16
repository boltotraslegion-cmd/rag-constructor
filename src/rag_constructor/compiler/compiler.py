"""Compile a SystemSpec mapping into diagnostics and a resolved spec."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from rag_constructor.compiler.capabilities import check_capabilities
from rag_constructor.compiler.plugins_check import check_plugins
from rag_constructor.compiler.references import validate_references
from rag_constructor.compiler.resolved import ResolvedSystemSpec, resolve_system_spec
from rag_constructor.compiler.secrets import detect_secrets
from rag_constructor.diagnostics import Diagnostic, Severity, format_spec_path
from rag_constructor.plugins.registry import PluginRegistry, default_registry

SCHEMA_RELATIVE_PATH = Path("specs/system/system-spec-v0.1.schema.json")


@dataclass(frozen=True)
class CompileResult:
    diagnostics: tuple[Diagnostic, ...] = field(default_factory=tuple)
    resolved: ResolvedSystemSpec | None = None

    @property
    def ok(self) -> bool:
        return not any(d.severity == Severity.ERROR for d in self.diagnostics)


@lru_cache(maxsize=1)
def _load_schema() -> dict[str, Any]:
    directory = Path(__file__).resolve().parent
    for candidate in (directory, *directory.parents):
        schema_path = candidate / SCHEMA_RELATIVE_PATH
        if schema_path.is_file():
            return json.loads(schema_path.read_text(encoding="utf-8"))
    msg = f"SystemSpec schema not found at {SCHEMA_RELATIVE_PATH}"
    raise FileNotFoundError(msg)


def _schema_diagnostics(spec: Mapping[str, Any]) -> list[Diagnostic]:
    validator = Draft202012Validator(_load_schema())
    diagnostics = []
    for error in sorted(validator.iter_errors(spec), key=lambda e: list(e.absolute_path)):
        diagnostics.append(
            Diagnostic(
                code="SCHEMA_VIOLATION",
                severity=Severity.ERROR,
                spec_path=format_spec_path(list(error.absolute_path)),
                message=error.message,
                reason=f"JSON Schema rule '{error.validator}' failed.",
            )
        )
    return diagnostics


def compile_system_spec(
    spec: Mapping[str, Any], registry: PluginRegistry | None = None
) -> CompileResult:
    """Validate a SystemSpec and resolve it when validation passes."""
    registry = registry if registry is not None else default_registry()
    diagnostics = _schema_diagnostics(spec)
    if any(d.severity == Severity.ERROR for d in diagnostics):
        return CompileResult(diagnostics=tuple(diagnostics))
    diagnostics.extend(validate_references(spec))
    diagnostics.extend(detect_secrets(spec))
    diagnostics.extend(check_plugins(spec, registry))
    diagnostics.extend(check_capabilities(spec, registry))
    if any(d.severity == Severity.ERROR for d in diagnostics):
        return CompileResult(diagnostics=tuple(diagnostics))
    return CompileResult(
        diagnostics=tuple(diagnostics), resolved=resolve_system_spec(spec)
    )
