"""Compile a SystemSpec mapping into diagnostics and a resolved spec."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from rag_constructor.compiler.capabilities import check_capabilities
from rag_constructor.compiler.plugins_check import check_plugins
from rag_constructor.compiler.references import validate_references
from rag_constructor.compiler.resolved import ResolvedSystemSpec, resolve_system_spec
from rag_constructor.compiler.secrets import detect_secrets
from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.plugins.registry import PluginRegistry, default_registry
from rag_constructor.specification.index import build_reference_index
from rag_constructor.specification.schema import schema_diagnostics, system_spec_schema


@dataclass(frozen=True)
class CompileResult:
    diagnostics: tuple[Diagnostic, ...] = field(default_factory=tuple)
    resolved: ResolvedSystemSpec | None = None

    @property
    def ok(self) -> bool:
        return not any(d.severity == Severity.ERROR for d in self.diagnostics)


def compile_system_spec(
    spec: Mapping[str, Any], registry: PluginRegistry | None = None
) -> CompileResult:
    """Validate a SystemSpec and resolve it when validation passes."""
    registry = registry if registry is not None else default_registry()
    diagnostics = schema_diagnostics(
        spec,
        schema=system_spec_schema(),
        code="SCHEMA_VIOLATION",
        reason_label="JSON Schema",
    )
    if any(d.severity == Severity.ERROR for d in diagnostics):
        return CompileResult(diagnostics=tuple(diagnostics))
    reference_index = build_reference_index(spec)
    diagnostics.extend(validate_references(reference_index))
    diagnostics.extend(detect_secrets(spec))
    diagnostics.extend(check_plugins(spec, registry))
    diagnostics.extend(check_capabilities(spec, registry, reference_index))
    if any(d.severity == Severity.ERROR for d in diagnostics):
        return CompileResult(diagnostics=tuple(diagnostics))
    return CompileResult(
        diagnostics=tuple(diagnostics), resolved=resolve_system_spec(spec)
    )
