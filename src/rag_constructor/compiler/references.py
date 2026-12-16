"""Semantic validation of component/index references inside a SystemSpec."""

from __future__ import annotations

from collections.abc import Mapping

from rag_constructor.diagnostics import Diagnostic, Severity, format_spec_path
from rag_constructor.specification.index import ReferenceIndex
from rag_constructor.specification.refs import COMPONENT, SpecRef


def validate_references(index: ReferenceIndex) -> list[Diagnostic]:
    diagnostics = [_unresolved_diagnostic(ref) for ref in index.unresolved]
    diagnostics.extend(_detect_cycles(index.component_graph))
    return diagnostics


def _unresolved_diagnostic(ref: SpecRef) -> Diagnostic:
    code = "UNRESOLVED_COMPONENT_REF" if ref.kind == COMPONENT else "UNRESOLVED_INDEX_REF"
    return Diagnostic(
        code=code,
        severity=Severity.ERROR,
        spec_path=format_spec_path(list(ref.path)),
        message=f"{ref.kind.capitalize()} '{ref.target}' is not declared in '{ref.kind}s'.",
        reason="The reference does not match any declared name.",
        suggestions=(f"Declare '{ref.target}' in the '{ref.kind}s' section.",),
    )


def _detect_cycles(graph: Mapping[str, tuple[str, ...]]) -> list[Diagnostic]:
    diagnostics = []
    reported: set[frozenset[str]] = set()
    visiting: list[str] = []
    visited: set[str] = set()

    def visit(node: str) -> None:
        if node in visited:
            return
        if node in visiting:
            cycle = visiting[visiting.index(node):]
            members = frozenset(cycle)
            if members not in reported:
                reported.add(members)
                chain = " -> ".join([*cycle, cycle[0]])
                diagnostics.append(
                    Diagnostic(
                        code="REFERENCE_CYCLE",
                        severity=Severity.ERROR,
                        spec_path=f"$.components.{cycle[0]}",
                        message=f"Component reference cycle detected: {chain}.",
                        reason="Component configurations must form an acyclic reference graph.",
                        suggestions=("Break the cycle by removing one of the references.",),
                    )
                )
            return
        visiting.append(node)
        for target in graph.get(node, ()):
            if target in graph:
                visit(target)
        visiting.pop()
        visited.add(node)

    for node in graph:
        visit(node)
    return diagnostics
