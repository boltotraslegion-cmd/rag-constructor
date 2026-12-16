"""Semantic validation of component/index references inside a SystemSpec."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rag_constructor.diagnostics import Diagnostic, Severity, format_spec_path

RefKind = str
COMPONENT: RefKind = "component"
INDEX: RefKind = "index"


def collect_refs(value: Any, path: list[Any]) -> list[tuple[RefKind, str, list[Any]]]:
    """Find {"component": name} / {"index": name} references at any depth."""
    refs: list[tuple[RefKind, str, list[Any]]] = []
    if isinstance(value, Mapping):
        keys = set(value)
        if keys == {COMPONENT} and isinstance(value[COMPONENT], str):
            refs.append((COMPONENT, value[COMPONENT], path))
        elif keys == {INDEX} and isinstance(value[INDEX], str):
            refs.append((INDEX, value[INDEX], path))
        else:
            for key, item in value.items():
                refs.extend(collect_refs(item, [*path, key]))
    elif isinstance(value, list):
        for position, item in enumerate(value):
            refs.extend(collect_refs(item, [*path, position]))
    return refs


def validate_references(spec: Mapping[str, Any]) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    components = spec["components"]
    indexes = spec["indexes"]

    component_graph: dict[str, list[str]] = {}
    named_sections: list[tuple[str, Mapping[str, Any]]] = [
        ("components", components),
        ("pipelines", spec["pipelines"]),
    ]
    for section, entries in named_sections:
        for name, entry in entries.items():
            refs = collect_refs(entry.get("config", {}), [section, name, "config"])
            if section == "components":
                component_graph[name] = [target for kind, target, _ in refs if kind == COMPONENT]
            diagnostics.extend(_check_refs(refs, components, indexes))

    for name, index in indexes.items():
        refs = collect_refs(index, ["indexes", name])
        diagnostics.extend(_check_refs(refs, components, indexes))

    diagnostics.extend(_detect_cycles(component_graph))
    return diagnostics


def _check_refs(
    refs: list[tuple[RefKind, str, list[Any]]],
    components: Mapping[str, Any],
    indexes: Mapping[str, Any],
) -> list[Diagnostic]:
    diagnostics = []
    for kind, target, path in refs:
        declared = components if kind == COMPONENT else indexes
        if target in declared:
            continue
        code = "UNRESOLVED_COMPONENT_REF" if kind == COMPONENT else "UNRESOLVED_INDEX_REF"
        diagnostics.append(
            Diagnostic(
                code=code,
                severity=Severity.ERROR,
                spec_path=format_spec_path(path),
                message=f"{kind.capitalize()} '{target}' is not declared in '{kind}s'.",
                reason="The reference does not match any declared name.",
                suggestions=(f"Declare '{target}' in the '{kind}s' section.",),
            )
        )
    return diagnostics


def _detect_cycles(graph: Mapping[str, list[str]]) -> list[Diagnostic]:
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
        for target in graph.get(node, []):
            if target in graph:
                visit(target)
        visiting.pop()
        visited.add(node)

    for node in graph:
        visit(node)
    return diagnostics
