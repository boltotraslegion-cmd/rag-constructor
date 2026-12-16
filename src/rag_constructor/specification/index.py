"""ReferenceIndex: the resolved partition of a spec's references.

Built once per validation run, after schema validation passed. Checks that
need resolved references take the index as an argument, which makes the
phase ordering ("references are resolved before capabilities are checked")
a data dependency instead of a call-order convention.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from rag_constructor.specification.refs import (
    COMPONENT,
    INDEX,
    SpecRef,
    collect_refs,
    iter_named_configs,
)


@dataclass(frozen=True)
class ReferenceIndex:
    """All references of a spec, partitioned by resolvability."""

    resolved: tuple[SpecRef, ...]
    unresolved: tuple[SpecRef, ...]
    component_graph: Mapping[str, tuple[str, ...]]

    def find(self, kind: str, path: tuple[Any, ...]) -> SpecRef | None:
        """The resolved reference of a kind at an exact path, if any."""
        for ref in self.resolved:
            if ref.kind == kind and ref.path == path:
                return ref
        return None


def build_reference_index(spec: Mapping[str, Any]) -> ReferenceIndex:
    components = spec["components"]
    indexes = spec["indexes"]
    refs: list[SpecRef] = []
    component_graph: dict[str, tuple[str, ...]] = {}
    for named in iter_named_configs(spec):
        named_refs = collect_refs(named.config, named.path)
        if named.section == "components":
            component_graph[named.name] = tuple(
                ref.target for ref in named_refs if ref.kind == COMPONENT
            )
        refs.extend(named_refs)
    for name, index in indexes.items():
        refs.extend(collect_refs(index, ("indexes", name)))
    resolved: list[SpecRef] = []
    unresolved: list[SpecRef] = []
    for ref in refs:
        declared = components if ref.kind == COMPONENT else indexes
        (resolved if ref.target in declared else unresolved).append(ref)
    return ReferenceIndex(
        resolved=tuple(resolved),
        unresolved=tuple(unresolved),
        component_graph=component_graph,
    )
