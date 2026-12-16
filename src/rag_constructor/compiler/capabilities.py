"""Checks of versioned artifact kinds against plugin capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.plugins.descriptor import PluginDescriptor
from rag_constructor.plugins.registry import PluginRegistry
from rag_constructor.specification.bindings import PIPELINE_BINDINGS
from rag_constructor.specification.index import ReferenceIndex
from rag_constructor.specification.refs import COMPONENT, INDEX


def check_capabilities(
    spec: Mapping[str, Any], registry: PluginRegistry, index: ReferenceIndex
) -> list[Diagnostic]:
    known_kinds = {
        kind
        for descriptor in registry.descriptors()
        for kind in (*descriptor.produces, *descriptor.consumes)
    }
    diagnostics: list[Diagnostic] = []

    def descriptor_of(component_name: str) -> PluginDescriptor | None:
        entry = spec["components"].get(component_name)
        if entry is None:
            return None
        return registry.find(entry["plugin"], entry["version"])

    for index_name, index_entry in spec["indexes"].items():
        kind = index_entry["artifact"]["kind"]
        if kind not in known_kinds:
            diagnostics.append(
                Diagnostic(
                    code="UNKNOWN_ARTIFACT_KIND",
                    severity=Severity.WARNING,
                    spec_path=f"$.indexes.{index_name}.artifact.kind",
                    message=f"Artifact kind '{kind}' is not declared by any registered plugin.",
                    reason="Unknown extension kinds are allowed but not verified.",
                    suggestions=(
                        "Register a plugin descriptor that declares this artifact kind.",
                    ),
                )
            )
        builder_ref = index.find(COMPONENT, ("indexes", index_name, "builder"))
        if builder_ref is None:
            continue
        builder = descriptor_of(builder_ref.target)
        if builder is not None and builder.produces and kind not in builder.produces:
            diagnostics.append(_incompatible(f"$.indexes.{index_name}", kind, builder))

    for pipeline_name in spec["pipelines"]:
        for binding in PIPELINE_BINDINGS:
            index_ref = index.find(
                INDEX, ("pipelines", pipeline_name, "config", binding.index_key)
            )
            consumer_ref = index.find(
                COMPONENT, ("pipelines", pipeline_name, "config", binding.consumer_key)
            )
            if index_ref is None or consumer_ref is None:
                continue
            kind = spec["indexes"][index_ref.target]["artifact"]["kind"]
            consumer = descriptor_of(consumer_ref.target)
            if (
                consumer is not None
                and consumer.consumes
                and kind not in consumer.consumes
            ):
                diagnostics.append(
                    _incompatible(f"$.pipelines.{pipeline_name}", kind, consumer)
                )

    return diagnostics


def _incompatible(spec_path: str, kind: str, descriptor: PluginDescriptor) -> Diagnostic:
    declared = ", ".join((*descriptor.produces, *descriptor.consumes))
    return Diagnostic(
        code="INCOMPATIBLE_INDEX_KIND",
        severity=Severity.ERROR,
        spec_path=spec_path,
        message=(
            f"Artifact kind '{kind}' conflicts with plugin "
            f"'{descriptor.name}' {descriptor.version}."
        ),
        reason=f"The plugin declares supported kinds: {declared}.",
        suggestions=(
            "Align the index artifact kind with the plugin capabilities.",
        ),
    )
