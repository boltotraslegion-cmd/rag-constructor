"""Checks of versioned artifact kinds against plugin capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.plugins.descriptor import PluginDescriptor
from rag_constructor.plugins.registry import PluginRegistry


def check_capabilities(
    spec: Mapping[str, Any], registry: PluginRegistry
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

    for index_name, index in spec["indexes"].items():
        kind = index["artifact"]["kind"]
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
        builder = descriptor_of(index["builder"]["component"])
        if builder is not None and builder.produces and kind not in builder.produces:
            diagnostics.append(_incompatible(f"$.indexes.{index_name}", kind, builder))

    for pipeline_name, pipeline in spec["pipelines"].items():
        config = pipeline.get("config", {})
        index_ref = config.get("index")
        retriever_ref = config.get("retriever")
        if not (
            isinstance(index_ref, Mapping)
            and set(index_ref) == {"index"}
            and index_ref["index"] in spec["indexes"]
            and isinstance(retriever_ref, Mapping)
            and set(retriever_ref) == {"component"}
            and retriever_ref["component"] in spec["components"]
        ):
            continue
        kind = spec["indexes"][index_ref["index"]]["artifact"]["kind"]
        retriever = descriptor_of(retriever_ref["component"])
        if retriever is not None and retriever.consumes and kind not in retriever.consumes:
            diagnostics.append(_incompatible(f"$.pipelines.{pipeline_name}", kind, retriever))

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
