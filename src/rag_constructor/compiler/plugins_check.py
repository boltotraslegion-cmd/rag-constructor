"""Checks that every plugin instance resolves against the registry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.plugins.registry import PluginRegistry
from rag_constructor.specification.refs import iter_named_configs
from rag_constructor.specification.schema import schema_diagnostics


def check_plugins(
    spec: Mapping[str, Any], registry: PluginRegistry
) -> list[Diagnostic]:
    strict = spec["validation"]["mode"] == "strict"
    unknown_severity = Severity.ERROR if strict else Severity.WARNING
    diagnostics: list[Diagnostic] = []
    for named in iter_named_configs(spec):
        entry = spec[named.section][named.name]
        plugin = entry["plugin"]
        version = entry["version"]
        spec_path = f"$.{named.section}.{named.name}"
        descriptor = registry.find(plugin, version)
        if descriptor is not None:
            if descriptor.config_schema is not None:
                diagnostics.extend(
                    schema_diagnostics(
                        named.config,
                        schema=descriptor.config_schema,
                        code="PLUGIN_CONFIG_VIOLATION",
                        reason_label="Plugin config schema",
                        base_path=named.path,
                    )
                )
            continue
        if registry.knows_name(plugin):
            diagnostics.append(
                Diagnostic(
                    code="UNKNOWN_PLUGIN_VERSION",
                    severity=unknown_severity,
                    spec_path=spec_path,
                    message=(
                        f"Plugin '{plugin}' has no registered descriptor "
                        f"for version '{version}'."
                    ),
                    reason="The plugin name is known but this version is not registered.",
                    suggestions=(
                        f"Register a descriptor for '{plugin}' version '{version}'.",
                    ),
                )
            )
        else:
            diagnostics.append(
                Diagnostic(
                    code="UNKNOWN_PLUGIN",
                    severity=unknown_severity,
                    spec_path=spec_path,
                    message=f"Plugin '{plugin}' is not registered.",
                    reason="The registry has no descriptor for this plugin name.",
                    suggestions=(
                        f"Register a descriptor for '{plugin}' or fix the plugin name.",
                    ),
                )
            )
    return diagnostics
