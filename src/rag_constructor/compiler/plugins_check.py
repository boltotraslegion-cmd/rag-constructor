"""Checks that every plugin instance resolves against the registry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator

from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.plugins.registry import PluginRegistry


def check_plugins(
    spec: Mapping[str, Any], registry: PluginRegistry
) -> list[Diagnostic]:
    strict = spec["validation"]["mode"] == "strict"
    unknown_severity = Severity.ERROR if strict else Severity.WARNING
    diagnostics: list[Diagnostic] = []
    for section in ("components", "pipelines"):
        for name, entry in spec[section].items():
            plugin = entry["plugin"]
            version = entry["version"]
            spec_path = f"$.{section}.{name}"
            descriptor = registry.find(plugin, version)
            if descriptor is not None:
                diagnostics.extend(_check_config(descriptor.config_schema, entry, spec_path))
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


def _check_config(
    config_schema: Mapping[str, Any] | None,
    entry: Mapping[str, Any],
    spec_path: str,
) -> list[Diagnostic]:
    if config_schema is None:
        return []
    validator = Draft202012Validator(config_schema)
    diagnostics = []
    for error in sorted(validator.iter_errors(entry.get("config", {})), key=lambda e: list(e.absolute_path)):
        path = f"{spec_path}.config"
        for segment in error.absolute_path:
            path += f"[{segment}]" if isinstance(segment, int) else f".{segment}"
        diagnostics.append(
            Diagnostic(
                code="PLUGIN_CONFIG_VIOLATION",
                severity=Severity.ERROR,
                spec_path=path,
                message=error.message,
                reason=f"Plugin config schema rule '{error.validator}' failed.",
            )
        )
    return diagnostics
