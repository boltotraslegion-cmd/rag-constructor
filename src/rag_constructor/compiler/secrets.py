"""Detection of inline secrets inside SystemSpec configuration values."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rag_constructor.diagnostics import Diagnostic, Severity, format_spec_path
from rag_constructor.secrets import is_inline_secret


def detect_secrets(spec: Mapping[str, Any]) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    for section in ("components", "pipelines"):
        for name, entry in spec[section].items():
            diagnostics.extend(
                _scan(entry.get("config", {}), [section, name, "config"])
            )
    return diagnostics


def _scan(value: Any, path: list[Any]) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_path = [*path, key]
            if is_inline_secret(key, item):
                diagnostics.append(
                    Diagnostic(
                        code="SECRET_IN_SPEC",
                        severity=Severity.ERROR,
                        spec_path=format_spec_path(key_path),
                        message=f"Configuration key '{key}' holds an inline secret value.",
                        reason="Secrets are forbidden in specs, manifests, traces and tests.",
                        suggestions=(
                            f"Replace the value with an environment reference, e.g. '{key}_env'.",
                        ),
                    )
                )
            else:
                diagnostics.extend(_scan(item, key_path))
    elif isinstance(value, list):
        for position, item in enumerate(value):
            diagnostics.extend(_scan(item, [*path, position]))
    return diagnostics
