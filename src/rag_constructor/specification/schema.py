"""SystemSpec JSON Schema access and the jsonschema→Diagnostic conversion.

The schema ships as a packaged resource, so it loads identically from a
repository checkout and an installed wheel. All conversion of schema engine
errors into diagnostics funnels through :func:`schema_diagnostics`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from importlib import resources
from typing import Any

from jsonschema import Draft202012Validator

from rag_constructor.diagnostics import Diagnostic, Severity, format_spec_path

SCHEMA_RESOURCE = "system-spec-v0.1.schema.json"


@lru_cache(maxsize=1)
def system_spec_schema() -> dict[str, Any]:
    """Return the cached Draft 2020-12 SystemSpec schema."""
    text = (
        resources.files("rag_constructor.specification.data")
        .joinpath(SCHEMA_RESOURCE)
        .read_text(encoding="utf-8")
    )
    return json.loads(text)


def schema_diagnostics(
    document: Any,
    *,
    schema: Mapping[str, Any],
    code: str,
    reason_label: str,
    base_path: tuple[Any, ...] = (),
) -> list[Diagnostic]:
    """Convert schema validation errors into diagnostics at a base spec path."""
    validator = Draft202012Validator(schema)
    diagnostics = []
    for error in sorted(validator.iter_errors(document), key=lambda e: list(e.absolute_path)):
        diagnostics.append(
            Diagnostic(
                code=code,
                severity=Severity.ERROR,
                spec_path=format_spec_path([*base_path, *error.absolute_path]),
                message=error.message,
                reason=f"{reason_label} rule '{error.validator}' failed.",
            )
        )
    return diagnostics
