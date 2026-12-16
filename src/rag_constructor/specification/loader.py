"""Loading SystemSpec documents from files or mappings."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class SpecLoadError(Exception):
    """A spec source could not be read or parsed (IO/JSON failure)."""

    def __init__(self, code: str, message: str, source: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.source = source


def load_system_spec(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load a SystemSpec from a file path, or deep-copy an existing mapping.

    Always returns a fresh dict: callers may mutate the result freely.
    A plain ``str`` is treated as a path, never as JSON text.
    """
    if isinstance(source, Mapping):
        return copy.deepcopy(dict(source))
    path = Path(source)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SpecLoadError(
            code="SPEC_NOT_FOUND",
            message=f"Cannot read SystemSpec at '{path}': {exc.strerror or exc}.",
            source=str(path),
        ) from exc
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SpecLoadError(
            code="SPEC_INVALID_JSON",
            message=f"SystemSpec at '{path}' is not valid JSON: {exc}.",
            source=str(path),
        ) from exc
    if not isinstance(document, dict):
        raise SpecLoadError(
            code="SPEC_NOT_A_MAPPING",
            message=(
                f"SystemSpec at '{path}' must be a JSON object, "
                f"got {type(document).__name__}."
            ),
            source=str(path),
        )
    return document
