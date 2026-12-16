"""Static description of a plugin version known to the compiler."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PluginDescriptor:
    name: str
    version: str
    contract: str
    config_schema: Mapping[str, Any] | None = None
    produces: tuple[str, ...] = field(default_factory=tuple)
    consumes: tuple[str, ...] = field(default_factory=tuple)
