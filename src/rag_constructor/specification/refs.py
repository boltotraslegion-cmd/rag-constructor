"""Reference envelopes and config-section traversal of a SystemSpec tree.

The single definition of the {"component": name} / {"index": name} envelope
shape and of the sections that hold plugin configs. All spec checks consume
these helpers instead of re-implementing recursive walks.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

RefKind = str
COMPONENT: RefKind = "component"
INDEX: RefKind = "index"

CONFIG_SECTIONS: tuple[str, ...] = ("components", "pipelines")


@dataclass(frozen=True)
class SpecRef:
    """One reference envelope occurrence inside a spec."""

    kind: RefKind
    target: str
    path: tuple[Any, ...]


@dataclass(frozen=True)
class NamedConfig:
    """The config mapping of one component or pipeline entry."""

    section: str
    name: str
    config: Mapping[str, Any]
    path: tuple[Any, ...]


def ref_envelope(value: Any) -> tuple[RefKind, str] | None:
    """Return (kind, target) iff value is exactly a reference envelope."""
    if isinstance(value, Mapping):
        keys = set(value)
        if keys == {COMPONENT} and isinstance(value[COMPONENT], str):
            return COMPONENT, value[COMPONENT]
        if keys == {INDEX} and isinstance(value[INDEX], str):
            return INDEX, value[INDEX]
    return None


def collect_refs(value: Any, path: tuple[Any, ...] = ()) -> list[SpecRef]:
    """Find reference envelopes at any depth of a spec subtree."""
    envelope = ref_envelope(value)
    if envelope is not None:
        kind, target = envelope
        return [SpecRef(kind=kind, target=target, path=path)]
    refs: list[SpecRef] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            refs.extend(collect_refs(item, (*path, key)))
    elif isinstance(value, list):
        for position, item in enumerate(value):
            refs.extend(collect_refs(item, (*path, position)))
    return refs


def iter_named_configs(spec: Mapping[str, Any]) -> Iterator[NamedConfig]:
    """Yield the config of every component and pipeline entry."""
    for section in CONFIG_SECTIONS:
        for name, entry in spec[section].items():
            yield NamedConfig(
                section=section,
                name=name,
                config=entry.get("config", {}),
                path=(section, name, "config"),
            )
