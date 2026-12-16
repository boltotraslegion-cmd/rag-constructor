"""Resolved SystemSpec: canonical serialization, plugin lock, build hash."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from rag_constructor.hashing import hash_canonical


@dataclass(frozen=True)
class ResolvedSystemSpec:
    spec: Mapping[str, Any]
    canonical_json: str
    build_hash: str
    plugin_lock: tuple[str, ...]


def resolve_system_spec(spec: Mapping[str, Any]) -> ResolvedSystemSpec:
    normalized = _normalize(spec)
    canonical_json = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    build_hash = hash_canonical(normalized)
    return ResolvedSystemSpec(
        spec=normalized,
        canonical_json=canonical_json,
        build_hash=build_hash,
        plugin_lock=_plugin_lock(normalized),
    )


def _normalize(spec: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(spec)
    normalized["components"] = {
        name: _with_defaults(entry, ("config",))
        for name, entry in spec["components"].items()
    }
    normalized["pipelines"] = {
        name: _with_defaults(entry, ("config",))
        for name, entry in spec["pipelines"].items()
    }
    normalized["indexes"] = {
        name: {
            **entry,
            "artifact": _with_defaults(entry["artifact"], ("params",)),
        }
        for name, entry in spec["indexes"].items()
    }
    if "release" in normalized:
        normalized["release"] = _with_defaults(normalized["release"], ("required_suites",))
    return normalized


def _with_defaults(entry: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    result = dict(entry)
    for key in keys:
        if key not in result:
            result[key] = [] if key == "required_suites" else {}
    return result


def _plugin_lock(spec: Mapping[str, Any]) -> tuple[str, ...]:
    pins = {
        f"{entry['plugin']}@{entry['version']}"
        for section in ("components", "pipelines")
        for entry in spec[section].values()
    }
    return tuple(sorted(pins))
