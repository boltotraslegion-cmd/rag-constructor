"""Build/Index/Run manifests (sections 5 and 8)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class _JsonManifest:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class BuildManifest(_JsonManifest):
    build_id: str
    build_hash: str
    resolved_spec_ref: str
    plugin_lock: tuple[str, ...] = field(default_factory=tuple)
    environment_fingerprint: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "plugin_lock", tuple(sorted(self.plugin_lock)))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["plugin_lock"] = list(self.plugin_lock)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BuildManifest:
        return cls(
            build_id=data["build_id"],
            build_hash=data["build_hash"],
            resolved_spec_ref=data["resolved_spec_ref"],
            plugin_lock=tuple(data.get("plugin_lock", [])),
            environment_fingerprint=data.get("environment_fingerprint", {}),
            warnings=data.get("warnings", []),
        )


@dataclass(frozen=True)
class IndexManifest(_JsonManifest):
    index_id: str
    artifact_kind: str
    corpus_refs: list[str] = field(default_factory=list)
    representation_refs: list[str] = field(default_factory=list)
    backend: dict[str, Any] = field(default_factory=dict)
    capabilities: dict[str, Any] = field(default_factory=dict)
    embedding_fingerprint: str = ""
    build_config_hash: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexManifest:
        return cls(**data)


@dataclass(frozen=True)
class RunManifest(_JsonManifest):
    run_id: str
    build_id: str
    pipeline: dict[str, Any]
    resolved_config_hash: str
    index_ids: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    artifact_refs: list[str] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunManifest:
        return cls(**data)
