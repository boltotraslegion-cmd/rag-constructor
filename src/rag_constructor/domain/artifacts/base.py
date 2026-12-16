"""Versioned artifact envelope.

Every artifact has kind, schema_version, artifact_id and created_at.
The artifact_id is a content hash over kind, schema_version and payload:
identity includes the schema version and the producing content, and never
depends on wall-clock time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from rag_constructor.hashing import hash_canonical

KIND_PATTERN = re.compile(r"^[a-z][a-z0-9-]*/v[1-9][0-9]*$")


@dataclass(frozen=True)
class Artifact:
    kind: str
    schema_version: str
    artifact_id: str
    created_at: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "artifact_id": self.artifact_id,
            "created_at": self.created_at,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Artifact:
        return cls(
            kind=data["kind"],
            schema_version=data["schema_version"],
            artifact_id=data["artifact_id"],
            created_at=data["created_at"],
            payload=data["payload"],
        )


def build_artifact(
    kind: str,
    schema_version: str,
    payload: dict[str, Any],
    created_at: str | None = None,
) -> Artifact:
    if not KIND_PATTERN.match(kind):
        msg = f"Artifact kind '{kind}' must be versioned, e.g. 'chunk/v1'."
        raise ValueError(msg)
    artifact_id = hash_canonical(
        {"kind": kind, "schema_version": schema_version, "payload": payload}
    )
    return Artifact(
        kind=kind,
        schema_version=schema_version,
        artifact_id=artifact_id,
        created_at=created_at or _utc_now(),
        payload=payload,
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
