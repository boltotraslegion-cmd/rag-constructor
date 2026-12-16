"""Parsed-document cache keyed by PDF content hash + parser fingerprint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_constructor.domain.artifacts import Artifact
from rag_constructor.hashing import hash_canonical
from rag_constructor.storage.artifact_store import ArtifactStore


def parser_fingerprint(plugin: str, version: str, params: dict[str, Any]) -> str:
    return hash_canonical(
        {"plugin": plugin, "version": version, "params": params}
    )


class ParsedDocumentCache:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._store = ArtifactStore(self._root / "artifacts")

    def get(self, pdf_hash: str, fingerprint: str) -> Artifact | None:
        artifact_id = self._lookup(pdf_hash, fingerprint)
        if artifact_id is None or not self._store.has(artifact_id):
            return None
        return self._store.get(artifact_id)

    def put(self, pdf_hash: str, fingerprint: str, artifact: Artifact) -> str:
        self._store.put(artifact)
        key = self._key(pdf_hash, fingerprint)
        index_path = self._index_path(key)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(
            json.dumps({"artifact_id": artifact.artifact_id}), encoding="utf-8"
        )
        return artifact.artifact_id

    def _lookup(self, pdf_hash: str, fingerprint: str) -> str | None:
        path = self._index_path(self._key(pdf_hash, fingerprint))
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["artifact_id"]

    @staticmethod
    def _key(pdf_hash: str, fingerprint: str) -> str:
        return hash_canonical({"pdf_hash": pdf_hash, "parser_fingerprint": fingerprint})

    def _index_path(self, key: str) -> Path:
        return self._root / "index" / f"{key}.json"
