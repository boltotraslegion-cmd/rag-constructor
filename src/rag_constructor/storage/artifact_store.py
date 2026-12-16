"""Filesystem content-addressed artifact store."""

from __future__ import annotations

import json
from pathlib import Path

from rag_constructor.domain.artifacts import Artifact


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    def put(self, artifact: Artifact) -> str:
        path = self._path_for(artifact.artifact_id)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(artifact.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return artifact.artifact_id

    def get(self, artifact_id: str) -> Artifact:
        path = self._path_for(artifact_id)
        if not path.is_file():
            raise KeyError(artifact_id)
        return Artifact.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def has(self, artifact_id: str) -> bool:
        return self._path_for(artifact_id).is_file()

    def _path_for(self, artifact_id: str) -> Path:
        return self._root / artifact_id[:2] / f"{artifact_id}.json"
