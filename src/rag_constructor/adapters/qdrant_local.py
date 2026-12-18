"""Qdrant local persistent backend (P0.6).

IndexWriter implementation over a local qdrant-client. The qdrant SDK is
imported lazily: without it the backend fails with a structured
ResourceUnavailable. Tests inject the store seam (see vector_store.py)
through client_factory, so unit/contract tests never need the package.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag_constructor.domain.artifacts import Artifact
from rag_constructor.domain.artifacts.representations import index_artifact
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import ResourceUnavailable
from rag_constructor.hashing import hash_canonical

PLUGIN = "qdrant-local-backend"
VERSION = "0.1.0"


class QdrantLocalBackend:
    def __init__(
        self,
        *,
        path: str | Path,
        index_id: str,
        distance: str = "cosine",
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._path = str(path)
        self._index_id = index_id
        self._distance = distance
        self._client_factory = client_factory
        self._store: Any = None

    def write(self, representation: Artifact, ctx: ExecutionContext) -> Artifact:
        store = self.open_store()
        dimensions = representation.payload["dimensions"]
        if not store.collection_exists(self._index_id):
            store.create_collection(
                self._index_id, size=dimensions, distance=self._distance
            )
        points = [
            {
                "id": item["chunk_id"],
                "vector": item["vector"],
                "payload": item["chunk"],
            }
            for item in representation.payload["items"]
        ]
        store.upsert(self._index_id, points)
        return index_artifact(
            index_id=self._index_id,
            backend={"plugin": PLUGIN, "version": VERSION, "path": self._path},
            representation_refs=[representation.artifact_id],
            dimensions=dimensions,
            capabilities={"distance": self._distance},
            embedding_fingerprint=representation.payload["model_config_hash"],
            build_config_hash=hash_canonical(
                {
                    "plugin": PLUGIN,
                    "version": VERSION,
                    "path": self._path,
                    "index_id": self._index_id,
                    "distance": self._distance,
                }
            ),
        )

    def open_store(self) -> Any:
        if self._store is None:
            self._store = self._make_store()
        return self._store

    def _make_store(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(self._path)
        return _QdrantStore(self._path)


class _QdrantStore:
    """Thin wrapper mapping the store seam onto a real QdrantClient."""

    def __init__(self, path: str) -> None:
        try:
            from qdrant_client import QdrantClient
        except ImportError:
            msg = (
                "The 'qdrant-client' package is not installed; "
                "qdrant-local-backend requires it at runtime."
            )
            raise ResourceUnavailable(msg, code="QDRANT_UNAVAILABLE", component=PLUGIN) from None
        self._client = QdrantClient(path=path)

    def collection_exists(self, name: str) -> bool:
        return bool(self._client.collection_exists(name))

    def create_collection(self, name: str, *, size: int, distance: str) -> None:
        from qdrant_client.models import Distance, VectorParams

        distances = {
            "cosine": Distance.COSINE,
            "euclid": Distance.EUCLID,
            "dot": Distance.DOT,
        }
        self._client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=size, distance=distances[distance]),
        )

    def upsert(self, name: str, points: list[dict[str, Any]]) -> None:
        import uuid

        from qdrant_client.models import PointStruct

        self._client.upsert(
            collection_name=name,
            points=[
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, point["id"])),
                    vector=point["vector"],
                    payload=point["payload"],
                )
                for point in points
            ],
        )

    def search(self, name: str, vector: list[float], *, top_k: int) -> list[dict[str, Any]]:
        response = self._client.query_points(
            collection_name=name, query=vector, limit=top_k, with_payload=True
        )
        return [
            {
                "id": (point.payload or {}).get("chunk_id", str(point.id)),
                "score": float(point.score),
                "payload": point.payload or {},
            }
            for point in response.points
        ]
