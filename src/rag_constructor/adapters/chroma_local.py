"""Chroma persistent backend (P0.6).

Second implementation of the same vector backend contract as
qdrant-local (acceptance scenario 2): swapping backends produces a
different build/index without touching the core. The chromadb package is
imported lazily; tests inject the store seam through client_factory.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag_constructor.domain.artifacts import Artifact
from rag_constructor.domain.artifacts.representations import index_artifact
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import ResourceUnavailable
from rag_constructor.hashing import hash_canonical

PLUGIN = "chroma-persistent-backend"
VERSION = "0.1.0"

_DISTANCES = {"cosine": "cosine", "euclid": "l2", "dot": "ip"}


class ChromaPersistentBackend:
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
        return _ChromaStore(self._path)


class _ChromaStore:
    """Thin wrapper mapping the store seam onto a real chromadb client."""

    def __init__(self, path: str) -> None:
        try:
            import chromadb
        except ImportError:
            msg = (
                "The 'chromadb' package is not installed; "
                "chroma-persistent-backend requires it at runtime."
            )
            raise ResourceUnavailable(msg, code="CHROMA_UNAVAILABLE", component=PLUGIN) from None
        self._client = chromadb.PersistentClient(path=path)

    def _collection(self, name: str):
        return self._client.get_collection(name)

    def collection_exists(self, name: str) -> bool:
        return name in [collection.name for collection in self._client.list_collections()]

    def create_collection(self, name: str, *, size: int, distance: str) -> None:
        self._client.create_collection(
            name=name, metadata={"hnsw:space": _DISTANCES[distance]}
        )

    def upsert(self, name: str, points: list[dict[str, Any]]) -> None:
        collection = self._collection(name)
        collection.upsert(
            ids=[point["id"] for point in points],
            embeddings=[point["vector"] for point in points],
            documents=[point["payload"].get("content", "") for point in points],
            metadatas=[
                {"payload": json.dumps(point["payload"], ensure_ascii=False)}
                for point in points
            ],
        )

    def search(self, name: str, vector: list[float], *, top_k: int) -> list[dict[str, Any]]:
        collection = self._collection(name)
        result = collection.query(
            query_embeddings=[vector], n_results=top_k, include=["metadatas", "distances"]
        )
        hits = []
        for point_id, metadata, distance in zip(
            result["ids"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(
                {
                    "id": point_id,
                    "score": 1.0 - float(distance),
                    "payload": json.loads(metadata["payload"]),
                }
            )
        return hits
