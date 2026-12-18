"""Vector store seam shared by the vector backends (P0.6).

Both persistent backends (qdrant local, chroma) expose the same narrow
handle: create_collection / collection_exists / upsert / search. The
InMemoryVectorStore implements it deterministically and serves as the
offline double in unit and contract tests — the same backend code paths
are exercised, only the storage engine is substituted.
"""

from __future__ import annotations

import math
from typing import Any

from rag_constructor.execution.errors import ContractError


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._collections: dict[str, dict[str, Any]] = {}

    def collection_exists(self, name: str) -> bool:
        return name in self._collections

    def create_collection(self, name: str, *, size: int, distance: str) -> None:
        self._collections[name] = {"size": size, "distance": distance, "points": {}}

    def collection_size(self, name: str) -> int:
        return len(self._collections[name]["points"])

    def upsert(self, name: str, points: list[dict[str, Any]]) -> None:
        collection = self._collections[name]
        for point in points:
            self._check_dimensions(collection, point["vector"])
            collection["points"][point["id"]] = {
                "vector": [float(v) for v in point["vector"]],
                "payload": point["payload"],
            }

    def search(self, name: str, vector: list[float], *, top_k: int) -> list[dict[str, Any]]:
        collection = self._collections[name]
        self._check_dimensions(collection, vector)
        scored = [
            {
                "id": point_id,
                "score": _cosine(vector, point["vector"]),
                "payload": point["payload"],
            }
            for point_id, point in collection["points"].items()
        ]
        scored.sort(key=lambda hit: (-hit["score"], hit["id"]))
        return scored[:top_k]

    @staticmethod
    def _check_dimensions(collection: dict[str, Any], vector: list[float]) -> None:
        if len(vector) != collection["size"]:
            msg = (
                f"Embedding dimension mismatch: collection expects "
                f"{collection['size']}, got {len(vector)}."
            )
            raise ContractError(msg, code="EMBEDDING_DIMENSION_MISMATCH")


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left)) or 1.0
    norm_right = math.sqrt(sum(b * b for b in right)) or 1.0
    return dot / (norm_left * norm_right)
