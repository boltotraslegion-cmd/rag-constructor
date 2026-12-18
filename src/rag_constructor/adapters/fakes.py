"""Deterministic offline doubles for tests (P0.6).

FakeEmbedder derives vectors from the chunk text hash: identical text
always yields the identical vector, no network or model files involved.
FakeGenerator renders a deterministic extractive answer that cites the
context evidence ids, so query-pipeline tests never touch a real LLM.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from rag_constructor.domain.artifacts import (
    Artifact,
    BuiltContext,
    GenerationResult,
)
from rag_constructor.domain.artifacts.representations import representation_artifact
from rag_constructor.execution.context import ExecutionContext

EMBEDDER_PLUGIN = "fake-embedder"
GENERATOR_PLUGIN = "fake-generator"
VERSION = "0.1.0"


class FakeEmbedder:
    def __init__(self, *, dimensions: int = 8, model: str = "fake-hash-embedding") -> None:
        if dimensions < 1:
            msg = f"dimensions must be positive, got {dimensions}."
            raise ValueError(msg)
        self._dimensions = dimensions
        self._model = model

    def build(self, chunks: Sequence[Artifact], ctx: ExecutionContext) -> Artifact:
        items = [
            {
                "chunk_id": chunk.payload["chunk_id"],
                "vector": self.embed(chunk.payload["content"]),
                "chunk": dict(chunk.payload),
            }
            for chunk in chunks
        ]
        return representation_artifact(
            model={"plugin": EMBEDDER_PLUGIN, "version": VERSION, "name": self._model},
            dimensions=self._dimensions,
            items=items,
        )

    def embed(self, text: str, ctx: ExecutionContext | None = None) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [
            (digest[i % len(digest)] / 127.5) - 1.0 for i in range(self._dimensions)
        ]
        norm = math.sqrt(sum(value * value for value in raw)) or 1.0
        return [value / norm for value in raw]


class FakeGenerator:
    def generate(self, context: BuiltContext, ctx: ExecutionContext) -> GenerationResult:
        citations = [
            {"evidence_id": evidence_id} for evidence_id in context.evidence_ids
        ]
        text = " ".join(
            f"[{citation['n']}]" for citation in context.selection_policy.get("citations", [])
        )
        answer = f"Grounded answer over {len(context.evidence_ids)} evidence chunk(s). {text}".strip()
        return GenerationResult(
            text=answer,
            model={"plugin": GENERATOR_PLUGIN, "version": VERSION, "name": "fake-echo"},
            params={},
            usage={"total_tokens": len(answer.split())},
            citations=citations,
        )
