"""Ollama embedding adapter (P0.6).

Talks to the Ollama `/api/embed` endpoint over plain HTTP (stdlib urllib —
no vendor SDK). The transport is a single injectable callable, which keeps
the adapter fully testable offline. Connection failures are
ResourceUnavailable; HTTP errors are RemoteServiceError — neither is ever
masked as empty results. The declared network policy is checked against
the Ollama host before any request.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from rag_constructor.domain.artifacts import Artifact
from rag_constructor.domain.artifacts.representations import representation_artifact
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import RemoteServiceError, ResourceUnavailable

PLUGIN = "ollama-embedding"
VERSION = "0.1.0"

Transport = Callable[[str, dict], dict]


class TransportError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def urllib_transport(url: str, payload: dict) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise TransportError(status=error.code, message=str(error)) from error


class OllamaEmbeddingBuilder:
    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3-embedding:4b",
        batch_size: int = 8,
        transport: Transport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._batch_size = batch_size
        self._transport = transport or urllib_transport

    def build(self, chunks: Sequence[Artifact], ctx: ExecutionContext) -> Artifact:
        texts = [chunk.payload["content"] for chunk in chunks]
        vectors = self._embed_texts(texts, ctx)
        items = [
            {
                "chunk_id": chunk.payload["chunk_id"],
                "vector": vector,
                "chunk": dict(chunk.payload),
            }
            for chunk, vector in zip(chunks, vectors)
        ]
        return representation_artifact(
            model={"plugin": PLUGIN, "version": VERSION, "name": self._model},
            dimensions=len(vectors[0]) if vectors else 0,
            items=items,
        )

    def embed(self, text: str, ctx: ExecutionContext | None = None) -> list[float]:
        return self._embed_texts([text], ctx)[0]

    def _embed_texts(
        self, texts: list[str], ctx: ExecutionContext | None
    ) -> list[list[float]]:
        if ctx is not None:
            ctx.check_network(urlparse(self._base_url).hostname or "")
        url = f"{self._base_url}/api/embed"
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._request(url, batch))
        return vectors

    def _request(self, url: str, batch: list[str]) -> list[list[float]]:
        try:
            response = self._transport(url, {"model": self._model, "input": batch})
        except TransportError as error:
            msg = f"Ollama embed request failed with status {error.status}: {error.message}"
            raise RemoteServiceError(msg, code="OLLAMA_HTTP_ERROR", component=PLUGIN) from error
        except OSError as error:
            msg = f"Ollama server at {self._base_url} is unreachable: {error}"
            raise ResourceUnavailable(msg, code="OLLAMA_UNAVAILABLE", component=PLUGIN) from error
        return [[float(v) for v in vector] for vector in response["embeddings"]]
