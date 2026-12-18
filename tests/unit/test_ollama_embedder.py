"""OllamaEmbeddingBuilder: HTTP transport, errors, batching (P0.6).

Offline tests inject the transport callable; no Ollama server is touched.
"""

import pytest

from rag_constructor.adapters.ollama import OllamaEmbeddingBuilder, TransportError
from rag_constructor.domain.artifacts import chunk_artifact
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import ContractError, RemoteServiceError, ResourceUnavailable


def make_ctx(**kwargs) -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1", **kwargs)


def make_chunk(chunk_id: str, content: str):
    return chunk_artifact(
        document_id="doc-1",
        chunk_id=chunk_id,
        content=content,
        section_path=["Intro"],
        page_range=[1, 1],
        source_span={"start": 0, "end": len(content)},
        chunker_fingerprint="fake-chunker@0.0.1",
    )


def make_transport(calls: list, dimensions: int = 4):
    def transport(url: str, payload: dict) -> dict:
        calls.append((url, payload))
        return {"embeddings": [[0.1] * dimensions for _ in payload["input"]]}
    return transport


def test_builds_representation_via_ollama_embed_api() -> None:
    calls: list = []
    embedder = OllamaEmbeddingBuilder(
        model="qwen3-embedding:4b", transport=make_transport(calls)
    )
    chunks = [make_chunk("c1", "entropy"), make_chunk("c2", "gas")]

    representation = embedder.build(chunks, make_ctx())

    assert representation.kind == "dense-representation/v1"
    assert representation.payload["model"]["name"] == "qwen3-embedding:4b"
    assert representation.payload["dimensions"] == 4
    assert [i["chunk_id"] for i in representation.payload["items"]] == ["c1", "c2"]
    url, payload = calls[0]
    assert url == "http://127.0.0.1:11434/api/embed"
    assert payload == {"model": "qwen3-embedding:4b", "input": ["entropy", "gas"]}


def test_batches_requests_by_batch_size() -> None:
    calls: list = []
    embedder = OllamaEmbeddingBuilder(batch_size=2, transport=make_transport(calls))
    chunks = [make_chunk(f"c{i}", f"text {i}") for i in range(5)]

    embedder.build(chunks, make_ctx())

    assert [len(payload["input"]) for _, payload in calls] == [2, 2, 1]


def test_network_policy_denies_unlisted_host() -> None:
    embedder = OllamaEmbeddingBuilder(transport=make_transport([]))
    ctx = make_ctx(network_policy={"allow_network": False})

    with pytest.raises(ContractError):
        embedder.build([make_chunk("c1", "text")], ctx)


def test_connection_failure_is_resource_unavailable() -> None:
    def failing_transport(url: str, payload: dict) -> dict:
        raise OSError("connection refused")

    embedder = OllamaEmbeddingBuilder(transport=failing_transport)

    with pytest.raises(ResourceUnavailable) as excinfo:
        embedder.build([make_chunk("c1", "text")], make_ctx())

    assert excinfo.value.code == "OLLAMA_UNAVAILABLE"


def test_http_error_is_remote_service_error() -> None:
    def failing_transport(url: str, payload: dict) -> dict:
        raise TransportError(status=500, message="model not found")

    embedder = OllamaEmbeddingBuilder(transport=failing_transport)

    with pytest.raises(RemoteServiceError):
        embedder.build([make_chunk("c1", "text")], make_ctx())


def test_embed_returns_single_query_vector() -> None:
    calls: list = []
    embedder = OllamaEmbeddingBuilder(transport=make_transport(calls, dimensions=3))

    vector = embedder.embed("entropy of mixing", make_ctx())

    assert vector == [0.1, 0.1, 0.1]
    assert calls[0][1]["input"] == ["entropy of mixing"]
