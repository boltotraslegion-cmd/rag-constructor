"""QdrantLocalBackend: persistent vector index writer (P0.6).

Unit tests inject an in-memory store through client_factory; the real
qdrant-client package is imported lazily and covered by integration tests.
"""

import sys

import pytest

from rag_constructor.adapters.fakes import FakeEmbedder
from rag_constructor.adapters.qdrant_local import QdrantLocalBackend
from rag_constructor.adapters.vector_store import InMemoryVectorStore
from rag_constructor.domain.artifacts import chunk_artifact
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import ResourceUnavailable


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_chunk(chunk_id: str, content: str):
    return chunk_artifact(
        document_id="doc-1",
        chunk_id=chunk_id,
        content=content,
        section_path=["Intro"],
        page_range=[1, 2],
        source_span={"section_path": ["Intro"], "word_start": 0, "word_end": 3},
        chunker_fingerprint="fake-chunker@0.0.1",
    )


def make_representation():
    chunks = [make_chunk("c1", "entropy increases"), make_chunk("c2", "ideal gas law")]
    return FakeEmbedder(dimensions=4).build(chunks, make_ctx())


def test_write_materializes_collection_and_returns_index_artifact(tmp_path) -> None:
    store = InMemoryVectorStore()
    backend = QdrantLocalBackend(
        path=str(tmp_path / "qdrant"), index_id="main", client_factory=lambda p: store
    )

    index = backend.write(make_representation(), make_ctx())

    assert index.kind == "dense-vector-index/v1"
    payload = index.payload
    assert payload["index_id"] == "main"
    assert payload["backend"]["plugin"] == "qdrant-local-backend"
    assert payload["dimensions"] == 4
    assert payload["capabilities"]["distance"] == "cosine"
    assert payload["representation_refs"]
    assert payload["embedding_fingerprint"]
    assert payload["build_config_hash"]
    assert store.collection_size("main") == 2


def test_index_artifact_references_the_representation(tmp_path) -> None:
    representation = make_representation()
    backend = QdrantLocalBackend(
        path=str(tmp_path), index_id="main",
        client_factory=lambda p: InMemoryVectorStore(),
    )

    index = backend.write(representation, make_ctx())

    assert index.payload["representation_refs"] == [representation.artifact_id]
    assert index.payload["embedding_fingerprint"] == representation.payload["model_config_hash"]


def test_missing_qdrant_client_is_structured_resource_unavailable(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "qdrant_client", None)
    backend = QdrantLocalBackend(path=str(tmp_path), index_id="main")

    with pytest.raises(ResourceUnavailable) as excinfo:
        backend.write(make_representation(), make_ctx())

    assert excinfo.value.code == "QDRANT_UNAVAILABLE"
