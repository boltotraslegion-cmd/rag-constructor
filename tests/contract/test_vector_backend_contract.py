"""Vector backend contract: qdrant-local and chroma persistent implement
the same IndexWriter contract and store seam (P0.6, acceptance scenario 2:
swapping backends changes the build, not the core).

The suite runs against both adapters with the in-memory store injected;
the real vendor packages are covered by integration tests.
"""

import pytest

from rag_constructor.adapters.chroma_local import ChromaPersistentBackend
from rag_constructor.adapters.qdrant_local import QdrantLocalBackend
from rag_constructor.adapters.vector_store import InMemoryVectorStore
from rag_constructor.domain.artifacts import chunk_artifact
from rag_constructor.domain.artifacts.representations import representation_artifact
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import ContractError


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def qdrant_backend(tmp_path):
    return QdrantLocalBackend(
        path=str(tmp_path / "qdrant"),
        index_id="main",
        client_factory=lambda path: InMemoryVectorStore(),
    )


def chroma_backend(tmp_path):
    return ChromaPersistentBackend(
        path=str(tmp_path / "chroma"),
        index_id="main",
        client_factory=lambda path: InMemoryVectorStore(),
    )


BACKENDS = {"qdrant": qdrant_backend, "chroma": chroma_backend}


def make_representation(vectors, chunk_prefix="c"):
    items = []
    for i, vector in enumerate(vectors):
        chunk = chunk_artifact(
            document_id="doc-1",
            chunk_id=f"{chunk_prefix}{i}",
            content=f"chunk text {i}",
            section_path=["Intro"],
            page_range=[1, 1],
            source_span={"section_path": ["Intro"], "word_start": 0, "word_end": 2},
            chunker_fingerprint="fake-chunker@0.0.1",
        )
        items.append({"chunk_id": chunk.payload["chunk_id"], "vector": vector, "chunk": chunk.payload})
    return representation_artifact(
        model={"plugin": "fake-embedder", "version": "0.1.0", "name": "fake"},
        dimensions=len(vectors[0]),
        items=items,
    )


@pytest.mark.parametrize("backend_name", list(BACKENDS))
def test_write_produces_dense_vector_index_artifact(tmp_path, backend_name) -> None:
    backend = BACKENDS[backend_name](tmp_path)
    representation = make_representation([[1.0, 0.0], [0.0, 1.0]])

    index = backend.write(representation, make_ctx())

    assert index.kind == "dense-vector-index/v1"
    payload = index.payload
    assert payload["index_id"] == "main"
    assert payload["backend"]["plugin"].endswith("backend")
    assert payload["backend"]["version"] == "0.1.0"
    assert payload["dimensions"] == 2
    assert payload["capabilities"]["distance"] == "cosine"
    assert payload["representation_refs"] == [representation.artifact_id]
    assert payload["embedding_fingerprint"] == representation.payload["model_config_hash"]
    assert payload["build_config_hash"]


@pytest.mark.parametrize("backend_name", list(BACKENDS))
def test_written_chunks_are_searchable_with_payloads(tmp_path, backend_name) -> None:
    backend = BACKENDS[backend_name](tmp_path)
    representation = make_representation([[1.0, 0.0], [0.0, 1.0]])
    backend.write(representation, make_ctx())

    hits = backend.open_store().search("main", [1.0, 0.0], top_k=2)

    assert [hit["id"] for hit in hits] == ["c0", "c1"]
    assert hits[0]["payload"]["content"] == "chunk text 0"
    assert hits[0]["payload"]["page_range"] == [1, 1]


@pytest.mark.parametrize("backend_name", list(BACKENDS))
def test_search_rejects_embedding_dimension_mismatch(tmp_path, backend_name) -> None:
    backend = BACKENDS[backend_name](tmp_path)
    backend.write(make_representation([[1.0, 0.0]]), make_ctx())

    with pytest.raises(ContractError, match="EMBEDDING_DIMENSION_MISMATCH|dimension"):
        backend.open_store().search("main", [1.0, 0.0, 0.0], top_k=1)


@pytest.mark.parametrize("backend_name", list(BACKENDS))
def test_repeated_write_reuses_collection_and_replaces_points(tmp_path, backend_name) -> None:
    backend = BACKENDS[backend_name](tmp_path)
    backend.write(make_representation([[1.0, 0.0]]), make_ctx())
    backend.write(make_representation([[0.0, 1.0]]), make_ctx())

    assert backend.open_store().collection_size("main") == 1
