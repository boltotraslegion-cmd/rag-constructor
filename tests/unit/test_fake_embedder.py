"""FakeEmbedder: deterministic offline RepresentationBuilder (P0.6)."""

from rag_constructor.domain.artifacts import chunk_artifact
from rag_constructor.execution import ExecutionContext
from rag_constructor.adapters.fakes import FakeEmbedder


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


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


def test_builds_dense_representation_with_vectors_per_chunk() -> None:
    chunks = [make_chunk("c1", "entropy increases"), make_chunk("c2", "ideal gas")]

    representation = FakeEmbedder(dimensions=8).build(chunks, make_ctx())

    assert representation.kind == "dense-representation/v1"
    payload = representation.payload
    assert payload["dimensions"] == 8
    assert payload["model"]["plugin"] == "fake-embedder"
    assert [item["chunk_id"] for item in payload["items"]] == ["c1", "c2"]
    assert all(len(item["vector"]) == 8 for item in payload["items"])
    assert payload["items"][0]["vector"] != payload["items"][1]["vector"]


def test_identical_text_yields_identical_vector() -> None:
    embedder = FakeEmbedder(dimensions=8)

    first = embedder.build([make_chunk("c1", "entropy increases")], make_ctx())
    second = embedder.build([make_chunk("c9", "entropy increases")], make_ctx())

    assert first.payload["items"][0]["vector"] == second.payload["items"][0]["vector"]
