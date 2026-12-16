"""StandardIndexBuilder: Source -> Parser -> Normalizer -> Chunker
-> RepresentationBuilder -> IndexWriter (section 3.2)."""

import pytest

from rag_constructor.domain.artifacts import (
    build_artifact,
    chunk_artifact,
    parsed_document_artifact,
    source_document,
)
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import Cancelled, ContractError
from rag_constructor.runtime import StandardIndexBuilder


class FakeSource:
    def __init__(self, documents) -> None:
        self._documents = documents

    def iter_documents(self, ctx: ExecutionContext):
        return iter(self._documents)


class FakeParser:
    def parse(self, source, ctx: ExecutionContext):
        return parsed_document_artifact(
            source_artifact_id=source.artifact_id,
            parser={"plugin": "fake-parser", "version": "0.0.1", "params": {}},
            content={"sections": [{"title": "Intro", "text": "Body."}]},
            provenance={"uri": source.payload["uri"]},
        )


class FakeNormalizer:
    def normalize(self, parsed, ctx: ExecutionContext):
        return build_artifact(
            kind="normalized-document/v1",
            schema_version="1.0",
            payload={"parsed_artifact_id": parsed.artifact_id, "metadata": {}},
        )


class FakeChunker:
    def chunk(self, document, ctx: ExecutionContext):
        yield chunk_artifact(
            document_id=document.artifact_id,
            chunk_id=f"{document.artifact_id[:8]}-0",
            content="Body.",
            section_path=["Intro"],
            page_range=[1, 1],
            source_span={"start": 0, "end": 5},
            chunker_fingerprint="fake-chunker@0.0.1",
        )


class FakeRepresentation:
    def build(self, chunks, ctx: ExecutionContext):
        return build_artifact(
            kind="dense-representation/v1",
            schema_version="1.0",
            payload={"chunk_count": len(chunks), "dimensions": 4},
        )


class FakeWriter:
    def __init__(self, kind: str = "dense-vector-index/v1") -> None:
        self._kind = kind
        self.written_representation = None

    def write(self, representation, ctx: ExecutionContext):
        self.written_representation = representation
        return build_artifact(
            kind=self._kind,
            schema_version="1.0",
            payload={"backend": {"plugin": "fake-backend"}, "index_id": "main"},
        )


def make_documents(count: int = 2):
    return [
        source_document(
            source_id=f"doc-{i}",
            uri=f"corpus/doc-{i}.pdf",
            content_hash=f"hash-{i}",
        )
        for i in range(count)
    ]


def make_builder(**overrides) -> StandardIndexBuilder:
    stages = {
        "source": FakeSource(make_documents()),
        "parser": FakeParser(),
        "normalizer": FakeNormalizer(),
        "chunker": FakeChunker(),
        "representation": FakeRepresentation(),
        "backend": FakeWriter(),
    }
    stages.update(overrides)
    return StandardIndexBuilder(**stages)


def make_context() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def test_build_runs_full_chain_and_returns_index_artifact() -> None:
    writer = FakeWriter()
    builder = make_builder(backend=writer)

    index = builder.build(make_context())

    assert index.kind == "dense-vector-index/v1"
    assert writer.written_representation.payload["chunk_count"] == 2


def test_writer_kind_conflict_is_contract_error() -> None:
    builder = make_builder(backend=FakeWriter(kind="sparse-index/v1"))

    with pytest.raises(ContractError, match="INDEX_KIND_CONFLICT|kind"):
        builder.build(make_context())


def test_stages_are_traced_as_spans() -> None:
    ctx = make_context()

    make_builder().build(ctx)

    spans = [e.name for e in ctx.tracer.events if e.kind == "span_start"]
    for stage in ("index.parse", "index.normalize", "index.chunk", "index.represent", "index.write"):
        assert stage in spans


def test_cancellation_stops_build_between_documents() -> None:
    class CancellingParser(FakeParser):
        def parse(self, source, ctx: ExecutionContext):
            ctx.cancel(reason="operator stop")
            return super().parse(source, ctx)

    builder = make_builder(parser=CancellingParser())

    with pytest.raises(Cancelled):
        builder.build(make_context())