"""Standard IndexBuilder (architecture section 3.2).

Source -> Parser -> Normalizer -> Chunker -> RepresentationBuilder
-> IndexWriter -> IndexArtifact.

Each stage is replaceable by configuration; the builder only orchestrates
the canonical chain, traces stages and checks cooperative cancellation
between documents. The artifact kind produced by the index writer must
match the declared index kind — a mismatch is a contract conflict, not a
runtime surprise.
"""

from __future__ import annotations

from rag_constructor.contracts.components import (
    Chunker,
    DocumentParser,
    DocumentSource,
    IndexWriter,
    Normalizer,
    RepresentationBuilder,
)
from rag_constructor.domain.artifacts import Artifact
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import ContractError

PLUGIN = "standard-index-builder"


class StandardIndexBuilder:
    def __init__(
        self,
        *,
        source: DocumentSource,
        parser: DocumentParser,
        normalizer: Normalizer,
        chunker: Chunker,
        representation: RepresentationBuilder,
        backend: IndexWriter,
        index_kind: str = "dense-vector-index/v1",
    ) -> None:
        self._source = source
        self._parser = parser
        self._normalizer = normalizer
        self._chunker = chunker
        self._representation = representation
        self._backend = backend
        self._index_kind = index_kind

    def build(self, ctx: ExecutionContext) -> Artifact:
        chunks: list[Artifact] = []
        for source in self._source.iter_documents(ctx):
            ctx.check_cancelled()
            with ctx.tracer.start_span("index.parse"):
                parsed = self._parser.parse(source, ctx)
            with ctx.tracer.start_span("index.normalize"):
                normalized = self._normalizer.normalize(parsed, ctx)
            with ctx.tracer.start_span("index.chunk"):
                chunks.extend(self._chunker.chunk(normalized, ctx))

        with ctx.tracer.start_span("index.represent"):
            representation = self._representation.build(chunks, ctx)
        with ctx.tracer.start_span("index.write"):
            index = self._backend.write(representation, ctx)

        if index.kind != self._index_kind:
            msg = (
                f"Index writer produced artifact kind '{index.kind}', "
                f"but the index is declared as '{self._index_kind}'."
            )
            raise ContractError(msg, code="INDEX_KIND_CONFLICT")
        return index
