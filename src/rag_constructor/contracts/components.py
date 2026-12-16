"""Base component contracts (architecture section 3.5).

Structural protocols: plugins satisfy them without importing the core's
base classes. The ExecutionContext carries non-functional facets and is
always separate from the functional inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol

from rag_constructor.domain.artifacts import (
    Artifact,
    BuiltContext,
    Evidence,
    GenerationResult,
    Query,
    RetrievalResult,
)
from rag_constructor.execution.context import ExecutionContext


class DocumentSource(Protocol):
    """Supplies documents and their source identifiers."""

    def iter_documents(self, ctx: ExecutionContext) -> Iterable[Artifact]: ...


class DocumentParser(Protocol):
    """Converts a source document into a parsed-document artifact."""

    def parse(self, source: Artifact, ctx: ExecutionContext) -> Artifact: ...


class Normalizer(Protocol):
    """Normalizes document structure and metadata."""

    def normalize(self, parsed: Artifact, ctx: ExecutionContext) -> Artifact: ...


class Chunker(Protocol):
    """Creates chunk artifacts from a normalized document."""

    def chunk(self, document: Artifact, ctx: ExecutionContext) -> Iterable[Artifact]: ...


class RepresentationBuilder(Protocol):
    """Creates embeddings or other representations for chunks."""

    def build(self, chunks: Sequence[Artifact], ctx: ExecutionContext) -> Artifact: ...


class IndexWriter(Protocol):
    """Materializes the search structure and returns the index artifact."""

    def write(self, representation: Artifact, ctx: ExecutionContext) -> Artifact: ...


class Retriever(Protocol):
    """Returns retrieval candidates for a query."""

    def retrieve(self, query: Query, ctx: ExecutionContext) -> RetrievalResult: ...


class Reranker(Protocol):
    """Re-scores and/or reorders candidates.

    Rerank scores are added to the evidence scores; the original retrieval
    scores must be preserved.
    """

    def rerank(
        self, query: Query, candidates: Sequence[Evidence], ctx: ExecutionContext
    ) -> list[Evidence]: ...


class ContextBuilder(Protocol):
    """Selects and formats evidence for generation."""

    def build(
        self, query: Query, retrieval: RetrievalResult, ctx: ExecutionContext
    ) -> BuiltContext: ...


class Generator(Protocol):
    """Generates an answer from a built context."""

    def generate(self, context: BuiltContext, ctx: ExecutionContext) -> GenerationResult: ...


class SearchPresenter(Protocol):
    """Builds the user-facing search presentation.

    Returns a mapping with 'results' (grouped, user-facing entries) and
    'presentation' (the grouping/presentation policy applied).
    """

    def present(
        self, query: Query, retrieval: RetrievalResult, ctx: ExecutionContext
    ) -> dict: ...
