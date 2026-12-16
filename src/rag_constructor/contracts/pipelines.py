"""Large runtime boundary contracts (architecture section 3.1).

The runtime depends only on these boundaries; canonical RAG stages live
inside the standard implementations, not in the core.
"""

from __future__ import annotations

from typing import Protocol

from rag_constructor.domain.artifacts import (
    Answer,
    Artifact,
    Query,
    SearchResult,
)
from rag_constructor.execution.context import ExecutionContext


class IndexBuilder(Protocol):
    """Builds the knowledge base; hides the indexing strategy."""

    def build(self, ctx: ExecutionContext) -> Artifact: ...


class SearchPipeline(Protocol):
    """Searches articles and fragments for a user query."""

    def run(self, query: Query, ctx: ExecutionContext) -> SearchResult: ...


class QueryPipeline(Protocol):
    """Answers a user query with evidence."""

    def run(self, query: Query, ctx: ExecutionContext) -> Answer: ...
