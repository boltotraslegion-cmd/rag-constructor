"""Standard SearchPipeline (architecture section 3.3).

Query -> Retriever -> optional Reranker -> Search Selection/Presentation
-> SearchResult.

The pipeline owns orchestration, stage tracing and domain-outcome
reporting; components own their strategies. With no reranker configured
the rerank stage is skipped entirely and original retrieval scores are
preserved.
"""

from __future__ import annotations

from dataclasses import replace

from rag_constructor.contracts.components import Reranker, Retriever, SearchPresenter
from rag_constructor.domain.artifacts import Query, SearchResult
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import NoResults

PLUGIN = "standard-search-pipeline"


class StandardSearchPipeline:
    def __init__(
        self,
        *,
        name: str,
        version: str,
        retriever: Retriever,
        presenter: SearchPresenter,
        reranker: Reranker | None = None,
    ) -> None:
        self._identity = {"plugin": PLUGIN, "version": version, "name": name}
        self._retriever = retriever
        self._reranker = reranker
        self._presenter = presenter

    def run(self, query: Query, ctx: ExecutionContext) -> SearchResult:
        name = self._identity["name"]
        with ctx.tracer.start_span(f"{name}.retrieve"):
            retrieval = self._retriever.retrieve(query, ctx)

        reranker_applied = self._reranker is not None
        if self._reranker is not None:
            with ctx.tracer.start_span(f"{name}.rerank"):
                candidates = self._reranker.rerank(query, retrieval.candidates, ctx)
            retrieval = replace(retrieval, candidates=candidates)

        if not retrieval.candidates:
            diagnostic = ctx.report_error(
                NoResults("Search returned no candidates.", component=name)
            )
            retrieval.diagnostics.append(diagnostic.to_dict())

        with ctx.tracer.start_span(f"{name}.present"):
            presented = self._presenter.present(query, retrieval, ctx)

        return SearchResult(
            results=presented["results"],
            presentation=presented["presentation"],
            pipeline=self._identity,
            provenance={
                "index_id": retrieval.index_id,
                "query_hash": retrieval.query_hash,
                "retriever": retrieval.retriever,
                "reranker_applied": reranker_applied,
            },
        )
