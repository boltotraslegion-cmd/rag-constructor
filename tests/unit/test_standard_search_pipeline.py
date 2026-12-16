"""StandardSearchPipeline: retrieve -> optional rerank -> present (section 3.3)."""

from dataclasses import replace

import pytest

from rag_constructor.domain.artifacts import (
    Query,
    SearchResult,
    build_evidence,
    retrieval_result,
    scientific_provenance,
)
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import RemoteServiceError
from rag_constructor.runtime import StandardSearchPipeline


def make_evidence(chunk_id: str, score: float):
    return build_evidence(
        kind="text-chunk/v1",
        payload={"text": f"Text of {chunk_id}."},
        provenance=scientific_provenance(
            source_document_id="doc-1",
            source_pdf="corpus/doc-1.pdf",
            chunk_id=chunk_id,
            page_range=[1, 2],
        ),
        scores={"retrieval_score": score},
    )


class FakeRetriever:
    def __init__(self, candidates, top_k: int = 5) -> None:
        self.top_k = top_k
        self.calls: list[Query] = []
        self._candidates = candidates

    def retrieve(self, query: Query, ctx: ExecutionContext):
        self.calls.append(query)
        return retrieval_result(
            candidates=self._candidates[: self.top_k],
            retriever={"plugin": "fake-retriever", "version": "0.0.1", "params": {"top_k": self.top_k}},
            index_id="main",
            query_hash=query.query_hash,
        )


class FakePresenter:
    def present(self, query: Query, retrieval, ctx: ExecutionContext) -> dict:
        return {
            "results": [
                {"chunk_id": c.provenance["chunk_id"], "text": c.payload["text"]}
                for c in retrieval.candidates
            ],
            "presentation": {"grouping": "flat"},
        }


def make_context() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_pipeline(retriever, reranker=None) -> StandardSearchPipeline:
    return StandardSearchPipeline(
        name="search",
        version="0.1.0",
        retriever=retriever,
        reranker=reranker,
        presenter=FakePresenter(),
    )


def test_run_returns_search_result_with_pipeline_identity_and_provenance() -> None:
    pipeline = make_pipeline(FakeRetriever([make_evidence("chunk-1", 0.9)]))

    result = pipeline.run(Query(text="entropy of mixing"), make_context())

    assert isinstance(result, SearchResult)
    assert result.pipeline == {
        "plugin": "standard-search-pipeline",
        "version": "0.1.0",
        "name": "search",
    }
    assert result.results[0]["chunk_id"] == "chunk-1"
    assert result.provenance["index_id"] == "main"


class BoostingReranker:
    """Adds a rerank score and reorders by it; retrieval scores must survive."""

    def rerank(self, query: Query, candidates, ctx: ExecutionContext) -> list:
        reranked = []
        for rank, candidate in enumerate(reversed(candidates), start=1):
            reranked.append(
                replace(
                    candidate,
                    scores={**candidate.scores, "rerank_score": 1.0 / rank, "rerank_rank": rank},
                )
            )
        return reranked


class RecordingPresenter(FakePresenter):
    def __init__(self) -> None:
        self.seen_candidates = None

    def present(self, query, retrieval, ctx):
        self.seen_candidates = retrieval.candidates
        return super().present(query, retrieval, ctx)


def test_reranker_reorders_and_preserves_retrieval_scores() -> None:
    candidates = [make_evidence("chunk-1", 0.9), make_evidence("chunk-2", 0.8)]
    presenter = RecordingPresenter()
    pipeline = StandardSearchPipeline(
        name="search",
        version="0.1.0",
        retriever=FakeRetriever(candidates),
        reranker=BoostingReranker(),
        presenter=presenter,
    )

    result = pipeline.run(Query(text="entropy of mixing"), make_context())

    reranked = presenter.seen_candidates
    assert [c.provenance["chunk_id"] for c in reranked] == ["chunk-2", "chunk-1"]
    assert reranked[0].scores["retrieval_score"] == 0.8
    assert reranked[0].scores["rerank_rank"] == 1
    assert result.results[0]["chunk_id"] == "chunk-2"


def span_names(ctx: ExecutionContext) -> list[str]:
    return [e.name for e in ctx.tracer.events if e.kind == "span_start"]


def test_disabled_reranker_leaves_no_rerank_stage_in_trace() -> None:
    ctx = make_context()

    make_pipeline(FakeRetriever([make_evidence("chunk-1", 0.9)])).run(
        Query(text="entropy of mixing"), ctx
    )

    assert "search.rerank" not in span_names(ctx)


def test_enabled_reranker_is_traced_as_stage() -> None:
    ctx = make_context()
    pipeline = StandardSearchPipeline(
        name="search",
        version="0.1.0",
        retriever=FakeRetriever([make_evidence("chunk-1", 0.9)]),
        reranker=BoostingReranker(),
        presenter=FakePresenter(),
    )

    pipeline.run(Query(text="entropy of mixing"), ctx)

    assert "search.rerank" in span_names(ctx)


def test_empty_retrieval_is_correct_empty_result_not_failure() -> None:
    ctx = make_context()

    result = make_pipeline(FakeRetriever([])).run(Query(text="unknown topic"), ctx)

    assert result.results == []
    assert [
        d.code for d in ctx.diagnostics if str(d.severity) == "info"
    ] == ["no_results"]


class FailingRetriever:
    def retrieve(self, query: Query, ctx: ExecutionContext):
        raise RemoteServiceError("backend unavailable", component="fake-retriever")


def test_retriever_technical_failure_propagates() -> None:
    pipeline = make_pipeline(FailingRetriever())

    with pytest.raises(RemoteServiceError):
        pipeline.run(Query(text="entropy of mixing"), make_context())
