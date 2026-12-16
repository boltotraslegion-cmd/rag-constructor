"""Silent fallbacks are forbidden: every declared fallback lands in the trace."""

import pytest

from rag_constructor.execution import (
    ExecutionContext,
    RemoteServiceError,
    ResourceUnavailable,
)


def make_context() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def fallback_events(ctx: ExecutionContext):
    return [e for e in ctx.tracer.events if e.kind == "fallback"]


def test_successful_operation_skips_fallback() -> None:
    ctx = make_context()

    result = ctx.fallback(
        "rerank",
        reason="reranker failed",
        operation=lambda: ["reranked"],
        fallback=lambda: ["original"],
    )

    assert result == ["reranked"]
    assert fallback_events(ctx) == []


def test_failed_operation_uses_fallback_and_traces_it() -> None:
    ctx = make_context()

    def broken() -> list[str]:
        raise RemoteServiceError("reranker service down", component="bge_reranker")

    result = ctx.fallback(
        "rerank",
        reason="reranker unavailable, using retrieval order",
        operation=broken,
        fallback=lambda: ["original"],
    )

    assert result == ["original"]
    events = fallback_events(ctx)
    assert len(events) == 1
    payload = events[0].payload
    assert payload["core/fallback"] == "rerank"
    assert payload["core/reason"] == "reranker unavailable, using retrieval order"
    assert payload["core/error_category"] == "remote_service"
    assert payload["core/component"] == "bge_reranker"


def test_unlisted_failure_type_propagates_without_fallback() -> None:
    ctx = make_context()

    def broken() -> list[str]:
        raise ResourceUnavailable("qdrant not running")

    with pytest.raises(ResourceUnavailable):
        ctx.fallback(
            "rerank",
            reason="only remote errors fall back",
            operation=broken,
            fallback=lambda: ["original"],
            catches=(RemoteServiceError,),
        )

    assert fallback_events(ctx) == []
