"""Structured error reporting: failures vs domain outcomes (section 6).

Acceptance scenario 11: a Kimi/DB error must never be presented as an
absence of evidence.
"""

from rag_constructor.execution import (
    ExecutionContext,
    NoResults,
    RemoteServiceError,
)


def make_context() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def test_technical_failure_is_reported_as_error_diagnostic() -> None:
    ctx = make_context()
    failure = RemoteServiceError("Kimi API returned 503", code="KIMI_UNAVAILABLE", component="kimi_generator")

    diagnostic = ctx.report_error(failure)

    assert diagnostic.severity == "error"
    assert diagnostic.code == "KIMI_UNAVAILABLE"
    assert diagnostic in ctx.diagnostics


def test_no_results_is_reported_as_info_not_error() -> None:
    ctx = make_context()

    diagnostic = ctx.report_error(NoResults("No chunks matched.", component="query_retriever"))

    assert diagnostic.severity == "info"
    assert diagnostic.code == "no_results"


def test_remote_service_error_is_not_reported_as_no_results() -> None:
    ctx = make_context()
    kimi_down = RemoteServiceError("connection reset", component="kimi_generator")

    diagnostic = ctx.report_error(kimi_down)

    assert diagnostic.code != "no_results"
    assert diagnostic.severity == "error"


def test_reported_failure_is_traced_with_category() -> None:
    ctx = make_context()

    ctx.report_error(RemoteServiceError("db down", component="vector_backend"))

    error_events = [e for e in ctx.tracer.events if e.kind == "error"]
    assert len(error_events) == 1
    assert error_events[0].payload["core/error_category"] == "remote_service"
    assert error_events[0].payload["core/component"] == "vector_backend"


def test_unexpected_exception_is_reported_as_generic_failure() -> None:
    ctx = make_context()

    diagnostic = ctx.report_error(ValueError("boom"))

    assert diagnostic.severity == "error"
    assert diagnostic.code == "UNEXPECTED_ERROR"
