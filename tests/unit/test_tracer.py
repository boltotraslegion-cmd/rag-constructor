"""Nested spans and events (architecture section 6)."""

import pytest

from rag_constructor.execution import ContractError, Tracer


def test_nested_spans_record_parent_child_structure() -> None:
    tracer = Tracer(run_id="run-1")

    with tracer.start_span("retrieve") as outer:
        with tracer.start_span("embed_query") as inner:
            pass

    assert outer.parent_span_id is None
    assert inner.parent_span_id == outer.span_id
    assert outer.span_id != inner.span_id


def test_event_envelope_carries_run_span_name_and_namespaced_payload() -> None:
    tracer = Tracer(run_id="run-1")

    with tracer.start_span("retrieve") as span:
        event = tracer.emit("model_called", payload={"ollama/model": "qwen3-embedding:4b"})

    data = event.to_dict()
    assert data["run_id"] == "run-1"
    assert data["span_id"] == span.span_id
    assert data["name"] == "model_called"
    assert data["kind"] == "event"
    assert data["payload"] == {"ollama/model": "qwen3-embedding:4b"}
    assert data["timestamp"]
    assert data["event_id"]


def test_payload_keys_must_be_namespaced() -> None:
    tracer = Tracer(run_id="run-1")

    with pytest.raises(ContractError, match="namespaced"):
        tracer.emit("bad_event", payload={"model": "qwen3-embedding:4b"})


def test_namespaced_keys_with_dots_and_dashes_are_accepted() -> None:
    tracer = Tracer(run_id="run-1")

    event = tracer.emit("ok", payload={"qdrant.local/point_count": 42, "kimi-k2/usage.total": 7})

    assert event.payload["qdrant.local/point_count"] == 42


def test_failing_span_ends_with_error_status_and_reraises() -> None:
    tracer = Tracer(run_id="run-1")

    with pytest.raises(ValueError), tracer.start_span("retrieve"):
        raise ValueError("boom")

    span_end = [e for e in tracer.events if e.kind == "span_end"][-1]
    assert span_end.payload["core/status"] == "error"


def test_event_outside_any_span_has_no_span_id() -> None:
    tracer = Tracer(run_id="run-1")

    event = tracer.emit("run_started")

    assert event.span_id is None
