"""Events dump to runs/<run-id>/events.jsonl (architecture section 8)."""

import json

from rag_constructor.execution import ExecutionContext, NoResults


def test_tracer_dumps_events_as_jsonl_in_recorded_order(tmp_path) -> None:
    ctx = ExecutionContext(run_id="run-1", build_id="build-1")
    with ctx.tracer.start_span("retrieve"):
        ctx.tracer.emit("qdrant_query", payload={"qdrant.local/top_k": 5})
    ctx.report_error(NoResults("Nothing matched.", component="retriever"))

    path = tmp_path / "runs" / "run-1" / "events.jsonl"
    ctx.tracer.dump_jsonl(path)

    lines = path.read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    assert [e["kind"] for e in events] == ["span_start", "event", "span_end", "outcome"]
    assert all(e["run_id"] == "run-1" for e in events)


def test_dump_jsonl_creates_parent_directories(tmp_path) -> None:
    ctx = ExecutionContext(run_id="run-1", build_id="build-1")
    ctx.tracer.emit("run_started")

    path = tmp_path / "deep" / "nested" / "events.jsonl"
    ctx.tracer.dump_jsonl(path)

    assert path.is_file()
