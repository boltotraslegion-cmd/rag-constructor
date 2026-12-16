"""Nested spans and structured events (architecture section 6).

Plugins may create nested spans without exposing a mandatory internal
graph to the core: the tracer tracks the current span through a context
variable and links parents automatically. Every event has a standard
envelope; extension payloads must use namespaced keys ('namespace/field').
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_constructor.execution.errors import ContractError
from rag_constructor.secrets import is_inline_secret

NAMESPACED_KEY = re.compile(r"^[a-z][a-z0-9.-]*/[a-z0-9_.-]+$")


@dataclass(frozen=True)
class Event:
    event_id: str
    run_id: str
    span_id: str | None
    name: str
    kind: str
    timestamp: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "run_id": self.run_id,
            "span_id": self.span_id,
            "name": self.name,
            "kind": self.kind,
            "timestamp": self.timestamp,
            "payload": self.payload,
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _find_inline_secret(value: Any) -> str | None:
    if isinstance(value, dict):
        for key, item in value.items():
            if is_inline_secret(str(key), item):
                return str(key)
            found = _find_inline_secret(item)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_inline_secret(item)
            if found is not None:
                return found
    return None


class Span:
    def __init__(self, tracer: Tracer, name: str, span_id: str, parent_span_id: str | None) -> None:
        self._tracer = tracer
        self.name = name
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.status = "ok"
        self._started = time.monotonic()
        self._token: object = None

    def __enter__(self) -> Span:
        self._tracer._push_span(self)
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if exc is not None:
            self.status = "error"
        self._tracer._pop_span(self, time.monotonic() - self._started)
        return False


class Tracer:
    def __init__(self, run_id: str, id_factory: Callable[[], str] | None = None) -> None:
        self.run_id = run_id
        self._id_factory = id_factory or (lambda: uuid.uuid4().hex)
        self._events: list[Event] = []
        self._current: ContextVar[Span | None] = ContextVar("current_span", default=None)

    @property
    def events(self) -> list[Event]:
        return list(self._events)

    def dump_jsonl(self, path: str | Path) -> None:
        """Write events to runs/<run-id>/events.jsonl in recorded order."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(e.to_dict(), ensure_ascii=False) for e in self._events]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def start_span(self, name: str) -> Span:
        parent = self._current.get()
        return Span(
            tracer=self,
            name=name,
            span_id=self._id_factory(),
            parent_span_id=parent.span_id if parent else None,
        )

    def emit(self, name: str, payload: dict[str, Any] | None = None, *, kind: str = "event") -> Event:
        payload = dict(payload) if payload else {}
        for key in payload:
            if not NAMESPACED_KEY.match(key):
                msg = (
                    f"Event payload key '{key}' must be namespaced, "
                    "e.g. 'qdrant.local/point_count'."
                )
                raise ContractError(msg, code="EVENT_PAYLOAD_NOT_NAMESPACED")
        secret_key = _find_inline_secret(payload)
        if secret_key is not None:
            msg = (
                f"Event payload key '{secret_key}' holds an inline secret value. "
                "Secrets are forbidden in traces; use an '_env' reference."
            )
            raise ContractError(msg, code="SECRET_IN_EVENT")
        current = self._current.get()
        event = Event(
            event_id=self._id_factory(),
            run_id=self.run_id,
            span_id=current.span_id if current else None,
            name=name,
            kind=kind,
            timestamp=_utc_now(),
            payload=payload,
        )
        self._events.append(event)
        return event

    def _push_span(self, span: Span) -> None:
        span._token = self._current.set(span)
        self.emit(span.name, kind="span_start")

    def _pop_span(self, span: Span, duration_seconds: float) -> None:
        self._current.reset(span._token)
        self.emit(
            span.name,
            kind="span_end",
            payload={
                "core/status": span.status,
                "core/duration_ms": round(duration_seconds * 1000, 3),
            },
        )
