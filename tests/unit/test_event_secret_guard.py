"""Secrets are forbidden in traces (architecture sections 4.4 and 6)."""

import pytest

from rag_constructor.execution import ContractError, Tracer


def test_inline_secret_in_event_payload_is_refused() -> None:
    tracer = Tracer(run_id="run-1")

    with pytest.raises(ContractError, match="secret"):
        tracer.emit("model_called", payload={"kimi/api_key": "sk-super-secret-value"})


def test_refused_event_is_never_recorded_and_value_never_leaks() -> None:
    tracer = Tracer(run_id="run-1")

    with pytest.raises(ContractError):
        tracer.emit("model_called", payload={"kimi/api_key": "sk-super-secret-value"})

    recorded = [e.to_dict() for e in tracer.events]
    assert "sk-super-secret-value" not in str(recorded)


def test_secret_like_keys_are_caught_at_any_depth() -> None:
    tracer = Tracer(run_id="run-1")

    with pytest.raises(ContractError):
        tracer.emit("backend_call", payload={"qdrant/auth": {"password": "hunter2"}})


def test_env_reference_is_allowed_in_event_payload() -> None:
    tracer = Tracer(run_id="run-1")

    event = tracer.emit("model_called", payload={"kimi/api_key_env": "KIMI_API_KEY"})

    assert event.payload["kimi/api_key_env"] == "KIMI_API_KEY"
