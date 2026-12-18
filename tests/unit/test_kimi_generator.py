"""KimiChatGenerator: OpenAI-compatible Kimi API adapter (P0.6).

Offline tests inject the transport; the real API is only touched in
integration runs. API errors are technical failures — never masked as
missing evidence (acceptance scenario 11).
"""

import pytest

from rag_constructor.adapters.kimi import KimiChatGenerator
from rag_constructor.adapters.ollama import TransportError
from rag_constructor.domain.artifacts import built_context
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import (
    ContractError,
    RemoteServiceError,
    ResourceUnavailable,
)


def make_ctx(**kwargs) -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1", **kwargs)


def make_context():
    return built_context(
        text="[1] Entropy of mixing is positive.\n(evidence: ev-1)\n\n[2] Gases mix.\n(evidence: ev-2)",
        evidence_ids=["ev-1", "ev-2"],
        selection_policy={
            "citation_style": "evidence-ids",
            "citations": [
                {"n": 1, "evidence_id": "ev-1"},
                {"n": 2, "evidence_id": "ev-2"},
            ],
        },
    )


def make_transport(calls: list, answer: str = "Entropy is positive [1]."):
    def transport(url: str, payload: dict, headers: dict) -> dict:
        calls.append({"url": url, "payload": payload, "headers": headers})
        return {
            "choices": [{"message": {"content": answer}}],
            "usage": {"total_tokens": 17},
        }
    return transport


@pytest.fixture
def api_key(monkeypatch) -> None:
    monkeypatch.setenv("KIMI_API_KEY", "sk-test-key")


def test_generates_answer_with_citations_mapped_to_evidence(api_key) -> None:
    calls: list = []
    generator = KimiChatGenerator(transport=make_transport(calls))

    result = generator.generate(make_context(), make_ctx())

    assert result.text == "Entropy is positive [1]."
    assert result.model["plugin"] == "kimi-chat-generator"
    assert result.model["name"] == "kimi-k2.6"
    assert result.usage == {"total_tokens": 17}
    assert result.citations == [{"evidence_id": "ev-1"}]
    request = calls[0]
    assert request["url"] == "https://api.moonshot.cn/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer sk-test-key"
    assert request["payload"]["model"] == "kimi-k2.6"
    assert "Entropy of mixing is positive." in str(request["payload"]["messages"])


def test_missing_api_key_is_resource_unavailable(monkeypatch) -> None:
    monkeypatch.delenv("KIMI_API_KEY", raising=False)
    generator = KimiChatGenerator(transport=make_transport([]))

    with pytest.raises(ResourceUnavailable) as excinfo:
        generator.generate(make_context(), make_ctx())

    assert excinfo.value.code == "KIMI_KEY_MISSING"


def test_http_error_is_remote_service_error_not_no_evidence(api_key) -> None:
    def failing_transport(url, payload, headers):
        raise TransportError(status=503, message="service unavailable")

    generator = KimiChatGenerator(transport=failing_transport)

    with pytest.raises(RemoteServiceError):
        generator.generate(make_context(), make_ctx())


def test_connection_failure_is_resource_unavailable(api_key) -> None:
    def failing_transport(url, payload, headers):
        raise OSError("connection refused")

    generator = KimiChatGenerator(transport=failing_transport)

    with pytest.raises(ResourceUnavailable):
        generator.generate(make_context(), make_ctx())


def test_network_policy_denies_unlisted_host(api_key) -> None:
    generator = KimiChatGenerator(transport=make_transport([]))
    ctx = make_ctx(network_policy={"allow_network": False})

    with pytest.raises(ContractError):
        generator.generate(make_context(), ctx)


def test_unknown_citation_numbers_are_dropped(api_key) -> None:
    generator = KimiChatGenerator(transport=make_transport([], answer="Claims [1] and [9]."))

    result = generator.generate(make_context(), make_ctx())

    assert result.citations == [{"evidence_id": "ev-1"}]
