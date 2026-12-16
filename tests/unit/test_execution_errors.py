"""Structured execution errors (architecture section 6)."""

from rag_constructor.execution import (
    ContractError,
    ExecutionFailure,
    InsufficientEvidence,
    NoResults,
    RemoteServiceError,
    classify_outcome,
)


def test_structured_failure_carries_category_code_and_context() -> None:
    error = RemoteServiceError(
        "Kimi API returned 503",
        code="KIMI_UNAVAILABLE",
        component="kimi_generator",
        details={"status": 503},
    )

    assert error.category == "remote_service"
    assert error.code == "KIMI_UNAVAILABLE"
    assert error.component == "kimi_generator"
    assert str(error) == "Kimi API returned 503"


def test_failure_serializes_to_structured_dict() -> None:
    error = ContractError("Evidence kind 'graph_path/v1' is not supported.", code="UNSUPPORTED_KIND")

    data = error.to_dict()

    assert data == {
        "category": "contract",
        "code": "UNSUPPORTED_KIND",
        "message": "Evidence kind 'graph_path/v1' is not supported.",
        "component": "",
        "details": {},
    }


def test_no_results_is_a_domain_outcome_not_a_technical_failure() -> None:
    outcome = NoResults("No chunks matched the filters.")

    assert not isinstance(outcome, ExecutionFailure)
    assert classify_outcome(outcome) == "no_results"
    assert outcome.to_dict()["category"] == "no_results"


def test_insufficient_evidence_is_a_domain_outcome_not_a_failure() -> None:
    outcome = InsufficientEvidence("Only one of three required sources found.")

    assert not isinstance(outcome, ExecutionFailure)
    assert classify_outcome(outcome) == "insufficient_evidence"


def test_technical_failures_classify_as_failures() -> None:
    assert classify_outcome(RemoteServiceError("db down")) == "failure"
    assert classify_outcome(ContractError("bad config")) == "failure"


def test_remote_service_error_is_never_confused_with_no_results() -> None:
    kimi_down = RemoteServiceError("Kimi API timeout", component="kimi_generator")

    assert classify_outcome(kimi_down) == "failure"
    assert classify_outcome(kimi_down) != classify_outcome(NoResults("empty"))
