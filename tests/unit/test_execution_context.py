"""ExecutionContext: cancellation, deadline, budgets, network policy (section 6)."""

import pytest

from rag_constructor.execution import (
    BudgetExceeded,
    Cancelled,
    ContractError,
    ExecutionContext,
    TimeoutExceeded,
)


def make_context(**kwargs) -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1", **kwargs)


def test_context_exposes_run_build_and_tracer() -> None:
    ctx = make_context()

    assert ctx.run_id == "run-1"
    assert ctx.build_id == "build-1"
    assert ctx.tracer.run_id == "run-1"


def test_check_cancelled_passes_before_cancellation() -> None:
    ctx = make_context()

    ctx.check_cancelled()


def test_cancel_makes_check_cancelled_raise_cancelled() -> None:
    ctx = make_context()

    ctx.cancel(reason="user abort")

    with pytest.raises(Cancelled, match="user abort"):
        ctx.check_cancelled()


def test_check_deadline_passes_before_deadline() -> None:
    clock = lambda: 1000.0  # noqa: E731
    ctx = make_context(deadline=1010.0, clock=clock)

    ctx.check_deadline()
    assert ctx.time_remaining() == pytest.approx(10.0)


def test_check_deadline_raises_timeout_exceeded_after_deadline() -> None:
    clock = lambda: 1011.0  # noqa: E731
    ctx = make_context(deadline=1010.0, clock=clock)

    with pytest.raises(TimeoutExceeded):
        ctx.check_deadline()


def test_budget_consumption_within_limit_passes() -> None:
    ctx = make_context(budgets={"tokens": 100})

    ctx.consume_budget("tokens", 60)
    ctx.consume_budget("tokens", 40)


def test_budget_overrun_raises_budget_exceeded() -> None:
    ctx = make_context(budgets={"tokens": 100})

    ctx.consume_budget("tokens", 60)

    with pytest.raises(BudgetExceeded):
        ctx.consume_budget("tokens", 41)


def test_undeclared_budget_is_unlimited() -> None:
    ctx = make_context(budgets={"tokens": 100})

    ctx.consume_budget("requests", 10**6)


def test_network_policy_denies_hosts_not_in_allowlist() -> None:
    ctx = make_context(network_policy={"allowed_hosts": ("api.kimi.dev",)})

    ctx.check_network("api.kimi.dev")

    with pytest.raises(ContractError, match="network"):
        ctx.check_network("evil.example.com")


def test_network_disabled_denies_everything() -> None:
    ctx = make_context(network_policy={"allow_network": False})

    with pytest.raises(ContractError):
        ctx.check_network("api.kimi.dev")


def test_declared_secret_reference_resolves_to_env_name_only() -> None:
    ctx = make_context(secret_references={"kimi_api_key": "KIMI_API_KEY"})

    assert ctx.secret_env("kimi_api_key") == "KIMI_API_KEY"


def test_undeclared_secret_reference_is_a_contract_error() -> None:
    ctx = make_context(secret_references={"kimi_api_key": "KIMI_API_KEY"})

    with pytest.raises(ContractError, match="undeclared"):
        ctx.secret_env("openai_api_key")
