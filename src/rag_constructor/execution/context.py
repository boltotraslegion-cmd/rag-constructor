"""ExecutionContext: non-functional execution facets (architecture section 6).

The context is separate from functional pipeline inputs. It carries run/build
identity, the tracer, cooperative cancellation and deadline, declared network
policy and resource budgets, secret references (never values), the artifact
store and a structured error reporter.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.execution.errors import (
    BudgetExceeded,
    Cancelled,
    ContractError,
    DomainOutcome,
    ExecutionFailure,
    TimeoutExceeded,
)
from rag_constructor.execution.tracer import Tracer


def _error_payload(error: BaseException) -> dict[str, Any]:
    if isinstance(error, (DomainOutcome, ExecutionFailure)):
        return {
            "core/error_category": str(error.category),
            "core/component": error.component,
        }
    return {"core/error_category": "unexpected", "core/component": ""}


@dataclass(frozen=True)
class NetworkPolicy:
    """Declared network policy; tested, but not a sandbox."""

    allow_network: bool = True
    allowed_hosts: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NetworkPolicy:
        return cls(
            allow_network=bool(data.get("allow_network", True)),
            allowed_hosts=tuple(data.get("allowed_hosts", ())),
        )

    def check(self, host: str) -> None:
        if not self.allow_network:
            msg = f"Network access is disabled for this run; host '{host}' denied."
            raise ContractError(msg, code="NETWORK_DISABLED")
        if self.allowed_hosts and host not in self.allowed_hosts:
            msg = f"Host '{host}' is not in the declared network allowlist."
            raise ContractError(msg, code="NETWORK_HOST_DENIED")


class ExecutionContext:
    def __init__(
        self,
        run_id: str,
        build_id: str,
        *,
        tracer: Tracer | None = None,
        deadline: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        budgets: Mapping[str, int] | None = None,
        network_policy: Mapping[str, Any] | NetworkPolicy | None = None,
        secret_references: Mapping[str, str] | None = None,
        artifact_store: Any = None,
    ) -> None:
        self.run_id = run_id
        self.build_id = build_id
        self.tracer = tracer or Tracer(run_id=run_id)
        self.deadline = deadline
        self._clock = clock
        self._budget_limits = dict(budgets) if budgets else {}
        self._budget_consumed = dict.fromkeys(self._budget_limits, 0)
        if network_policy is None:
            self.network_policy = NetworkPolicy()
        elif isinstance(network_policy, NetworkPolicy):
            self.network_policy = network_policy
        else:
            self.network_policy = NetworkPolicy.from_dict(network_policy)
        self._secret_references = dict(secret_references) if secret_references else {}
        self.artifact_store = artifact_store
        self._cancel_reason: str | None = None
        self.diagnostics: list[Diagnostic] = []

    @property
    def cancelled(self) -> bool:
        return self._cancel_reason is not None

    def cancel(self, reason: str = "cancelled") -> None:
        self._cancel_reason = reason

    def check_cancelled(self) -> None:
        if self._cancel_reason is not None:
            raise Cancelled(
                self._cancel_reason,
                code="RUN_CANCELLED",
                component=self.run_id,
            )

    def time_remaining(self) -> float | None:
        if self.deadline is None:
            return None
        return self.deadline - self._clock()

    def check_deadline(self) -> None:
        remaining = self.time_remaining()
        if remaining is not None and remaining <= 0:
            raise TimeoutExceeded(
                "Execution deadline exceeded.",
                code="DEADLINE_EXCEEDED",
                component=self.run_id,
            )

    def consume_budget(self, name: str, amount: int = 1) -> None:
        if name not in self._budget_limits:
            return
        consumed = self._budget_consumed[name] + amount
        if consumed > self._budget_limits[name]:
            raise BudgetExceeded(
                f"Budget '{name}' exceeded: {consumed} > {self._budget_limits[name]}.",
                code="BUDGET_EXCEEDED",
                details={"budget": name, "limit": self._budget_limits[name]},
            )
        self._budget_consumed[name] = consumed

    def check_network(self, host: str) -> None:
        self.network_policy.check(host)

    def secret_env(self, reference: str) -> str:
        """Resolve a declared secret reference to its environment variable name."""
        if reference not in self._secret_references:
            msg = f"Secret reference '{reference}' is undeclared for this run."
            raise ContractError(msg, code="UNDECLARED_SECRET_REFERENCE")
        return self._secret_references[reference]

    def report_error(self, error: BaseException) -> Diagnostic:
        """Record a structured error or domain outcome.

        Technical failures become error diagnostics and error trace events;
        domain outcomes (NoResults, InsufficientEvidence) are recorded as
        info, never as failures.
        """
        if isinstance(error, DomainOutcome):
            diagnostic = Diagnostic(
                code=str(error.category),
                severity=Severity.INFO,
                message=error.message,
            )
            self._trace_outcome(error, kind="outcome")
        elif isinstance(error, ExecutionFailure):
            diagnostic = Diagnostic(
                code=error.code or str(error.category),
                severity=Severity.ERROR,
                message=error.message,
            )
            self._trace_outcome(error, kind="error")
        else:
            diagnostic = Diagnostic(
                code="UNEXPECTED_ERROR",
                severity=Severity.ERROR,
                message=str(error),
            )
            self.tracer.emit("error", kind="error", payload=_error_payload(error))
        self.diagnostics.append(diagnostic)
        return diagnostic

    def _trace_outcome(self, error: DomainOutcome | ExecutionFailure, *, kind: str) -> None:
        self.tracer.emit(kind, kind=kind, payload=_error_payload(error))

    def fallback(
        self,
        name: str,
        *,
        reason: str,
        operation: Callable[[], Any],
        fallback: Callable[[], Any],
        catches: tuple[type[BaseException], ...] = (ExecutionFailure,),
    ) -> Any:
        """Run an operation with a declared, traced fallback.

        Silent fallbacks are forbidden: whenever the fallback path is taken,
        a 'fallback' event with the name, reason and original failure
        category is recorded in the trace.
        """
        try:
            return operation()
        except catches as error:
            payload = {
                "core/fallback": name,
                "core/reason": reason,
                **_error_payload(error),
            }
            self.tracer.emit(name, kind="fallback", payload=payload)
            return fallback()
