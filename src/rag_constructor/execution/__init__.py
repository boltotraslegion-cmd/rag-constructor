"""Execution context, tracing and structured errors (P0.3)."""

from rag_constructor.execution.errors import (
    BudgetExceeded,
    Cancelled,
    ContractError,
    DataError,
    DomainOutcome,
    ExecutionFailure,
    FailureCategory,
    InsufficientEvidence,
    NoResults,
    OutcomeCategory,
    RemoteServiceError,
    ResourceUnavailable,
    TimeoutExceeded,
    classify_outcome,
)
from rag_constructor.execution.context import ExecutionContext, NetworkPolicy
from rag_constructor.execution.tracer import Event, Span, Tracer

__all__ = [
    "BudgetExceeded",
    "Cancelled",
    "ContractError",
    "DataError",
    "DomainOutcome",
    "Event",
    "ExecutionContext",
    "ExecutionFailure",
    "FailureCategory",
    "InsufficientEvidence",
    "NetworkPolicy",
    "NoResults",
    "OutcomeCategory",
    "RemoteServiceError",
    "ResourceUnavailable",
    "Span",
    "TimeoutExceeded",
    "Tracer",
    "classify_outcome",
]
