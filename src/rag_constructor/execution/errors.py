"""Structured execution error taxonomy (architecture section 6).

Technical failures derive from ExecutionFailure and carry a stable
category, an optional plugin-specific code and the producing component.
Domain outcomes (NoResults, InsufficientEvidence) are correct results,
not failures, and are deliberately not part of the failure hierarchy.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class FailureCategory(StrEnum):
    CONTRACT = "contract"
    DATA = "data"
    RESOURCE_UNAVAILABLE = "resource_unavailable"
    REMOTE_SERVICE = "remote_service"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    BUDGET_EXCEEDED = "budget_exceeded"


class ExecutionFailure(Exception):
    """Base class for technical failures with a stable category."""

    category: FailureCategory

    def __init__(
        self,
        message: str,
        *,
        code: str = "",
        component: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.component = component
        self.details = dict(details) if details else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": str(self.category),
            "code": self.code,
            "message": self.message,
            "component": self.component,
            "details": self.details,
        }


class ContractError(ExecutionFailure):
    category = FailureCategory.CONTRACT


class DataError(ExecutionFailure):
    category = FailureCategory.DATA


class ResourceUnavailable(ExecutionFailure):
    category = FailureCategory.RESOURCE_UNAVAILABLE


class RemoteServiceError(ExecutionFailure):
    category = FailureCategory.REMOTE_SERVICE


class TimeoutExceeded(ExecutionFailure):
    category = FailureCategory.TIMEOUT


class Cancelled(ExecutionFailure):
    category = FailureCategory.CANCELLED


class BudgetExceeded(ExecutionFailure):
    category = FailureCategory.BUDGET_EXCEEDED


class OutcomeCategory(StrEnum):
    NO_RESULTS = "no_results"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class DomainOutcome(Exception):
    """A correct domain result, never a technical failure."""

    category: OutcomeCategory

    def __init__(
        self,
        message: str,
        *,
        code: str = "",
        component: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.component = component
        self.details = dict(details) if details else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": str(self.category),
            "code": self.code,
            "message": self.message,
            "component": self.component,
            "details": self.details,
        }


class NoResults(DomainOutcome):
    """Correct empty result: the search legitimately found nothing."""

    category = OutcomeCategory.NO_RESULTS


class InsufficientEvidence(DomainOutcome):
    """Correct domain result: evidence is too weak to answer."""

    category = OutcomeCategory.INSUFFICIENT_EVIDENCE


def classify_outcome(error: BaseException) -> str:
    """Distinguish technical failures from correct domain outcomes."""
    if isinstance(error, DomainOutcome):
        return str(error.category)
    return "failure"
