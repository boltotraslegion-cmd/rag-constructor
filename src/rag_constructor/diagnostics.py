"""Structured diagnostics shared by the compiler and manifests."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


def format_spec_path(segments: list[Any]) -> str:
    path = "$"
    for segment in segments:
        path += f"[{segment}]" if isinstance(segment, int) else f".{segment}"
    return path


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class DiagnosticStatus(StrEnum):
    OPEN = "open"
    RESOLVED_BY_CHANGE = "resolved_by_change"
    RESOLVED_BY_EVIDENCE = "resolved_by_evidence"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Severity
    message: str
    spec_path: str = ""
    reason: str = ""
    suggestions: tuple[str, ...] = field(default_factory=tuple)
    status: DiagnosticStatus = DiagnosticStatus.OPEN

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "severity": str(self.severity),
            "spec_path": self.spec_path,
            "message": self.message,
            "reason": self.reason,
            "suggestions": list(self.suggestions),
            "status": str(self.status),
        }
