"""Builtin EvaluationSuite registry (P0.8).

Suites are versioned definitions — evaluators, thresholds, pipelines and a
dataset reference — resolved by name from the release section of a
SystemSpec. Unknown suite names are contract errors, never silent skips.
"""

from __future__ import annotations

from rag_constructor.domain.artifacts.evaluation import EvaluationSuite


class SuiteError(Exception):
    def __init__(self, code: str, message: str, suggestions: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.suggestions = suggestions


_BUILTIN_SUITES: tuple[EvaluationSuite, ...] = (
    EvaluationSuite(
        name="scientific-contract-v1",
        version="1.0.0",
        dataset_id=None,
        pipelines=("search", "query"),
        thresholds={},
        closes_diagnostics=("CITATION_UNKNOWN_EVIDENCE",),
        applicability="Contract smoke: build structure and citation contract.",
    ),
    EvaluationSuite(
        name="scientific-manual-25-v1",
        version="1.0.0",
        dataset_id="scientific-manual-25",
        pipelines=("search", "query"),
        thresholds={
            "hit_rate_at_5": 0.5,
            "citation_validity": 1.0,
        },
        applicability="Manual 25-question product set over scientific PDFs.",
    ),
)


def list_suites() -> tuple[EvaluationSuite, ...]:
    return _BUILTIN_SUITES


def get_suite(name: str) -> EvaluationSuite:
    for suite in _BUILTIN_SUITES:
        if suite.name == name:
            return suite
    known = ", ".join(suite.name for suite in _BUILTIN_SUITES)
    raise SuiteError(
        code="UNKNOWN_SUITE",
        message=f"Suite '{name}' is not registered.",
        suggestions=(f"Known suites: {known}.",),
    )
