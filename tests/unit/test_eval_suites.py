"""EvaluationSuite registry (P0.8).

Suites are versioned definitions: evaluators, thresholds, pipelines and a
dataset reference. The release section of a SystemSpec references suites
by name; unknown names are contract errors with suggestions.
"""

import pytest

from rag_constructor.evaluation.suites import SuiteError, get_suite, list_suites


def test_builtin_suites_cover_the_example_release_requirements() -> None:
    names = {suite.name for suite in list_suites()}

    assert "scientific-contract-v1" in names
    assert "scientific-manual-25-v1" in names


def test_manual_25_suite_binds_dataset_pipelines_and_thresholds() -> None:
    suite = get_suite("scientific-manual-25-v1")

    assert suite.dataset_id == "scientific-manual-25"
    assert "query" in suite.pipelines
    assert "search" in suite.pipelines
    assert suite.thresholds["citation_validity"] == 1.0
    assert suite.thresholds["hit_rate_at_5"] > 0


def test_contract_suite_has_no_dataset_and_closes_citation_warnings() -> None:
    suite = get_suite("scientific-contract-v1")

    assert suite.dataset_id is None
    assert "CITATION_UNKNOWN_EVIDENCE" in suite.closes_diagnostics


def test_unknown_suite_is_a_contract_error_with_suggestions() -> None:
    with pytest.raises(SuiteError) as error:
        get_suite("no-such-suite")

    assert error.value.code == "UNKNOWN_SUITE"
    assert any(
        "scientific-contract-v1" in suggestion
        for suggestion in error.value.suggestions
    )
