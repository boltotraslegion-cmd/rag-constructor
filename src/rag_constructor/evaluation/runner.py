"""EvaluationRunner: Autonomous Build + Dataset + Suite → EvaluationReport.

Evaluation runs outside the runtime pipelines (architecture section 7): it
drives the declared pipelines of an autonomous build through the same
machinery as `rag search`/`rag query`, so measured runs are ordinary runs
with run manifests. Gold matching binds to document and PDF page, never to
chunk IDs, so re-chunking does not invalidate a dataset.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_constructor.assembly.pipeline_run import run_pipeline
from rag_constructor.assembly.runs import load_build
from rag_constructor.domain.artifacts.evaluation import (
    EVALUATION_REPORT_KIND,
    EvaluationDataset,
    EvaluationReport,
    EvaluationSuite,
)
from rag_constructor.evaluation.datasets import load_dataset
from rag_constructor.evaluation.metrics import (
    RankedItem,
    citation_validity,
    hit_rate_at_k,
    mean_reciprocal_rank,
    provenance_complete,
    recall_at_k,
)
from rag_constructor.evaluation.rubric import load_rubric
from rag_constructor.evaluation.suites import get_suite
from rag_constructor.execution.errors import ExecutionFailure

REPORT_FILE = "evaluation-report.json"
SMOKE_QUESTION = "contract smoke: summarise the corpus"


class EvaluationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class EvaluationOutcome:
    report: EvaluationReport
    report_path: Path


def run_evaluation(
    build_dir: str | Path,
    suite_name: str,
    *,
    dataset_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> EvaluationOutcome:
    loaded = load_build(build_dir)
    suite = get_suite(suite_name)
    dataset = _resolve_dataset(suite, dataset_path)

    if dataset is None:
        metrics, run_refs, limitations = _run_contract_suite(loaded, suite, overrides)
    else:
        metrics, run_refs, limitations = _run_dataset_suite(
            loaded, suite, dataset, overrides
        )
        metrics["human_rubric"] = _rubric_metrics(dataset_path, dataset)

    passed = _suite_passed(metrics)
    for name, entry in metrics.items():
        if isinstance(entry, dict) and entry.get("passed") is False:
            limitations.append(
                f"{name}: value {entry.get('value')} below threshold "
                f"{entry.get('threshold')}."
            )
    evaluation_id = f"eval-{uuid.uuid4().hex[:12]}"
    report = EvaluationReport(
        kind=EVALUATION_REPORT_KIND,
        evaluation_id=evaluation_id,
        suite=suite.to_dict(),
        dataset_hash=dataset.content_hash if dataset else "",
        build_hash=loaded.manifest.build_hash,
        metrics=metrics,
        thresholds=dict(suite.thresholds),
        passed=passed,
        run_refs=run_refs,
        limitations=limitations,
    )
    report_dir = loaded.path / "evaluations" / evaluation_id
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / REPORT_FILE
    report.save(report_path)
    return EvaluationOutcome(report=report, report_path=report_path)


def _resolve_dataset(
    suite: EvaluationSuite, dataset_path: str | Path | None
) -> EvaluationDataset | None:
    if suite.dataset_id is None:
        return None
    if dataset_path is None:
        raise EvaluationError(
            code="DATASET_REQUIRED",
            message=f"Suite '{suite.name}' requires a dataset ('--dataset').",
        )
    dataset = load_dataset(dataset_path)
    if dataset.dataset_id != suite.dataset_id:
        raise EvaluationError(
            code="DATASET_MISMATCH",
            message=(
                f"Suite '{suite.name}' expects dataset '{suite.dataset_id}', "
                f"got '{dataset.dataset_id}'."
            ),
        )
    return dataset


def _run_dataset_suite(
    loaded, suite: EvaluationSuite, dataset: EvaluationDataset, overrides
) -> tuple[dict[str, Any], list[str], list[str]]:
    retrieval_rows: list[tuple] = []
    citations_valid = 0
    citations_total = 0
    run_refs: list[str] = []
    latencies: list[float] = []

    for question in dataset.questions:
        results = _run_pipelines(loaded, suite, question.text, overrides)
        run_refs.extend(f"runs/{run_id}" for _, run_id, _, _ in results)
        latencies.extend(elapsed for _, _, _, elapsed in results)
        search = next((r for p, _, r, _ in results if p == "search"), None)
        query = next((r for p, _, r, _ in results if p == "query"), None)
        if question.answerable and search is not None:
            retrieval_rows.append(
                (question.gold_anchors, _ranked_items(search))
            )
        if query is not None:
            valid = citation_validity(
                query.get("citations", []), set(query.get("evidence_refs", []))
            )
            if valid is not None:
                citations_total += len(query["citations"])
                citations_valid += round(valid * len(query["citations"]))

    metrics: dict[str, Any] = {}
    _thresholded(
        metrics, suite, "hit_rate_at_5", hit_rate_at_k(retrieval_rows, k=5)
    )
    metrics["mrr"] = {"value": mean_reciprocal_rank(retrieval_rows)}
    recall = recall_at_k(retrieval_rows, k=5)
    limitations: list[str] = []
    if recall is None:
        limitations.append("recall_at_5 undefined: no multi-anchor questions.")
    else:
        metrics["recall_at_5"] = {"value": recall}
    validity = (citations_valid / citations_total) if citations_total else None
    _thresholded(metrics, suite, "citation_validity", validity)
    metrics["latency_seconds_mean"] = {
        "value": sum(latencies) / len(latencies) if latencies else 0.0
    }
    return metrics, run_refs, limitations


def _run_contract_suite(
    loaded, suite: EvaluationSuite, overrides
) -> tuple[dict[str, Any], list[str], list[str]]:
    run_refs: list[str] = []
    checks: dict[str, Any] = {
        "build_structure": _check_build_structure(loaded),
        "citations_resolve": {"passed": True, "details": []},
        "provenance_complete": {"passed": True, "details": []},
    }
    for pipeline in suite.pipelines:
        try:
            started = time.monotonic()
            outcome = run_pipeline(
                loaded.path, pipeline, SMOKE_QUESTION, overrides=overrides
            )
            _ = started  # latency recorded in the run manifest
        except ExecutionFailure as error:
            checks["build_structure"] = {
                "passed": False,
                "details": [f"pipeline '{pipeline}' failed: {error.code}"],
            }
            continue
        run_refs.append(f"runs/{outcome.run_id}")
        if pipeline == "query":
            _check_citations(outcome.result, checks["citations_resolve"])
        if pipeline == "search":
            _check_provenance(outcome.result, checks["provenance_complete"])
    return {"contract_checks": checks}, run_refs, []


def _check_build_structure(loaded) -> dict[str, Any]:
    details: list[str] = []
    pipelines = loaded.resolved_spec.get("pipelines", {})
    for name in ("search", "query"):
        if name not in pipelines:
            details.append(f"pipeline '{name}' is not declared")
    for name in loaded.resolved_spec.get("indexes", {}):
        manifest = loaded.path / "indexes" / name / "index-manifest.json"
        if not manifest.is_file():
            details.append(f"index '{name}' is not materialized")
    return {"passed": not details, "details": details}


def _check_citations(result: dict[str, Any], check: dict[str, Any]) -> None:
    known = set(result.get("evidence_refs", []))
    for citation in result.get("citations", []):
        if citation.get("evidence_id") not in known:
            check["passed"] = False
            check["details"].append(
                f"citation [{citation.get('n')}] references unknown evidence "
                f"'{citation.get('evidence_id')}'"
            )


def _check_provenance(result: dict[str, Any], check: dict[str, Any]) -> None:
    for group in result.get("results", []):
        for chunk in group.get("chunks", []):
            provenance = {
                "source_document_id": group.get("document_id"),
                "source_pdf": group.get("source_pdf"),
                "chunk_id": chunk.get("chunk_id"),
                "page_range": chunk.get("page_range"),
            }
            if not provenance_complete(provenance):
                check["passed"] = False
                check["details"].append(
                    f"chunk '{chunk.get('chunk_id')}' has incomplete provenance"
                )


def _run_pipelines(loaded, suite: EvaluationSuite, question: str, overrides):
    results = []
    for pipeline in suite.pipelines:
        started = time.monotonic()
        outcome = run_pipeline(loaded.path, pipeline, question, overrides=overrides)
        elapsed = time.monotonic() - started
        results.append((pipeline, outcome.run_id, outcome.result, elapsed))
    return results


def _ranked_items(search_result: dict[str, Any]) -> list[RankedItem]:
    items: list[RankedItem] = []
    for group in search_result.get("results", []):
        for chunk in group.get("chunks", []):
            page_range = chunk.get("page_range")
            items.append(
                RankedItem(
                    document_id=group.get("document_id", ""),
                    page_range=tuple(page_range) if page_range else None,
                    source_pdf=group.get("source_pdf", ""),
                )
            )
    return items


def _thresholded(
    metrics: dict[str, Any], suite: EvaluationSuite, name: str, value: float | None
) -> None:
    threshold = suite.thresholds.get(name)
    if threshold is None:
        if value is not None:
            metrics[name] = {"value": value}
        return
    metrics[name] = {
        "value": value,
        "threshold": threshold,
        "passed": value is not None and value >= threshold,
    }


def _rubric_metrics(dataset_path, dataset: EvaluationDataset) -> dict[str, Any]:
    rubric = load_rubric(dataset_path, dataset)
    metrics: dict[str, Any] = {"coverage": {"value": rubric.coverage}}
    for dimension, mean in rubric.mean_by_dimension().items():
        metrics[dimension] = {"value": mean}
    return metrics


def _suite_passed(metrics: dict[str, Any]) -> bool:
    for entry in metrics.values():
        if isinstance(entry, dict):
            if entry.get("passed") is False:
                return False
            for check in entry.values():
                if isinstance(check, dict) and check.get("passed") is False:
                    return False
    return True
