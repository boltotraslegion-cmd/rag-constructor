"""Command line interface of the RAG constructor (P0.7).

Thin orchestration over the compiler and the assembly layer: the CLI
resolves no plugins on its own and keeps exit codes machine-meaningful —
0 success, 1 diagnostics or run failure, 2 usage/IO failure.

`overrides` is the declared substitution seam for tests (acceptance
scenario 9): component instances replaced by name, pipelines unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from rag_constructor.assembly import build_system
from rag_constructor.assembly.index_run import index_build
from rag_constructor.assembly.pipeline_run import run_pipeline
from rag_constructor.assembly.runs import BuildDirError, load_build
from rag_constructor.compiler import compile_system_spec
from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.evaluation.datasets import DatasetError
from rag_constructor.evaluation.release import ReleaseError, release_gate
from rag_constructor.evaluation.runner import EvaluationError, run_evaluation
from rag_constructor.evaluation.suites import SuiteError
from rag_constructor.evaluation.verification import VerificationError, verify_build
from rag_constructor.execution.errors import ExecutionFailure
from rag_constructor.specification import SpecLoadError, load_system_spec

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


def _print_diagnostic(diagnostic: Diagnostic) -> None:
    location = f" at {diagnostic.spec_path}" if diagnostic.spec_path else ""
    print(f"[{diagnostic.severity}] {diagnostic.code}{location}: {diagnostic.message}")
    for suggestion in diagnostic.suggestions:
        print(f"  suggestion: {suggestion}")


def _load_spec(spec_path: str) -> tuple[dict | None, int | None]:
    try:
        return load_system_spec(spec_path), None
    except SpecLoadError as error:
        print(f"[error] {error.code}: {error.message}")
        return None, EXIT_USAGE


def _cmd_validate(spec_path: str) -> int:
    spec, failure = _load_spec(spec_path)
    if failure is not None:
        return failure
    assert spec is not None
    result = compile_system_spec(spec)
    for diagnostic in result.diagnostics:
        _print_diagnostic(diagnostic)
    if result.ok:
        warnings = sum(d.severity != Severity.ERROR for d in result.diagnostics)
        suffix = f" ({warnings} warning(s))" if warnings else ""
        print(f"valid: {spec_path}{suffix}")
        return EXIT_OK
    errors = sum(d.severity == Severity.ERROR for d in result.diagnostics)
    print(f"invalid: {errors} error(s) in {spec_path}")
    return EXIT_FAILED


def _cmd_build(spec_path: str, output_dir: str) -> int:
    spec, failure = _load_spec(spec_path)
    if failure is not None:
        return failure
    assert spec is not None
    outcome = build_system(spec, output_dir)
    for diagnostic in outcome.diagnostics:
        _print_diagnostic(diagnostic)
    if not outcome.ok:
        print(f"build failed: {spec_path} was not materialized.")
        return EXIT_FAILED
    manifest = outcome.manifest
    assert manifest is not None
    print(f"build: {outcome.build_dir}")
    print(f"build_id: {manifest.build_id}")
    print(f"build_hash: {manifest.build_hash}")
    if manifest.warnings:
        print(f"warnings: {len(manifest.warnings)} open warning(s)")
    return EXIT_OK


def _print_failure(error: ExecutionFailure) -> None:
    print(f"[error] {error.code}: {error.message}")


def _cmd_index(
    build_dir: str, index_name: str | None, overrides: Mapping[str, Any] | None
) -> int:
    try:
        outcome = index_build(
            build_dir, index_name=index_name, overrides=overrides
        )
    except BuildDirError as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_USAGE
    except ExecutionFailure as error:
        _print_failure(error)
        return EXIT_FAILED
    for name in outcome.indexes:
        print(f"indexed: {name} -> {outcome.build_dir / 'indexes' / name}")
    for run_id in outcome.run_ids:
        print(f"run: {outcome.build_dir / 'runs' / run_id}")
    return EXIT_OK


def _cmd_pipeline(
    command: str,
    build_dir: str,
    question: str,
    overrides: Mapping[str, Any] | None,
) -> int:
    try:
        outcome = run_pipeline(build_dir, command, question, overrides=overrides)
    except BuildDirError as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_USAGE
    except ExecutionFailure as error:
        _print_failure(error)
        return EXIT_FAILED
    print(json.dumps(outcome.result, ensure_ascii=False, indent=2))
    print(f"run: {outcome.build_dir / 'runs' / outcome.run_id}", file=sys.stderr)
    return EXIT_OK


def _cmd_inspect(build_dir: str) -> int:
    try:
        loaded = load_build(build_dir)
    except BuildDirError as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_USAGE
    manifest = loaded.manifest
    print(f"build_id: {manifest.build_id}")
    print(f"build_hash: {manifest.build_hash}")
    print(f"plugins ({len(manifest.plugin_lock)}):")
    for pin in manifest.plugin_lock:
        print(f"  - {pin}")
    print("indexes:")
    for name, entry in loaded.resolved_spec.get("indexes", {}).items():
        built = (
            "built"
            if (loaded.path / "indexes" / name / "index-manifest.json").is_file()
            else "not built"
        )
        print(f"  - {name}: {entry['artifact']['kind']} ({built})")
    pipelines = ", ".join(loaded.resolved_spec.get("pipelines", {}))
    print(f"pipelines: {pipelines}")
    runs_dir = loaded.path / "runs"
    runs = len(list(runs_dir.iterdir())) if runs_dir.is_dir() else 0
    print(f"runs: {runs}")
    if manifest.warnings:
        print(f"warnings: {len(manifest.warnings)} open warning(s)")
        for warning in manifest.warnings:
            print(f"  - [{warning['severity']}] {warning['code']}: {warning['message']}")
    return EXIT_OK


def _cmd_eval_run(
    build_dir: str,
    dataset: str | None,
    suite: str,
    overrides: Mapping[str, Any] | None,
) -> int:
    try:
        outcome = run_evaluation(
            build_dir, suite, dataset_path=dataset, overrides=overrides
        )
    except BuildDirError as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_USAGE
    except SuiteError as error:
        print(f"[error] {error.code}: {error.message}")
        for suggestion in error.suggestions:
            print(f"  suggestion: {suggestion}")
        return EXIT_USAGE
    except (DatasetError, EvaluationError) as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_USAGE
    except ExecutionFailure as error:
        _print_failure(error)
        return EXIT_FAILED
    report = outcome.report
    for name, entry in report.metrics.items():
        if isinstance(entry, dict) and "value" in entry:
            passed = "" if "passed" not in entry else (
                " (passed)" if entry["passed"] else " (FAILED)"
            )
            print(f"{name}: {entry['value']}{passed}")
    print(f"report: {outcome.report_path}")
    if not report.passed:
        print("evaluation: FAILED thresholds")
        return EXIT_FAILED
    print("evaluation: passed")
    return EXIT_OK


def _cmd_verify(
    build_dir: str,
    suite: str,
    dataset: str | None,
    overrides: Mapping[str, Any] | None,
) -> int:
    try:
        outcome = verify_build(
            build_dir, suite, dataset_path=dataset, overrides=overrides
        )
    except BuildDirError as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_USAGE
    except SuiteError as error:
        print(f"[error] {error.code}: {error.message}")
        for suggestion in error.suggestions:
            print(f"  suggestion: {suggestion}")
        return EXIT_USAGE
    except (DatasetError, EvaluationError) as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_USAGE
    except VerificationError as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_FAILED
    except ExecutionFailure as error:
        _print_failure(error)
        return EXIT_FAILED
    report = outcome.report
    print(f"verified: {report.suite} over build {report.build_hash}")
    for code in report.closed_diagnostics:
        print(f"closed: {code}")
    print(f"report: {outcome.report_path}")
    return EXIT_OK


def _cmd_release(build_dir: str, evidence: str) -> int:
    try:
        outcome = release_gate(build_dir, evidence)
    except BuildDirError as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_USAGE
    except ReleaseError as error:
        print(f"[error] {error.code}: {error.message}")
        return EXIT_USAGE
    manifest = outcome.manifest
    for failure in manifest.failures:
        print(f"  failure: {failure}")
    print(f"manifest: {outcome.manifest_path}")
    if not manifest.gate_passed:
        print("release: blocked")
        return EXIT_FAILED
    print("release: passed")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser(
        "validate", help="Validate a SystemSpec and print diagnostics."
    )
    validate.add_argument("spec", metavar="SYSTEM_SPEC")
    build = subparsers.add_parser(
        "build", help="Compile a SystemSpec into an autonomous build directory."
    )
    build.add_argument("spec", metavar="SYSTEM_SPEC")
    build.add_argument(
        "--output",
        metavar="BUILD_DIR",
        default="build",
        help="Target build directory (default: ./build).",
    )
    index = subparsers.add_parser(
        "index", help="Run the declared IndexBuilder of a build directory."
    )
    index.add_argument("build_dir", metavar="BUILD_DIR")
    index.add_argument(
        "--index",
        metavar="INDEX",
        default=None,
        help="Build only this declared index (default: all).",
    )
    search = subparsers.add_parser(
        "search", help="Run the declared search pipeline of a build."
    )
    search.add_argument("build_dir", metavar="BUILD_DIR")
    search.add_argument("--question", required=True, metavar="QUESTION")
    query = subparsers.add_parser(
        "query", help="Run the declared query pipeline of a build."
    )
    query.add_argument("build_dir", metavar="BUILD_DIR")
    query.add_argument("--question", required=True, metavar="QUESTION")
    inspect = subparsers.add_parser(
        "inspect", help="Summarize an autonomous build directory."
    )
    inspect.add_argument("build_dir", metavar="BUILD_DIR")
    evaluate = subparsers.add_parser(
        "eval", help="Evaluation commands (P0.8)."
    )
    eval_sub = evaluate.add_subparsers(dest="eval_command", required=True)
    eval_run = eval_sub.add_parser("run", help="Run an evaluation suite (P0.8).")
    eval_run.add_argument("build_dir", metavar="BUILD_DIR")
    eval_run.add_argument("--dataset", required=True, metavar="DATASET")
    eval_run.add_argument("--suite", required=True, metavar="SUITE")
    verify = subparsers.add_parser(
        "verify", help="Verify a build against a suite (P0.8)."
    )
    verify.add_argument("build_dir", metavar="BUILD_DIR")
    verify.add_argument("--suite", required=True, metavar="SUITE")
    verify.add_argument(
        "--dataset",
        default=None,
        metavar="DATASET",
        help="Dataset directory for dataset-bound suites.",
    )
    release = subparsers.add_parser(
        "release", help="Release gate over evidence sets (P0.8)."
    )
    release.add_argument("build_dir", metavar="BUILD_DIR")
    release.add_argument("--evidence", required=True, metavar="EVIDENCE_SET")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        return _cmd_validate(args.spec)
    if args.command == "build":
        return _cmd_build(args.spec, args.output)
    if args.command == "index":
        return _cmd_index(args.build_dir, args.index, overrides)
    if args.command == "search":
        return _cmd_pipeline("search", args.build_dir, args.question, overrides)
    if args.command == "query":
        return _cmd_pipeline("query", args.build_dir, args.question, overrides)
    if args.command == "inspect":
        return _cmd_inspect(args.build_dir)
    if args.command == "eval" and args.eval_command == "run":
        return _cmd_eval_run(args.build_dir, args.dataset, args.suite, overrides)
    if args.command == "verify":
        return _cmd_verify(args.build_dir, args.suite, args.dataset, overrides)
    if args.command == "release":
        return _cmd_release(args.build_dir, args.evidence)
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
