import json
from pathlib import Path

from rag_constructor.compiler import compile_system_spec

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = ROOT / "specs/system/examples/scientific-pdf.system.json"


def load_example() -> dict:
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def test_valid_example_passes_schema_validation() -> None:
    result = compile_system_spec(load_example())

    schema_errors = [d for d in result.diagnostics if d.code == "SCHEMA_VIOLATION"]
    assert schema_errors == []


def test_missing_required_section_is_reported_with_path() -> None:
    spec = load_example()
    del spec["pipelines"]

    result = compile_system_spec(spec)

    violations = [d for d in result.diagnostics if d.code == "SCHEMA_VIOLATION"]
    assert len(violations) == 1
    assert violations[0].severity == "error"
    assert violations[0].spec_path == "$"
    assert "pipelines" in violations[0].message
    assert result.ok is False
    assert result.resolved is None


def test_wrong_field_type_is_reported_at_field_path() -> None:
    spec = load_example()
    spec["validation"]["mode"] = "permissive"

    result = compile_system_spec(spec)

    violations = [d for d in result.diagnostics if d.code == "SCHEMA_VIOLATION"]
    assert len(violations) == 1
    assert violations[0].spec_path == "$.validation.mode"


def test_schema_failure_skips_semantic_resolution() -> None:
    result = compile_system_spec({"spec_version": "0.1"})

    assert result.ok is False
    assert result.resolved is None
