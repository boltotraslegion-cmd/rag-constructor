import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import rag_constructor
from rag_constructor.compiler import compile_system_spec
from rag_constructor.specification import system_spec_schema

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.smoke
def test_package_version() -> None:
    assert rag_constructor.__version__ == "0.1.0"


@pytest.mark.smoke
def test_system_spec_schema_is_valid() -> None:
    Draft202012Validator.check_schema(system_spec_schema())


@pytest.mark.smoke
def test_packaged_schema_matches_repo_copy() -> None:
    repo_copy = json.loads(
        (ROOT / "specs/system/system-spec-v0.1.schema.json").read_text(encoding="utf-8")
    )
    assert system_spec_schema() == repo_copy


@pytest.mark.smoke
def test_scientific_example_matches_schema(example_spec) -> None:
    result = compile_system_spec(example_spec)
    assert [d for d in result.diagnostics if d.code == "SCHEMA_VIOLATION"] == []


@pytest.mark.smoke
def test_architecture_document_is_present() -> None:
    document = ROOT / "docs/architecture/rag-constructor-poc-v0.1.md"
    assert document.is_file()
    assert "POC backlog" in document.read_text(encoding="utf-8")
