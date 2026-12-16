import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import rag_constructor


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "specs/system/system-spec-v0.1.schema.json"
EXAMPLE_PATH = ROOT / "specs/system/examples/scientific-pdf.system.json"


@pytest.mark.smoke
def test_package_version() -> None:
    assert rag_constructor.__version__ == "0.1.0"


@pytest.mark.smoke
def test_system_spec_schema_is_valid() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)


@pytest.mark.smoke
def test_scientific_example_matches_schema() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    example = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(example), key=lambda error: list(error.path))
    assert errors == []


@pytest.mark.smoke
def test_architecture_document_is_present() -> None:
    document = ROOT / "docs/architecture/rag-constructor-poc-v0.1.md"
    assert document.is_file()
    assert "POC backlog" in document.read_text(encoding="utf-8")
