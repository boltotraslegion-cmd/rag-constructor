import json
from pathlib import Path

import pytest

from rag_constructor.compiler import compile_system_spec

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/specs"
VALID_DIR = FIXTURES / "valid"
INVALID_DIR = FIXTURES / "invalid"

EXPECTED_INVALID_CODES = {
    "missing-component-ref.system.json": "UNRESOLVED_COMPONENT_REF",
    "missing-index-ref.system.json": "UNRESOLVED_INDEX_REF",
    "secret-in-config.system.json": "SECRET_IN_SPEC",
    "unknown-plugin-strict.system.json": "UNKNOWN_PLUGIN",
    "broken-schema.system.json": "SCHEMA_VIOLATION",
    "reference-cycle.system.json": "REFERENCE_CYCLE",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "fixture", sorted(VALID_DIR.glob("*.json")), ids=lambda p: p.name
)
def test_valid_fixtures_compile_cleanly(fixture: Path) -> None:
    result = compile_system_spec(load(fixture))

    errors = [d for d in result.diagnostics if d.severity == "error"]
    assert errors == []
    assert result.ok is True
    assert result.resolved is not None


@pytest.mark.parametrize(
    "fixture", sorted(INVALID_DIR.glob("*.json")), ids=lambda p: p.name
)
def test_invalid_fixtures_fail_with_expected_code(fixture: Path) -> None:
    result = compile_system_spec(load(fixture))

    expected_code = EXPECTED_INVALID_CODES[fixture.name]
    matching = [d for d in result.diagnostics if d.code == expected_code]
    assert matching, f"{fixture.name}: expected diagnostic {expected_code}"
    assert all(d.severity == "error" for d in matching)
    assert result.ok is False
    assert result.resolved is None


def test_fixture_expectations_cover_all_invalid_fixtures() -> None:
    on_disk = {path.name for path in INVALID_DIR.glob("*.json")}
    assert on_disk == set(EXPECTED_INVALID_CODES)
