import json
from pathlib import Path

from rag_constructor.compiler import compile_system_spec

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = ROOT / "specs/system/examples/scientific-pdf.system.json"


def load_example() -> dict:
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def with_unknown_component(spec: dict, mode: str) -> dict:
    spec["validation"]["mode"] = mode
    spec["components"]["custom_step"] = {
        "plugin": "acme-experimental-chunker",
        "version": "0.0.1",
        "config": {},
    }
    return spec


def by_code(result, code):
    return [d for d in result.diagnostics if d.code == code]


def test_unknown_plugin_is_a_warning_in_open_mode() -> None:
    result = compile_system_spec(with_unknown_component(load_example(), "open"))

    findings = by_code(result, "UNKNOWN_PLUGIN")
    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert findings[0].spec_path == "$.components.custom_step"
    assert "acme-experimental-chunker" in findings[0].message
    assert result.ok is True


def test_unknown_plugin_is_an_error_in_strict_mode() -> None:
    result = compile_system_spec(with_unknown_component(load_example(), "strict"))

    findings = by_code(result, "UNKNOWN_PLUGIN")
    assert len(findings) == 1
    assert findings[0].severity == "error"
    assert result.ok is False


def test_known_name_with_unknown_version_is_reported_separately() -> None:
    spec = load_example()
    spec["components"]["embedder"]["version"] = "9.9.9"

    result = compile_system_spec(spec)

    findings = by_code(result, "UNKNOWN_PLUGIN_VERSION")
    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert findings[0].spec_path == "$.components.embedder"
    assert "9.9.9" in findings[0].message


def test_unknown_version_is_an_error_in_strict_mode() -> None:
    spec = load_example()
    spec["validation"]["mode"] = "strict"
    spec["components"]["embedder"]["version"] = "9.9.9"

    result = compile_system_spec(spec)

    findings = by_code(result, "UNKNOWN_PLUGIN_VERSION")
    assert findings[0].severity == "error"
    assert result.ok is False


def test_registered_plugins_produce_no_unknown_diagnostics() -> None:
    result = compile_system_spec(load_example())

    assert by_code(result, "UNKNOWN_PLUGIN") == []
    assert by_code(result, "UNKNOWN_PLUGIN_VERSION") == []
