from rag_constructor.compiler import compile_system_spec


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


def test_unknown_plugin_is_a_warning_in_open_mode(example_spec) -> None:
    result = compile_system_spec(with_unknown_component(example_spec, "open"))

    findings = by_code(result, "UNKNOWN_PLUGIN")
    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert findings[0].spec_path == "$.components.custom_step"
    assert "acme-experimental-chunker" in findings[0].message
    assert result.ok is True


def test_unknown_plugin_is_an_error_in_strict_mode(example_spec) -> None:
    result = compile_system_spec(with_unknown_component(example_spec, "strict"))

    findings = by_code(result, "UNKNOWN_PLUGIN")
    assert len(findings) == 1
    assert findings[0].severity == "error"
    assert result.ok is False


def test_known_name_with_unknown_version_is_reported_separately(example_spec) -> None:
    example_spec["components"]["embedder"]["version"] = "9.9.9"

    result = compile_system_spec(example_spec)

    findings = by_code(result, "UNKNOWN_PLUGIN_VERSION")
    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert findings[0].spec_path == "$.components.embedder"
    assert "9.9.9" in findings[0].message


def test_unknown_version_is_an_error_in_strict_mode(example_spec) -> None:
    example_spec["validation"]["mode"] = "strict"
    example_spec["components"]["embedder"]["version"] = "9.9.9"

    result = compile_system_spec(example_spec)

    findings = by_code(result, "UNKNOWN_PLUGIN_VERSION")
    assert findings[0].severity == "error"
    assert result.ok is False


def test_registered_plugins_produce_no_unknown_diagnostics(example_spec) -> None:
    result = compile_system_spec(example_spec)

    assert by_code(result, "UNKNOWN_PLUGIN") == []
    assert by_code(result, "UNKNOWN_PLUGIN_VERSION") == []
