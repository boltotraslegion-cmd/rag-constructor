from rag_constructor.compiler import compile_system_spec


def test_valid_example_passes_schema_validation(example_spec) -> None:
    result = compile_system_spec(example_spec)

    schema_errors = [d for d in result.diagnostics if d.code == "SCHEMA_VIOLATION"]
    assert schema_errors == []


def test_missing_required_section_is_reported_with_path(example_spec) -> None:
    del example_spec["pipelines"]

    result = compile_system_spec(example_spec)

    violations = [d for d in result.diagnostics if d.code == "SCHEMA_VIOLATION"]
    assert len(violations) == 1
    assert violations[0].severity == "error"
    assert violations[0].spec_path == "$"
    assert "pipelines" in violations[0].message
    assert result.ok is False
    assert result.resolved is None


def test_wrong_field_type_is_reported_at_field_path(example_spec) -> None:
    example_spec["validation"]["mode"] = "permissive"

    result = compile_system_spec(example_spec)

    violations = [d for d in result.diagnostics if d.code == "SCHEMA_VIOLATION"]
    assert len(violations) == 1
    assert violations[0].spec_path == "$.validation.mode"


def test_schema_failure_skips_semantic_resolution() -> None:
    result = compile_system_spec({"spec_version": "0.1"})

    assert result.ok is False
    assert result.resolved is None
