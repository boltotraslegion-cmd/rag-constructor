from rag_constructor.compiler import compile_system_spec
from rag_constructor.plugins import PluginRegistry


def by_code(result, code):
    return [d for d in result.diagnostics if d.code == code]


def test_compatible_example_has_no_capability_diagnostics(example_spec) -> None:
    result = compile_system_spec(example_spec)

    assert by_code(result, "INCOMPATIBLE_INDEX_KIND") == []
    assert by_code(result, "UNKNOWN_ARTIFACT_KIND") == []


def test_known_index_kind_conflict_is_fatal(example_spec) -> None:
    example_spec["indexes"]["main"]["artifact"]["kind"] = "sparse-vector-index/v1"

    result = compile_system_spec(example_spec)

    conflicts = by_code(result, "INCOMPATIBLE_INDEX_KIND")
    paths = {d.spec_path for d in conflicts}
    assert "$.indexes.main" in paths
    assert "$.pipelines.query" in paths
    assert all(d.severity == "error" for d in conflicts)
    assert result.ok is False


def test_unknown_artifact_kind_warns_but_is_allowed_in_open_mode(example_spec) -> None:
    result = compile_system_spec(example_spec, registry=PluginRegistry())

    findings = by_code(result, "UNKNOWN_ARTIFACT_KIND")
    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert findings[0].spec_path == "$.indexes.main.artifact.kind"
    assert "dense-vector-index/v1" in findings[0].message
    assert result.ok is True


def test_unknown_artifact_kind_is_not_forbidden_in_strict_mode(example_spec) -> None:
    example_spec["validation"]["mode"] = "strict"

    result = compile_system_spec(example_spec, registry=PluginRegistry())

    findings = by_code(result, "UNKNOWN_ARTIFACT_KIND")
    assert len(findings) == 1
    assert findings[0].severity == "warning"
