import json
from pathlib import Path

from rag_constructor.compiler import compile_system_spec
from rag_constructor.plugins import PluginRegistry

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = ROOT / "specs/system/examples/scientific-pdf.system.json"


def load_example() -> dict:
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def by_code(result, code):
    return [d for d in result.diagnostics if d.code == code]


def test_compatible_example_has_no_capability_diagnostics() -> None:
    result = compile_system_spec(load_example())

    assert by_code(result, "INCOMPATIBLE_INDEX_KIND") == []
    assert by_code(result, "UNKNOWN_ARTIFACT_KIND") == []


def test_known_index_kind_conflict_is_fatal() -> None:
    spec = load_example()
    spec["indexes"]["main"]["artifact"]["kind"] = "sparse-vector-index/v1"

    result = compile_system_spec(spec)

    conflicts = by_code(result, "INCOMPATIBLE_INDEX_KIND")
    paths = {d.spec_path for d in conflicts}
    assert "$.indexes.main" in paths
    assert "$.pipelines.query" in paths
    assert all(d.severity == "error" for d in conflicts)
    assert result.ok is False


def test_unknown_artifact_kind_warns_but_is_allowed_in_open_mode() -> None:
    result = compile_system_spec(load_example(), registry=PluginRegistry())

    findings = by_code(result, "UNKNOWN_ARTIFACT_KIND")
    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert findings[0].spec_path == "$.indexes.main.artifact.kind"
    assert "dense-vector-index/v1" in findings[0].message
    assert result.ok is True


def test_unknown_artifact_kind_is_not_forbidden_in_strict_mode() -> None:
    spec = load_example()
    spec["validation"]["mode"] = "strict"

    result = compile_system_spec(spec, registry=PluginRegistry())

    findings = by_code(result, "UNKNOWN_ARTIFACT_KIND")
    assert len(findings) == 1
    assert findings[0].severity == "warning"
