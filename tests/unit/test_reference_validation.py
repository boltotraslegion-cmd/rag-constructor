import json
from pathlib import Path

from rag_constructor.compiler import compile_system_spec

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = ROOT / "specs/system/examples/scientific-pdf.system.json"


def load_example() -> dict:
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def ref_errors(result, code):
    return [d for d in result.diagnostics if d.code == code]


def test_valid_example_has_no_reference_errors() -> None:
    result = compile_system_spec(load_example())

    assert ref_errors(result, "UNRESOLVED_COMPONENT_REF") == []
    assert ref_errors(result, "UNRESOLVED_INDEX_REF") == []


def test_missing_component_in_pipeline_config_is_an_error() -> None:
    spec = load_example()
    spec["pipelines"]["query"]["config"]["generator"] = {"component": "no_such_generator"}

    result = compile_system_spec(spec)

    errors = ref_errors(result, "UNRESOLVED_COMPONENT_REF")
    assert len(errors) == 1
    assert errors[0].severity == "error"
    assert errors[0].spec_path == "$.pipelines.query.config.generator"
    assert "no_such_generator" in errors[0].message
    assert errors[0].suggestions
    assert result.ok is False


def test_missing_index_reference_is_an_error() -> None:
    spec = load_example()
    spec["pipelines"]["search"]["config"]["index"] = {"index": "archive"}

    result = compile_system_spec(spec)

    errors = ref_errors(result, "UNRESOLVED_INDEX_REF")
    assert len(errors) == 1
    assert errors[0].spec_path == "$.pipelines.search.config.index"
    assert "archive" in errors[0].message


def test_nested_refs_inside_plugin_config_are_checked() -> None:
    spec = load_example()
    spec["components"]["main_index_builder"]["config"]["chunker"] = {"component": "ghost_chunker"}

    result = compile_system_spec(spec)

    errors = ref_errors(result, "UNRESOLVED_COMPONENT_REF")
    assert len(errors) == 1
    assert errors[0].spec_path == "$.components.main_index_builder.config.chunker"


def test_disabled_reranker_is_not_a_reference() -> None:
    spec = load_example()
    spec["pipelines"]["query"]["config"]["reranker"] = None

    result = compile_system_spec(spec)

    assert ref_errors(result, "UNRESOLVED_COMPONENT_REF") == []


def test_index_builder_reference_is_checked() -> None:
    spec = load_example()
    spec["indexes"]["main"]["builder"] = {"component": "ghost_builder"}

    result = compile_system_spec(spec)

    errors = ref_errors(result, "UNRESOLVED_COMPONENT_REF")
    assert len(errors) == 1
    assert errors[0].spec_path == "$.indexes.main.builder"


def test_component_reference_cycle_is_an_error() -> None:
    spec = load_example()
    spec["components"]["search_retriever"]["config"]["helper"] = {"component": "query_retriever"}
    spec["components"]["query_retriever"]["config"]["helper"] = {"component": "search_retriever"}

    result = compile_system_spec(spec)

    errors = ref_errors(result, "REFERENCE_CYCLE")
    assert len(errors) == 1
    assert errors[0].severity == "error"
    assert "search_retriever" in errors[0].message
    assert "query_retriever" in errors[0].message
