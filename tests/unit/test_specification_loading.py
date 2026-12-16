import pytest

from rag_constructor.specification import SpecLoadError, load_system_spec
from rag_constructor.specification.index import build_reference_index


def test_loads_mapping_as_independent_copy(example_spec) -> None:
    loaded = load_system_spec(example_spec)

    assert loaded == example_spec
    assert loaded is not example_spec
    loaded["components"].clear()
    assert example_spec["components"]


def test_loads_json_file(tmp_path) -> None:
    path = tmp_path / "spec.system.json"
    path.write_text('{"spec_version": "0.1"}', encoding="utf-8")

    assert load_system_spec(path) == {"spec_version": "0.1"}
    assert load_system_spec(str(path)) == {"spec_version": "0.1"}


def test_missing_file_is_a_load_error_with_code(tmp_path) -> None:
    with pytest.raises(SpecLoadError) as excinfo:
        load_system_spec(tmp_path / "no_such_file.json")

    assert excinfo.value.code == "SPEC_NOT_FOUND"


def test_invalid_json_is_a_load_error_with_code(tmp_path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(SpecLoadError) as excinfo:
        load_system_spec(path)

    assert excinfo.value.code == "SPEC_INVALID_JSON"


def test_non_object_json_is_a_load_error(tmp_path) -> None:
    path = tmp_path / "array.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(SpecLoadError) as excinfo:
        load_system_spec(path)

    assert excinfo.value.code == "SPEC_NOT_A_MAPPING"


def test_reference_index_partitions_resolved_and_unresolved(example_spec) -> None:
    example_spec["pipelines"]["query"]["config"]["generator"] = {"component": "ghost"}
    example_spec["pipelines"]["search"]["config"]["index"] = {"index": "ghost_index"}

    index = build_reference_index(example_spec)

    unresolved_paths = {ref.path for ref in index.unresolved}
    assert ("pipelines", "query", "config", "generator") in unresolved_paths
    assert ("pipelines", "search", "config", "index") in unresolved_paths
    assert all(
        ref.path not in unresolved_paths
        for ref in index.resolved
        if ref.kind == "component"
    )
    found = index.find("component", ("pipelines", "query", "config", "retriever"))
    assert found is not None
    assert found.target in example_spec["components"]


def test_reference_index_builds_component_graph(example_spec) -> None:
    example_spec["components"]["search_retriever"]["config"]["helper"] = {"component": "query_retriever"}

    index = build_reference_index(example_spec)

    assert "query_retriever" in index.component_graph["search_retriever"]
