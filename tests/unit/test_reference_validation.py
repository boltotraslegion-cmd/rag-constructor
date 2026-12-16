from rag_constructor.compiler import compile_system_spec


def ref_errors(result, code):
    return [d for d in result.diagnostics if d.code == code]


def test_valid_example_has_no_reference_errors(example_spec) -> None:
    result = compile_system_spec(example_spec)

    assert ref_errors(result, "UNRESOLVED_COMPONENT_REF") == []
    assert ref_errors(result, "UNRESOLVED_INDEX_REF") == []


def test_missing_component_in_pipeline_config_is_an_error(example_spec) -> None:
    example_spec["pipelines"]["query"]["config"]["generator"] = {"component": "no_such_generator"}

    result = compile_system_spec(example_spec)

    errors = ref_errors(result, "UNRESOLVED_COMPONENT_REF")
    assert len(errors) == 1
    assert errors[0].severity == "error"
    assert errors[0].spec_path == "$.pipelines.query.config.generator"
    assert "no_such_generator" in errors[0].message
    assert errors[0].suggestions
    assert result.ok is False


def test_missing_index_reference_is_an_error(example_spec) -> None:
    example_spec["pipelines"]["search"]["config"]["index"] = {"index": "archive"}

    result = compile_system_spec(example_spec)

    errors = ref_errors(result, "UNRESOLVED_INDEX_REF")
    assert len(errors) == 1
    assert errors[0].spec_path == "$.pipelines.search.config.index"
    assert "archive" in errors[0].message


def test_nested_refs_inside_plugin_config_are_checked(example_spec) -> None:
    example_spec["components"]["main_index_builder"]["config"]["chunker"] = {"component": "ghost_chunker"}

    result = compile_system_spec(example_spec)

    errors = ref_errors(result, "UNRESOLVED_COMPONENT_REF")
    assert len(errors) == 1
    assert errors[0].spec_path == "$.components.main_index_builder.config.chunker"


def test_disabled_reranker_is_not_a_reference(example_spec) -> None:
    example_spec["pipelines"]["query"]["config"]["reranker"] = None

    result = compile_system_spec(example_spec)

    assert ref_errors(result, "UNRESOLVED_COMPONENT_REF") == []


def test_index_builder_reference_is_checked(example_spec) -> None:
    example_spec["indexes"]["main"]["builder"] = {"component": "ghost_builder"}

    result = compile_system_spec(example_spec)

    errors = ref_errors(result, "UNRESOLVED_COMPONENT_REF")
    assert len(errors) == 1
    assert errors[0].spec_path == "$.indexes.main.builder"


def test_component_reference_cycle_is_an_error(example_spec) -> None:
    example_spec["components"]["search_retriever"]["config"]["helper"] = {"component": "query_retriever"}
    example_spec["components"]["query_retriever"]["config"]["helper"] = {"component": "search_retriever"}

    result = compile_system_spec(example_spec)

    errors = ref_errors(result, "REFERENCE_CYCLE")
    assert len(errors) == 1
    assert errors[0].severity == "error"
    assert "search_retriever" in errors[0].message
    assert "query_retriever" in errors[0].message
