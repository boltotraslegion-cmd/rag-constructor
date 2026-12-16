import json

from rag_constructor.compiler import compile_system_spec


def test_valid_spec_resolves_with_sha256_build_hash(example_spec) -> None:
    result = compile_system_spec(example_spec)

    assert result.ok is True
    assert result.resolved is not None
    assert len(result.resolved.build_hash) == 64
    int(result.resolved.build_hash, 16)


def test_build_hash_is_reproducible(example_spec_factory) -> None:
    first = compile_system_spec(example_spec_factory())
    second = compile_system_spec(example_spec_factory())

    assert first.resolved.build_hash == second.resolved.build_hash


def test_build_hash_does_not_depend_on_key_order(example_spec) -> None:
    reordered = json.loads(json.dumps(example_spec))
    reordered["components"] = dict(reversed(list(example_spec["components"].items())))
    reordered["pipelines"] = dict(reversed(list(example_spec["pipelines"].items())))

    result = compile_system_spec(reordered)

    assert result.resolved.build_hash == compile_system_spec(example_spec).resolved.build_hash


def test_semantic_change_changes_build_hash(example_spec_factory) -> None:
    baseline = compile_system_spec(example_spec_factory())
    changed = example_spec_factory()
    changed["components"]["query_retriever"]["config"]["top_k"] = 99

    result = compile_system_spec(changed)

    assert result.resolved.build_hash != baseline.resolved.build_hash


def minimal_spec() -> dict:
    return {
        "spec_version": "0.1",
        "product": {"name": "minimal", "version": "0.1.0"},
        "validation": {"mode": "open"},
        "components": {
            "builder": {"plugin": "standard-index-builder", "version": "0.1.0"},
        },
        "indexes": {
            "main": {
                "builder": {"component": "builder"},
                "artifact": {"kind": "dense-vector-index/v1"},
            },
        },
        "pipelines": {
            "search": {"plugin": "standard-search-pipeline", "version": "0.1.0"},
        },
    }


def test_omitted_optional_defaults_hash_the_same_as_explicit_ones() -> None:
    omitted = compile_system_spec(minimal_spec())

    explicit = minimal_spec()
    explicit["components"]["builder"]["config"] = {}
    explicit["pipelines"]["search"]["config"] = {}
    explicit["indexes"]["main"]["artifact"]["params"] = {}
    explicit_result = compile_system_spec(explicit)

    assert omitted.ok is True
    assert omitted.resolved.build_hash == explicit_result.resolved.build_hash


def test_canonical_json_roundtrips_to_identical_hash(example_spec) -> None:
    result = compile_system_spec(example_spec)

    reparsed = json.loads(result.resolved.canonical_json)
    recompiled = compile_system_spec(reparsed)

    assert recompiled.resolved.build_hash == result.resolved.build_hash


def test_plugin_lock_is_sorted_and_covers_components_and_pipelines(example_spec) -> None:
    result = compile_system_spec(example_spec)

    lock = result.resolved.plugin_lock
    assert lock == tuple(sorted(lock))
    assert "standard-query-pipeline@0.1.0" in lock
    assert "standard-search-pipeline@0.1.0" in lock
    assert "kimi-chat-generator@0.1.0" in lock
    assert len(lock) == len(set(lock))
