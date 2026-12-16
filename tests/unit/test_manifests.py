from rag_constructor.domain.artifacts import BuildManifest, IndexManifest, RunManifest


def make_build_manifest() -> BuildManifest:
    return BuildManifest(
        build_id="build-001",
        build_hash="a" * 64,
        resolved_spec_ref="resolved-system-spec.json",
        plugin_lock=("standard-query-pipeline@0.1.0", "kimi-chat-generator@0.1.0"),
        environment_fingerprint={"python": "3.13", "platform": "win32"},
        warnings=[{"code": "UNKNOWN_PLUGIN", "status": "open"}],
    )


def test_build_manifest_roundtrips_through_dict() -> None:
    manifest = make_build_manifest()

    restored = BuildManifest.from_dict(manifest.to_dict())

    assert restored == manifest


def test_build_manifest_plugin_lock_is_sorted() -> None:
    manifest = make_build_manifest()

    assert manifest.to_dict()["plugin_lock"] == sorted(manifest.plugin_lock)


def test_index_manifest_records_built_parameters() -> None:
    manifest = IndexManifest(
        index_id="main",
        artifact_kind="dense-vector-index/v1",
        corpus_refs=["f" * 64],
        representation_refs=["e" * 64],
        backend={"plugin": "qdrant-local-backend", "version": "0.1.0"},
        capabilities={"distance": "cosine", "embedding_dimension": 2560},
        embedding_fingerprint="ollama-embedding@0.1.0#qwen3-embedding:4b",
        build_config_hash="b" * 64,
    )

    restored = IndexManifest.from_dict(manifest.to_dict())

    assert restored == manifest
    assert restored.capabilities["embedding_dimension"] == 2560


def test_run_manifest_links_build_pipeline_and_artifacts() -> None:
    manifest = RunManifest(
        run_id="run-2026-12-16-001",
        build_id="build-001",
        pipeline={"name": "query", "plugin": "standard-query-pipeline", "version": "0.1.0"},
        resolved_config_hash="a" * 64,
        index_ids=["main"],
        timings={"retrieve_ms": 12.5, "generate_ms": 840.0},
        artifact_refs=["c" * 64],
        diagnostics=[{"code": "NoResults", "severity": "info"}],
    )

    restored = RunManifest.from_dict(manifest.to_dict())

    assert restored == manifest
    assert restored.timings["generate_ms"] == 840.0


def test_manifests_serialize_to_json_files(tmp_path) -> None:
    manifest = make_build_manifest()
    path = tmp_path / "build-manifest.json"

    manifest.save(path)
    restored = BuildManifest.load(path)

    assert restored == manifest
