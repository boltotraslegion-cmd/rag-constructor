"""P0.6 plugin descriptors are known to the compile-time registry."""


def test_registry_knows_p06_plugins() -> None:
    from rag_constructor.plugins.registry import default_registry

    registry = default_registry()

    expected = {
        "chroma-persistent-backend": "index_writer",
        "deterministic-overlap-reranker": "reranker",
        "fake-embedder": "representation_builder",
        "fake-generator": "generator",
    }
    for name, contract in expected.items():
        descriptor = registry.find(name, "0.1.0")
        assert descriptor is not None, f"missing descriptor for {name}"
        assert descriptor.contract == contract


def test_chroma_produces_same_index_kind_as_qdrant() -> None:
    from rag_constructor.plugins.registry import default_registry

    registry = default_registry()

    chroma = registry.find("chroma-persistent-backend", "0.1.0")
    qdrant = registry.find("qdrant-local-backend", "0.1.0")
    assert chroma.produces == qdrant.produces == ("dense-vector-index/v1",)
    assert chroma.consumes == qdrant.consumes == ("dense-representation/v1",)
