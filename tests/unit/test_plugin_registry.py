import pytest

from rag_constructor.plugins import PluginDescriptor, PluginRegistry


def make_descriptor(name: str = "dense-vector-retriever", version: str = "0.1.0") -> PluginDescriptor:
    return PluginDescriptor(
        name=name,
        version=version,
        contract="retriever",
        produces=("retrieval-result/v1",),
        consumes=("dense-vector-index/v1",),
    )


def test_registered_descriptor_is_found_by_name_and_version() -> None:
    registry = PluginRegistry()
    descriptor = make_descriptor()

    registry.register(descriptor)

    assert registry.find("dense-vector-retriever", "0.1.0") is descriptor


def test_unknown_plugin_returns_none() -> None:
    registry = PluginRegistry()

    assert registry.find("missing-plugin", "0.1.0") is None


def test_known_name_with_unregistered_version_returns_none_but_name_is_known() -> None:
    registry = PluginRegistry()
    registry.register(make_descriptor())

    assert registry.find("dense-vector-retriever", "9.9.9") is None
    assert registry.knows_name("dense-vector-retriever") is True
    assert registry.knows_name("other-plugin") is False


def test_duplicate_name_version_registration_is_rejected() -> None:
    registry = PluginRegistry()
    registry.register(make_descriptor())

    with pytest.raises(ValueError, match="dense-vector-retriever"):
        registry.register(make_descriptor())


def test_default_registry_knows_standard_poc_plugins() -> None:
    from rag_constructor.plugins import default_registry

    registry = default_registry()

    assert registry.find("standard-query-pipeline", "0.1.0") is not None
    assert registry.find("standard-index-builder", "0.1.0") is not None
    assert registry.find("dense-vector-retriever", "0.1.0") is not None
