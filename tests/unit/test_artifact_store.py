import pytest

from rag_constructor.domain.artifacts import build_artifact
from rag_constructor.storage import ArtifactStore


def make_artifact(chunk_id: str = "c1"):
    return build_artifact(
        kind="chunk/v1",
        schema_version="1.0",
        payload={"chunk_id": chunk_id, "content": "text"},
        created_at="2026-12-16T10:00:00Z",
    )


def test_put_then_get_roundtrips_artifact(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "store")
    artifact = make_artifact()

    artifact_id = store.put(artifact)
    restored = store.get(artifact_id)

    assert artifact_id == artifact.artifact_id
    assert restored == artifact


def test_has_reports_presence(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "store")
    artifact = make_artifact()

    assert store.has(artifact.artifact_id) is False
    store.put(artifact)
    assert store.has(artifact.artifact_id) is True


def test_get_missing_artifact_raises_key_error(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "store")

    with pytest.raises(KeyError):
        store.get("0" * 64)


def test_put_is_idempotent_for_same_content(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "store")
    artifact = make_artifact()

    first = store.put(artifact)
    second = store.put(artifact)

    assert first == second
    assert store.get(first) == artifact


def test_store_persists_across_instances(tmp_path) -> None:
    root = tmp_path / "store"
    artifact = make_artifact()
    ArtifactStore(root).put(artifact)

    reopened = ArtifactStore(root)

    assert reopened.has(artifact.artifact_id)
    assert reopened.get(artifact.artifact_id) == artifact
