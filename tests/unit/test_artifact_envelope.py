import pytest

from rag_constructor.domain.artifacts import Artifact, build_artifact


def test_artifact_id_is_derived_from_content() -> None:
    artifact = build_artifact(
        kind="chunk/v1",
        schema_version="1.0",
        payload={"chunk_id": "c1", "content": "text"},
        created_at="2026-12-16T10:00:00Z",
    )

    assert len(artifact.artifact_id) == 64
    assert artifact.kind == "chunk/v1"
    assert artifact.schema_version == "1.0"
    assert artifact.created_at == "2026-12-16T10:00:00Z"


def test_artifact_id_is_deterministic_and_ignores_created_at() -> None:
    payload = {"chunk_id": "c1", "content": "text"}
    first = build_artifact("chunk/v1", "1.0", payload, created_at="2026-12-16T10:00:00Z")
    second = build_artifact("chunk/v1", "1.0", payload, created_at="2027-01-01T00:00:00Z")

    assert first.artifact_id == second.artifact_id


def test_artifact_id_includes_kind_and_schema_version() -> None:
    payload = {"chunk_id": "c1"}
    base = build_artifact("chunk/v1", "1.0", payload)

    assert build_artifact("chunk/v1", "2.0", payload).artifact_id != base.artifact_id
    assert build_artifact("evidence/v1", "1.0", payload).artifact_id != base.artifact_id
    assert build_artifact("chunk/v1", "1.0", {"chunk_id": "c2"}).artifact_id != base.artifact_id


def test_artifact_roundtrips_through_dict() -> None:
    artifact = build_artifact(
        kind="chunk/v1",
        schema_version="1.0",
        payload={"chunk_id": "c1", "content": "text"},
        created_at="2026-12-16T10:00:00Z",
    )

    restored = Artifact.from_dict(artifact.to_dict())

    assert restored == artifact


def test_kind_must_be_versioned() -> None:
    with pytest.raises(ValueError, match="kind"):
        build_artifact("chunk", "1.0", {})
