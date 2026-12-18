"""NormalizedDocument artifact constructor (architecture section 5)."""

import pytest

from rag_constructor.domain.artifacts import normalized_document


def make_sections():
    return [
        {
            "path": ["Introduction"],
            "blocks": [{"kind": "paragraph", "text": "We study entropy.", "page": 1}],
        }
    ]


def test_builds_versioned_normalized_document() -> None:
    artifact = normalized_document(
        parsed_artifact_id="parsed-1",
        source_artifact_id="src-1",
        normalizer={"plugin": "scientific-article-normalizer", "version": "0.1.0", "params": {}},
        sections=make_sections(),
        metadata={"title": "On entropy"},
    )

    assert artifact.kind == "normalized-document/v1"
    assert artifact.payload["parsed_artifact_id"] == "parsed-1"
    assert artifact.payload["source_artifact_id"] == "src-1"
    assert artifact.payload["sections"] == make_sections()
    assert artifact.payload["metadata"] == {"title": "On entropy"}
    assert artifact.payload["excluded"] == []


def test_normalizer_identity_requires_plugin_version_params() -> None:
    with pytest.raises(ValueError, match="normalizer identity"):
        normalized_document(
            parsed_artifact_id="parsed-1",
            source_artifact_id="src-1",
            normalizer={"plugin": "scientific-article-normalizer", "version": "0.1.0"},
            sections=make_sections(),
        )


def test_excluded_sections_are_recorded_with_reason() -> None:
    artifact = normalized_document(
        parsed_artifact_id="parsed-1",
        source_artifact_id="src-1",
        normalizer={"plugin": "scientific-article-normalizer", "version": "0.1.0", "params": {}},
        sections=make_sections(),
        excluded=[{"path": ["References"], "reason": "bibliography"}],
    )

    assert artifact.payload["excluded"] == [
        {"path": ["References"], "reason": "bibliography"}
    ]


def test_artifact_id_is_content_addressed_and_reproducible() -> None:
    kwargs = dict(
        parsed_artifact_id="parsed-1",
        source_artifact_id="src-1",
        normalizer={"plugin": "scientific-article-normalizer", "version": "0.1.0", "params": {}},
        sections=make_sections(),
        metadata={"title": "On entropy"},
    )
    first = normalized_document(**kwargs)
    second = normalized_document(**kwargs)

    assert first.artifact_id == second.artifact_id
