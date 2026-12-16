import pytest

from rag_constructor.domain.artifacts import (
    chunk_artifact,
    parsed_document_artifact,
    source_document,
)


def test_source_document_carries_required_fields() -> None:
    artifact = source_document(
        source_id="doc-1",
        uri="corpus/paper.pdf",
        content_hash="ab" * 32,
        metadata={"title": "Paper", "language": "en"},
    )

    assert artifact.kind == "source-document/v1"
    assert artifact.payload["source_id"] == "doc-1"
    assert artifact.payload["uri"] == "corpus/paper.pdf"
    assert artifact.payload["content_hash"] == "ab" * 32
    assert artifact.payload["metadata"] == {"title": "Paper", "language": "en"}


def test_source_document_rejects_blank_identifiers() -> None:
    with pytest.raises(ValueError, match="source_id"):
        source_document(source_id="", uri="corpus/paper.pdf", content_hash="ab" * 32)


def test_parsed_document_links_source_and_parser_identity() -> None:
    artifact = parsed_document_artifact(
        source_artifact_id="f" * 64,
        parser={"plugin": "docling-pdf-parser", "version": "0.1.0", "params": {"ocr": False}},
        content={"sections": [{"title": "Intro", "text": "..."}]},
        provenance={"uri": "corpus/paper.pdf", "page_count": 12},
        raw_artifact_ref="docling://doc-1",
    )

    assert artifact.kind == "parsed-document/v1"
    assert artifact.payload["source_artifact_id"] == "f" * 64
    assert artifact.payload["parser"]["plugin"] == "docling-pdf-parser"
    assert artifact.payload["raw_artifact_ref"] == "docling://doc-1"


def test_parsed_document_requires_parser_identity() -> None:
    with pytest.raises(ValueError, match="parser"):
        parsed_document_artifact(
            source_artifact_id="f" * 64,
            parser={"plugin": "docling-pdf-parser"},
            content={},
            provenance={},
        )


def test_chunk_artifact_carries_provenance_and_fingerprint() -> None:
    artifact = chunk_artifact(
        document_id="doc-1",
        chunk_id="doc-1#chunk-3",
        content="The gradient of the loss...",
        section_path=["1", "Introduction"],
        page_range=[3, 4],
        source_span={"start": 120, "end": 480},
        chunker_fingerprint="scientific-section-chunker@0.1.0#deadbeef",
    )

    assert artifact.kind == "chunk/v1"
    assert artifact.payload["chunk_id"] == "doc-1#chunk-3"
    assert artifact.payload["page_range"] == [3, 4]
    assert artifact.payload["chunker_fingerprint"].startswith("scientific-section-chunker@")


def test_chunk_artifact_rejects_invalid_page_range() -> None:
    with pytest.raises(ValueError, match="page_range"):
        chunk_artifact(
            document_id="doc-1",
            chunk_id="doc-1#chunk-3",
            content="text",
            section_path=[],
            page_range=[5, 2],
            source_span={},
            chunker_fingerprint="fp",
        )
