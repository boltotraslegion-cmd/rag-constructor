import pytest

from rag_constructor.domain.artifacts import Evidence, build_evidence, scientific_provenance


def make_provenance() -> dict:
    return scientific_provenance(
        source_document_id="doc-1",
        source_pdf="corpus/paper.pdf",
        chunk_id="doc-1#chunk-3",
        page_range=[3, 4],
        section_path=["1", "Introduction"],
    )


def test_scientific_provenance_requires_minimum_fields() -> None:
    provenance = make_provenance()

    assert provenance["source_document_id"] == "doc-1"
    assert provenance["source_pdf"] == "corpus/paper.pdf"
    assert provenance["chunk_id"] == "doc-1#chunk-3"
    assert provenance["page_range"] == [3, 4]
    assert provenance["section_path"] == ["1", "Introduction"]


def test_scientific_provenance_marks_extracted_metadata_origin() -> None:
    provenance = scientific_provenance(
        source_document_id="doc-1",
        source_pdf="corpus/paper.pdf",
        chunk_id="doc-1#chunk-3",
        page_range=[3, 4],
        metadata_origin="extracted",
    )

    assert provenance["metadata_origin"] == "extracted"


def test_scientific_provenance_rejects_missing_chunk_id() -> None:
    with pytest.raises(ValueError, match="chunk_id"):
        scientific_provenance(
            source_document_id="doc-1",
            source_pdf="corpus/paper.pdf",
            chunk_id="",
            page_range=[3, 4],
        )


def test_evidence_has_stable_content_derived_id() -> None:
    first = build_evidence(kind="text-chunk/v1", payload={"text": "abc"}, provenance=make_provenance())
    second = build_evidence(kind="text-chunk/v1", payload={"text": "abc"}, provenance=make_provenance())

    assert first.evidence_id == second.evidence_id
    assert len(first.evidence_id) == 64


def test_evidence_id_changes_with_content() -> None:
    base = build_evidence(kind="text-chunk/v1", payload={"text": "abc"}, provenance=make_provenance())

    other_payload = build_evidence(kind="text-chunk/v1", payload={"text": "xyz"}, provenance=make_provenance())
    other_kind = build_evidence(kind="graph-path/v1", payload={"text": "abc"}, provenance=make_provenance())

    assert other_payload.evidence_id != base.evidence_id
    assert other_kind.evidence_id != base.evidence_id


def test_evidence_carries_scores_and_relations() -> None:
    evidence = build_evidence(
        kind="text-chunk/v1",
        payload={"text": "abc"},
        provenance=make_provenance(),
        scores={"retrieval": {"score": 0.91, "rank": 1}},
        relations=[{"type": "same_document", "target": "doc-1"}],
    )

    assert evidence.scores["retrieval"]["rank"] == 1
    assert evidence.relations[0]["type"] == "same_document"


def test_evidence_roundtrips_through_dict() -> None:
    evidence = build_evidence(
        kind="text-chunk/v1",
        payload={"text": "abc"},
        provenance=make_provenance(),
        scores={"retrieval": {"score": 0.91, "rank": 1}},
    )

    assert Evidence.from_dict(evidence.to_dict()) == evidence


def test_evidence_kind_must_be_versioned() -> None:
    with pytest.raises(ValueError, match="kind"):
        build_evidence(kind="text-chunk", payload={}, provenance=make_provenance())
