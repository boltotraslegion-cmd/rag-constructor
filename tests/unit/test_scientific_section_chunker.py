"""ScientificSectionChunker: section-aware chunking with provenance (P0.5)."""

from rag_constructor.domain.artifacts import normalized_document
from rag_constructor.execution import ExecutionContext
from rag_constructor.scientific_profile.chunker import ScientificSectionChunker

NORMALIZER_IDENTITY = {
    "plugin": "scientific-article-normalizer",
    "version": "0.1.0",
    "params": {},
}


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_document(sections):
    return normalized_document(
        parsed_artifact_id="parsed-1",
        source_artifact_id="src-1",
        normalizer=NORMALIZER_IDENTITY,
        sections=sections,
    )


def paragraph(text: str, page: int) -> dict:
    return {"kind": "paragraph", "text": text, "page": page}


def test_short_section_yields_single_chunk_with_provenance() -> None:
    document = make_document(
        [
            {
                "path": ["Methods", "Setup"],
                "blocks": [paragraph("We simulated ideal gases.", 2)],
            }
        ]
    )

    chunks = list(ScientificSectionChunker(max_tokens=100).chunk(document, make_ctx()))

    assert len(chunks) == 1
    (chunk,) = chunks
    assert chunk.kind == "chunk/v1"
    assert chunk.payload["document_id"] == document.artifact_id
    assert chunk.payload["content"] == "We simulated ideal gases."
    assert chunk.payload["section_path"] == ["Methods", "Setup"]
    assert chunk.payload["page_range"] == [2, 2]
    assert chunk.payload["chunker_fingerprint"]
    assert chunk.payload["chunk_id"]


def test_long_section_splits_into_overlapping_chunks() -> None:
    words = " ".join(f"w{i}" for i in range(25))
    document = make_document(
        [{"path": ["Body"], "blocks": [paragraph(words, 5)]}]
    )

    chunks = list(
        ScientificSectionChunker(max_tokens=10, overlap_tokens=4).chunk(
            document, make_ctx()
        )
    )

    contents = [c.payload["content"].split() for c in chunks]
    assert [len(c) for c in contents] == [10, 10, 10, 7]
    for previous, following in zip(contents, contents[1:]):
        assert previous[-4:] == following[:4]
    assert all(
        c.payload["source_span"]["section_path"] == ["Body"] for c in chunks
    )


def test_chunk_page_range_comes_from_contributing_block_pages() -> None:
    document = make_document(
        [
            {
                "path": ["Body"],
                "blocks": [
                    paragraph("alpha beta gamma", 3),
                    paragraph("delta epsilon zeta", 4),
                ],
            }
        ]
    )

    chunks = list(
        ScientificSectionChunker(max_tokens=3, overlap_tokens=0).chunk(
            document, make_ctx()
        )
    )

    assert [c.payload["page_range"] for c in chunks] == [[3, 3], [4, 4]]


def test_chunk_never_crosses_section_boundary() -> None:
    document = make_document(
        [
            {"path": ["Intro"], "blocks": [paragraph("one two", 1)]},
            {"path": ["Body"], "blocks": [paragraph("three four", 2)]},
        ]
    )

    chunks = list(
        ScientificSectionChunker(max_tokens=100).chunk(document, make_ctx())
    )

    assert [c.payload["content"] for c in chunks] == ["one two", "three four"]
    assert [c.payload["section_path"] for c in chunks] == [["Intro"], ["Body"]]


def test_chunk_ids_and_fingerprint_are_reproducible() -> None:
    document = make_document(
        [{"path": ["Body"], "blocks": [paragraph("one two three", 1)]}]
    )

    first = [c.to_dict() for c in ScientificSectionChunker(max_tokens=10, overlap_tokens=0).chunk(document, make_ctx())]
    second = [c.to_dict() for c in ScientificSectionChunker(max_tokens=10, overlap_tokens=0).chunk(document, make_ctx())]

    assert first == second
    assert [c["payload"]["chunk_id"] for c in first][0].startswith(document.artifact_id)


def test_source_span_carries_source_pdf_from_document_metadata() -> None:
    document = normalized_document(
        parsed_artifact_id="parsed-1",
        source_artifact_id="src-1",
        normalizer=NORMALIZER_IDENTITY,
        sections=[{"path": ["Body"], "blocks": [paragraph("one two", 1)]}],
        metadata={"source_pdf": "corpus/paper.pdf"},
    )

    (chunk,) = list(
        ScientificSectionChunker(max_tokens=100).chunk(document, make_ctx())
    )

    assert chunk.payload["source_span"]["source_pdf"] == "corpus/paper.pdf"
