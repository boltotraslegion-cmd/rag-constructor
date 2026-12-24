"""DocumentGroupedSearchPresenter: groups ranked candidates per document (P0.7).

The presenter is the declared document-grouped-search-presenter plugin:
it turns a flat ranked candidate list into a document-grouped user
presentation without dropping scores or provenance.
"""

from rag_constructor.domain.artifacts import (
    Query,
    build_evidence,
    retrieval_result,
    scientific_provenance,
)
from rag_constructor.execution import ExecutionContext
from rag_constructor.presenters import DocumentGroupedSearchPresenter


def make_evidence(document_id: str, chunk_id: str, score: float):
    return build_evidence(
        kind="text-chunk/v1",
        payload={"text": f"Text of {chunk_id}."},
        provenance=scientific_provenance(
            source_document_id=document_id,
            source_pdf=f"corpus/{document_id}.pdf",
            chunk_id=chunk_id,
            page_range=[1, 3],
            section_path=["Intro"],
        ),
        scores={"retrieval_score": score},
    )


def present(presenter, candidates):
    retrieval = retrieval_result(
        candidates=candidates,
        retriever={"plugin": "fake-retriever", "version": "0.0.1"},
        index_id="main",
        query_hash="hash",
    )
    ctx = ExecutionContext(run_id="run-1", build_id="build-1")
    return presenter.present(Query(text="entropy"), retrieval, ctx)


def test_groups_candidates_by_document_preserving_rank_order() -> None:
    candidates = [
        make_evidence("doc-1", "c1", 0.9),
        make_evidence("doc-2", "c2", 0.8),
        make_evidence("doc-1", "c3", 0.7),
    ]

    presented = present(DocumentGroupedSearchPresenter(), candidates)

    assert [doc["document_id"] for doc in presented["results"]] == ["doc-1", "doc-2"]
    first, second = presented["results"]
    assert first["source_pdf"] == "corpus/doc-1.pdf"
    assert [chunk["chunk_id"] for chunk in first["chunks"]] == ["c1", "c3"]
    assert first["chunks"][0]["scores"]["retrieval_score"] == 0.9
    assert first["chunks"][0]["page_range"] == [1, 3]
    assert [chunk["chunk_id"] for chunk in second["chunks"]] == ["c2"]


def test_respects_document_and_chunk_limits() -> None:
    candidates = [
        make_evidence("doc-1", "c1", 0.9),
        make_evidence("doc-1", "c2", 0.8),
        make_evidence("doc-1", "c3", 0.7),
        make_evidence("doc-2", "c4", 0.6),
        make_evidence("doc-3", "c5", 0.5),
    ]
    presenter = DocumentGroupedSearchPresenter(
        max_documents=2, max_chunks_per_document=1
    )

    presented = present(presenter, candidates)

    assert len(presented["results"]) == 2
    assert presented["results"][0]["document_id"] == "doc-1"
    assert [chunk["chunk_id"] for chunk in presented["results"][0]["chunks"]] == ["c1"]
    assert presented["presentation"]["documents_returned"] == 2


def test_empty_candidates_yield_empty_result() -> None:
    presented = present(DocumentGroupedSearchPresenter(), [])

    assert presented["results"] == []
    assert presented["presentation"]["documents_returned"] == 0
