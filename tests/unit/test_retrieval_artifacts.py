"""Query-path exchange artifacts: Query, RetrievalResult, SearchResult, Answer (section 5)."""

import pytest

from rag_constructor.domain.artifacts import (
    Answer,
    BuiltContext,
    GenerationResult,
    Query,
    RetrievalResult,
    SearchResult,
    build_evidence,
    built_context,
    retrieval_result,
    scientific_provenance,
)


def make_evidence(chunk_id: str = "chunk-1"):
    return build_evidence(
        kind="text-chunk/v1",
        payload={"text": "Some chunk text."},
        provenance=scientific_provenance(
            source_document_id="doc-1",
            source_pdf="corpus/doc-1.pdf",
            chunk_id=chunk_id,
            page_range=[3, 3],
        ),
        scores={"retrieval_score": 0.9, "retrieval_rank": 1},
    )


def test_query_hash_is_stable_for_same_content() -> None:
    first = Query(text="What is the entropy of mixing?", language="en")
    second = Query(text="What is the entropy of mixing?", language="en")

    assert first.query_hash == second.query_hash


def test_query_hash_changes_with_text() -> None:
    first = Query(text="What is the entropy of mixing?")
    other = Query(text="What is the Gibbs energy of mixing?")

    assert first.query_hash != other.query_hash


def test_query_requires_non_empty_text() -> None:
    with pytest.raises(ValueError, match="text"):
        Query(text="")


def test_retrieval_result_carries_candidates_identity_and_query_hash() -> None:
    evidence = make_evidence()

    result = retrieval_result(
        candidates=[evidence],
        retriever={"plugin": "dense-vector-retriever", "version": "0.1.0", "params": {"top_k": 5}},
        index_id="main",
        query_hash="abc123",
    )

    assert isinstance(result, RetrievalResult)
    assert result.candidates == [evidence]
    assert result.index_id == "main"
    assert result.query_hash == "abc123"
    assert result.retriever["plugin"] == "dense-vector-retriever"


def test_retrieval_result_requires_plugin_identity() -> None:
    with pytest.raises(ValueError, match="version"):
        retrieval_result(
            candidates=[],
            retriever={"plugin": "dense-vector-retriever"},
            index_id="main",
            query_hash="abc123",
        )


def make_answer(**overrides) -> Answer:
    fields = {
        "text": "The entropy of mixing is positive.",
        "citations": [{"evidence_id": "ev-1", "quote": "..."}],
        "evidence_refs": ["ev-1"],
        "insufficiency": "none",
        "pipeline": {"plugin": "standard-query-pipeline", "version": "0.1.0", "name": "query"},
    }
    fields.update(overrides)
    return Answer(**fields)


def test_answer_accepts_known_insufficiency_statuses() -> None:
    for status in ("none", "no_results", "insufficient_evidence"):
        assert make_answer(insufficiency=status).insufficiency == status


def test_answer_rejects_unknown_insufficiency_status() -> None:
    with pytest.raises(ValueError, match="insufficiency"):
        make_answer(insufficiency="error")


def test_built_context_hash_is_stable_for_same_content() -> None:
    first = built_context(
        text="Evidence: ...",
        evidence_ids=["ev-1", "ev-2"],
        selection_policy={"max_context_tokens": 6000},
        token_budget=6000,
    )
    second = built_context(
        text="Evidence: ...",
        evidence_ids=["ev-1", "ev-2"],
        selection_policy={"max_context_tokens": 6000},
        token_budget=6000,
    )

    assert isinstance(first, BuiltContext)
    assert first.context_hash == second.context_hash


def test_generation_result_requires_model_identity() -> None:
    with pytest.raises(ValueError, match="model"):
        GenerationResult(
            text="answer",
            model={},
            params={},
            usage={},
            citations=[],
        )


def test_search_result_carries_results_presentation_and_pipeline() -> None:
    result = SearchResult(
        results=[{"document_id": "doc-1", "chunks": []}],
        presentation={"grouping": "by-document", "max_documents": 10},
        pipeline={"plugin": "standard-search-pipeline", "version": "0.1.0", "name": "search"},
        provenance={"index_id": "main", "query_hash": "abc123"},
    )

    assert result.results[0]["document_id"] == "doc-1"
    assert result.provenance["index_id"] == "main"
