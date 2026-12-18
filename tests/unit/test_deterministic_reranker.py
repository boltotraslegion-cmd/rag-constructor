"""DeterministicOverlapReranker: offline test reranker (P0.6).

Re-scores candidates by query/text token overlap; original retrieval
scores must be preserved (acceptance scenario 3).
"""

from rag_constructor.adapters.rerankers import DeterministicOverlapReranker
from rag_constructor.domain.artifacts import build_evidence, scientific_provenance, Query
from rag_constructor.execution import ExecutionContext


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_evidence(chunk_id: str, text: str, score: float):
    return build_evidence(
        kind="text-chunk/v1",
        payload={"text": text},
        provenance=scientific_provenance(
            source_document_id="doc-1",
            source_pdf="corpus/doc.pdf",
            chunk_id=chunk_id,
            page_range=[1, 1],
        ),
        scores={"retrieval_score": score},
    )


def test_reranks_by_query_token_overlap_and_preserves_retrieval_scores() -> None:
    candidates = [
        make_evidence("c1", "unrelated chemistry topic", 0.95),
        make_evidence("c2", "entropy of mixing gases", 0.50),
    ]

    reranked = DeterministicOverlapReranker().rerank(
        Query(text="entropy of mixing"), candidates, make_ctx()
    )

    assert [e.provenance["chunk_id"] for e in reranked] == ["c2", "c1"]
    assert reranked[0].scores["retrieval_score"] == 0.50
    assert reranked[0].scores["rerank_score"] > reranked[1].scores["rerank_score"]
    assert [e.scores["rerank_rank"] for e in reranked] == [1, 2]


def test_top_n_truncates_after_reranking() -> None:
    candidates = [
        make_evidence("c1", "entropy entropy entropy", 0.9),
        make_evidence("c2", "entropy", 0.8),
        make_evidence("c3", "nothing relevant", 0.7),
    ]

    reranked = DeterministicOverlapReranker(top_n=2).rerank(
        Query(text="entropy"), candidates, make_ctx()
    )

    assert [e.provenance["chunk_id"] for e in reranked] == ["c1", "c2"]


def test_reranking_is_deterministic_for_ties() -> None:
    candidates = [
        make_evidence("c1", "same words here", 0.9),
        make_evidence("c2", "same words here", 0.8),
    ]

    first = [e.provenance["chunk_id"] for e in DeterministicOverlapReranker().rerank(Query(text="same words"), candidates, make_ctx())]
    second = [e.provenance["chunk_id"] for e in DeterministicOverlapReranker().rerank(Query(text="same words"), candidates, make_ctx())]

    assert first == second == ["c1", "c2"]
