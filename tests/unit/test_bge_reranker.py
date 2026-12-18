"""BgeCrossEncoderReranker: lazy FlagEmbedding dependency (P0.6).

Offline tests inject a fake cross-encoder through model_factory; the real
FlagEmbedding package is imported lazily and only in integration runs.
"""

import pytest

from rag_constructor.adapters.rerankers import BgeCrossEncoderReranker
from rag_constructor.domain.artifacts import Query, build_evidence, scientific_provenance
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import ResourceUnavailable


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


class FakeCrossEncoder:
    def __init__(self, scores) -> None:
        self._scores = scores
        self.seen_pairs = None

    def compute_score(self, pairs):
        self.seen_pairs = pairs
        return self._scores


def test_missing_flagembedding_is_structured_resource_unavailable() -> None:
    reranker = BgeCrossEncoderReranker()
    candidates = [make_evidence("c1", "text", 0.9)]

    with pytest.raises(ResourceUnavailable) as excinfo:
        reranker.rerank(Query(text="q"), candidates, make_ctx())

    assert excinfo.value.code == "BGE_RERANKER_UNAVAILABLE"


def test_cross_encoder_scores_drive_order_and_preserve_retrieval_scores() -> None:
    model = FakeCrossEncoder([0.1, 0.9])
    reranker = BgeCrossEncoderReranker(model_factory=lambda name: model)
    candidates = [
        make_evidence("c1", "entropy of mixing", 0.95),
        make_evidence("c2", "entropy definition", 0.50),
    ]

    reranked = reranker.rerank(Query(text="what is entropy"), candidates, make_ctx())

    assert [e.provenance["chunk_id"] for e in reranked] == ["c2", "c1"]
    assert model.seen_pairs == [
        ["what is entropy", "entropy of mixing"],
        ["what is entropy", "entropy definition"],
    ]
    assert reranked[0].scores["retrieval_score"] == 0.50
    assert reranked[0].scores["rerank_score"] == pytest.approx(0.9)
    assert [e.scores["rerank_rank"] for e in reranked] == [1, 2]


def test_top_n_limits_reranked_candidates() -> None:
    model = FakeCrossEncoder([0.3, 0.9, 0.6])
    reranker = BgeCrossEncoderReranker(top_n=2, model_factory=lambda name: model)
    candidates = [make_evidence(f"c{i}", f"text {i}", 0.5) for i in range(3)]

    reranked = reranker.rerank(Query(text="q"), candidates, make_ctx())

    assert [e.provenance["chunk_id"] for e in reranked] == ["c1", "c2"]
