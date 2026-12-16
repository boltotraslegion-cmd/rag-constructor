"""Search and query pipelines use independent retrieval configurations
without hidden shared state (architecture section 3.4, acceptance 4)."""

from rag_constructor.domain.artifacts import (
    GenerationResult,
    Query,
    build_evidence,
    built_context,
    retrieval_result,
    scientific_provenance,
)
from rag_constructor.execution import ExecutionContext
from rag_constructor.runtime import StandardQueryPipeline, StandardSearchPipeline


def make_evidence(chunk_id: str, score: float):
    return build_evidence(
        kind="text-chunk/v1",
        payload={"text": f"Text of {chunk_id}."},
        provenance=scientific_provenance(
            source_document_id="doc-1",
            source_pdf="corpus/doc-1.pdf",
            chunk_id=chunk_id,
            page_range=[1, 2],
        ),
        scores={"retrieval_score": score},
    )


POOL = [make_evidence(f"chunk-{i}", score=1.0 - i * 0.1) for i in range(1, 6)]


class TopKRetriever:
    """Stands in for 'dense-vector-retriever' instances with own top_k."""

    def __init__(self, top_k: int) -> None:
        self.top_k = top_k

    def retrieve(self, query: Query, ctx: ExecutionContext):
        return retrieval_result(
            candidates=POOL[: self.top_k],
            retriever={
                "plugin": "dense-vector-retriever",
                "version": "0.1.0",
                "params": {"top_k": self.top_k},
            },
            index_id="main",
            query_hash=query.query_hash,
        )


class FlatPresenter:
    def present(self, query: Query, retrieval, ctx: ExecutionContext) -> dict:
        return {
            "results": [
                {"chunk_id": c.provenance["chunk_id"]} for c in retrieval.candidates
            ],
            "presentation": {"grouping": "flat"},
        }


class PassThroughContextBuilder:
    def build(self, query: Query, retrieval, ctx: ExecutionContext):
        return built_context(
            text="context",
            evidence_ids=[c.evidence_id for c in retrieval.candidates],
            selection_policy={},
        )


class EchoGenerator:
    def __init__(self) -> None:
        self.seen_context = None

    def generate(self, context, ctx: ExecutionContext) -> GenerationResult:
        self.seen_context = context
        return GenerationResult(
            text="answer",
            model={"plugin": "fake-generator", "version": "0.0.1"},
            params={},
            usage={},
            citations=[],
        )


def test_search_and_query_use_independent_retrieval_configuration() -> None:
    search = StandardSearchPipeline(
        name="search",
        version="0.1.0",
        retriever=TopKRetriever(top_k=5),
        presenter=FlatPresenter(),
    )
    generator = EchoGenerator()
    query_pipeline = StandardQueryPipeline(
        name="query",
        version="0.1.0",
        retriever=TopKRetriever(top_k=2),
        context_builder=PassThroughContextBuilder(),
        generator=generator,
    )

    search_result = search.run(
        Query(text="entropy of mixing"), ExecutionContext(run_id="run-s", build_id="b")
    )
    answer = query_pipeline.run(
        Query(text="entropy of mixing"), ExecutionContext(run_id="run-q", build_id="b")
    )

    assert len(search_result.results) == 5
    assert search_result.provenance["retriever"]["params"]["top_k"] == 5
    assert len(answer.evidence_refs) == 2
    assert len(generator.seen_context.evidence_ids) == 2
