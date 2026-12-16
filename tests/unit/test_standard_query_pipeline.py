"""StandardQueryPipeline: retrieve -> optional rerank -> context -> generate
-> citation validation -> Answer (section 3.4)."""

import pytest

from rag_constructor.domain.artifacts import (
    Answer,
    GenerationResult,
    Query,
    build_evidence,
    built_context,
    retrieval_result,
    scientific_provenance,
)
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import (
    InsufficientEvidence,
    NoResults,
    RemoteServiceError,
)
from rag_constructor.runtime import StandardQueryPipeline


def make_evidence(chunk_id: str, score: float = 0.9):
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


class FakeRetriever:
    def __init__(self, candidates) -> None:
        self._candidates = candidates

    def retrieve(self, query: Query, ctx: ExecutionContext):
        return retrieval_result(
            candidates=self._candidates,
            retriever={"plugin": "fake-retriever", "version": "0.0.1"},
            index_id="main",
            query_hash=query.query_hash,
        )


class FakeContextBuilder:
    def build(self, query: Query, retrieval, ctx: ExecutionContext):
        return built_context(
            text="\n".join(c.payload["text"] for c in retrieval.candidates),
            evidence_ids=[c.evidence_id for c in retrieval.candidates],
            selection_policy={"citation_style": "evidence-ids"},
        )


class FakeGenerator:
    """Deterministic offline generator (acceptance scenario 9)."""

    def __init__(self, citations) -> None:
        self._citations = citations

    def generate(self, context, ctx: ExecutionContext) -> GenerationResult:
        return GenerationResult(
            text="The entropy of mixing is positive.",
            model={"plugin": "fake-generator", "version": "0.0.1"},
            params={},
            usage={"total_tokens": 42},
            citations=self._citations,
        )


def make_context() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_pipeline(candidates, citations, reranker=None) -> StandardQueryPipeline:
    return StandardQueryPipeline(
        name="query",
        version="0.1.0",
        retriever=FakeRetriever(candidates),
        reranker=reranker,
        context_builder=FakeContextBuilder(),
        generator=FakeGenerator(citations),
    )


def test_run_returns_answer_with_citations_and_evidence_refs() -> None:
    evidence = make_evidence("chunk-1")
    pipeline = make_pipeline(
        [evidence], citations=[{"evidence_id": evidence.evidence_id}]
    )

    answer = pipeline.run(Query(text="entropy of mixing"), make_context())

    assert isinstance(answer, Answer)
    assert answer.insufficiency == "none"
    assert answer.citations == [{"evidence_id": evidence.evidence_id}]
    assert answer.evidence_refs == [evidence.evidence_id]
    assert answer.pipeline == {
        "plugin": "standard-query-pipeline",
        "version": "0.1.0",
        "name": "query",
    }


def test_citation_with_unknown_evidence_is_dropped_with_warning() -> None:
    evidence = make_evidence("chunk-1")
    ctx = make_context()
    pipeline = make_pipeline(
        [evidence],
        citations=[{"evidence_id": evidence.evidence_id}, {"evidence_id": "ev-missing"}],
    )

    answer = pipeline.run(Query(text="entropy of mixing"), ctx)

    assert answer.citations == [{"evidence_id": evidence.evidence_id}]
    warnings = [d for d in ctx.diagnostics if str(d.severity) == "warning"]
    assert [d.code for d in warnings] == ["CITATION_UNKNOWN_EVIDENCE"]
    assert any(e.name == "citation_dropped" for e in ctx.tracer.events)


class EmptyRetriever:
    def retrieve(self, query: Query, ctx: ExecutionContext):
        raise NoResults("No candidates above threshold.", component="fake-retriever")


class AbstainingGenerator:
    def generate(self, context, ctx: ExecutionContext):
        raise InsufficientEvidence("Evidence too weak to answer.", component="fake-generator")


def test_no_results_becomes_answer_with_insufficiency_status() -> None:
    ctx = make_context()
    pipeline = StandardQueryPipeline(
        name="query",
        version="0.1.0",
        retriever=EmptyRetriever(),
        context_builder=FakeContextBuilder(),
        generator=FakeGenerator([]),
    )

    answer = pipeline.run(Query(text="unknown topic"), ctx)

    assert answer.insufficiency == "no_results"
    assert answer.text == ""
    info = [d for d in ctx.diagnostics if str(d.severity) == "info"]
    assert [d.code for d in info] == ["no_results"]


def test_insufficient_evidence_from_generator_becomes_domain_answer() -> None:
    pipeline = StandardQueryPipeline(
        name="query",
        version="0.1.0",
        retriever=FakeRetriever([make_evidence("chunk-1")]),
        context_builder=FakeContextBuilder(),
        generator=AbstainingGenerator(),
    )

    answer = pipeline.run(Query(text="hard question"), make_context())

    assert answer.insufficiency == "insufficient_evidence"


class FailingGenerator:
    def generate(self, context, ctx: ExecutionContext):
        raise RemoteServiceError("kimi api unavailable", component="fake-generator")


def test_generator_technical_failure_is_not_masked_as_no_evidence() -> None:
    pipeline = StandardQueryPipeline(
        name="query",
        version="0.1.0",
        retriever=FakeRetriever([make_evidence("chunk-1")]),
        context_builder=FakeContextBuilder(),
        generator=FailingGenerator(),
    )

    with pytest.raises(RemoteServiceError):
        pipeline.run(Query(text="entropy of mixing"), make_context())


class RecordingContextBuilder(FakeContextBuilder):
    def __init__(self) -> None:
        self.seen_candidates = None

    def build(self, query, retrieval, ctx):
        self.seen_candidates = retrieval.candidates
        return super().build(query, retrieval, ctx)


class ReverseReranker:
    def rerank(self, query: Query, candidates, ctx: ExecutionContext) -> list:
        return list(reversed(candidates))


def test_reranker_reorders_candidates_before_context_build() -> None:
    candidates = [make_evidence("chunk-1", 0.9), make_evidence("chunk-2", 0.8)]
    context_builder = RecordingContextBuilder()
    pipeline = StandardQueryPipeline(
        name="query",
        version="0.1.0",
        retriever=FakeRetriever(candidates),
        reranker=ReverseReranker(),
        context_builder=context_builder,
        generator=FakeGenerator([]),
    )

    pipeline.run(Query(text="entropy of mixing"), make_context())

    assert [c.provenance["chunk_id"] for c in context_builder.seen_candidates] == [
        "chunk-2",
        "chunk-1",
    ]


def test_disabled_reranker_leaves_no_rerank_stage_in_trace() -> None:
    ctx = make_context()

    make_pipeline([make_evidence("chunk-1")], citations=[]).run(
        Query(text="entropy of mixing"), ctx
    )

    spans = [e.name for e in ctx.tracer.events if e.kind == "span_start"]
    assert "query.rerank" not in spans
