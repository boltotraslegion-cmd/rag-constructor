"""ScientificEvidenceContextBuilder: deterministic citation rendering (P0.5)."""

from rag_constructor.domain.artifacts import (
    Query,
    build_evidence,
    retrieval_result,
    scientific_provenance,
)
from rag_constructor.execution import ExecutionContext
from rag_constructor.scientific_profile.context_builder import (
    ScientificEvidenceContextBuilder,
)


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_evidence(
    chunk_id: str,
    text: str,
    *,
    pdf: str = "corpus/paper.pdf",
    pages: list[int] | None = None,
    section: list[str] | None = None,
):
    return build_evidence(
        kind="text-chunk/v1",
        payload={"text": text},
        provenance=scientific_provenance(
            source_document_id="doc-1",
            source_pdf=pdf,
            chunk_id=chunk_id,
            page_range=pages or [1, 1],
            section_path=section,
        ),
        scores={"retrieval_score": 0.9},
    )


def make_retrieval(candidates):
    return retrieval_result(
        candidates=candidates,
        retriever={"plugin": "fake-retriever", "version": "0.0.1"},
        index_id="main",
        query_hash="qh-1",
    )


def test_renders_numbered_citations_with_provenance() -> None:
    first = make_evidence(
        "c1", "Entropy of mixing is positive.", pages=[3, 4], section=["Results"]
    )
    second = make_evidence("c2", "Ideal gases mix freely.", pages=[5, 5])
    builder = ScientificEvidenceContextBuilder()

    context = builder.build(
        Query(text="entropy of mixing"), make_retrieval([first, second]), make_ctx()
    )

    assert context.text == (
        f"[1] Entropy of mixing is positive.\n"
        f"(evidence: {first.evidence_id})\n"
        f"Source: corpus/paper.pdf, pages 3-4, section: Results\n"
        f"\n"
        f"[2] Ideal gases mix freely.\n"
        f"(evidence: {second.evidence_id})\n"
        f"Source: corpus/paper.pdf, pages 5-5"
    )
    assert context.evidence_ids == [first.evidence_id, second.evidence_id]
    assert context.selection_policy["citation_style"] == "evidence-ids"
    assert context.selection_policy["citations"] == [
        {"n": 1, "evidence_id": first.evidence_id},
        {"n": 2, "evidence_id": second.evidence_id},
    ]
    assert context.token_budget == 6000


def test_context_building_is_reproducible() -> None:
    candidates = [make_evidence("c1", "Some text.", pages=[1, 2])]
    builder = ScientificEvidenceContextBuilder()

    one = builder.build(Query(text="q"), make_retrieval(candidates), make_ctx())
    two = builder.build(Query(text="q"), make_retrieval(candidates), make_ctx())

    assert one.context_hash == two.context_hash
    assert one.text == two.text


def test_token_budget_truncates_with_diagnostic_and_trace_event() -> None:
    candidates = [
        make_evidence(f"c{i}", " ".join(["word"] * 10), pages=[1, 1])
        for i in range(5)
    ]
    ctx = make_ctx()
    builder = ScientificEvidenceContextBuilder(max_context_tokens=25)

    context = builder.build(Query(text="q"), make_retrieval(candidates), ctx)

    assert len(context.evidence_ids) < len(candidates)
    assert any(d.code == "CONTEXT_TRUNCATED" for d in ctx.diagnostics)
    assert any(e.name == "context_truncated" for e in ctx.tracer.events)


def test_provenance_lines_can_be_simplified_by_config() -> None:
    evidence = make_evidence(
        "c1", "Some text.", pages=[3, 4], section=["Results", "Fit"]
    )
    builder = ScientificEvidenceContextBuilder(
        include_section_path=False, include_page_numbers=False
    )

    context = builder.build(
        Query(text="q"), make_retrieval([evidence]), make_ctx()
    )

    assert "section:" not in context.text
    assert "pages" not in context.text
    assert "Source: corpus/paper.pdf" in context.text
