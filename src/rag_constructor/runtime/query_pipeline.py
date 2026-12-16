"""Standard QueryPipeline (architecture section 3.4).

Query -> Retriever -> optional Reranker -> ContextBuilder -> Generator
-> Citation Validator -> Answer.

NoResults and InsufficientEvidence raised by components are correct
domain outcomes: they become an Answer with the matching insufficiency
status and an info diagnostic, never a technical failure. Technical
failures propagate unchanged. Every citation must reference an evidence
id present in the built context; unknown citations are dropped with a
warning diagnostic and a trace event — never silently.
"""

from __future__ import annotations

from dataclasses import replace

from rag_constructor.contracts.components import (
    ContextBuilder,
    Generator,
    Reranker,
    Retriever,
)
from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.domain.artifacts import Answer, Query
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import DomainOutcome

PLUGIN = "standard-query-pipeline"


class StandardQueryPipeline:
    def __init__(
        self,
        *,
        name: str,
        version: str,
        retriever: Retriever,
        context_builder: ContextBuilder,
        generator: Generator,
        reranker: Reranker | None = None,
    ) -> None:
        self._identity = {"plugin": PLUGIN, "version": version, "name": name}
        self._retriever = retriever
        self._reranker = reranker
        self._context_builder = context_builder
        self._generator = generator

    def run(self, query: Query, ctx: ExecutionContext) -> Answer:
        name = self._identity["name"]
        try:
            with ctx.tracer.start_span(f"{name}.retrieve"):
                retrieval = self._retriever.retrieve(query, ctx)

            if self._reranker is not None:
                with ctx.tracer.start_span(f"{name}.rerank"):
                    candidates = self._reranker.rerank(query, retrieval.candidates, ctx)
                retrieval = replace(retrieval, candidates=candidates)

            with ctx.tracer.start_span(f"{name}.build_context"):
                context = self._context_builder.build(query, retrieval, ctx)

            with ctx.tracer.start_span(f"{name}.generate"):
                generation = self._generator.generate(context, ctx)
        except DomainOutcome as outcome:
            ctx.report_error(outcome)
            return Answer(
                text="",
                citations=[],
                evidence_refs=[],
                insufficiency=str(outcome.category),
                pipeline=self._identity,
            )

        with ctx.tracer.start_span(f"{name}.validate_citations"):
            citations = self._validate_citations(
                generation.citations, context.evidence_ids, ctx
            )

        return Answer(
            text=generation.text,
            citations=citations,
            evidence_refs=list(context.evidence_ids),
            insufficiency="none",
            pipeline=self._identity,
        )

    def _validate_citations(
        self,
        citations: list[dict],
        evidence_ids: list[str],
        ctx: ExecutionContext,
    ) -> list[dict]:
        known = set(evidence_ids)
        valid = []
        for citation in citations:
            evidence_id = citation.get("evidence_id", "")
            if evidence_id in known:
                valid.append(citation)
                continue
            ctx.diagnostics.append(
                Diagnostic(
                    code="CITATION_UNKNOWN_EVIDENCE",
                    severity=Severity.WARNING,
                    message=(
                        f"Citation references evidence id '{evidence_id}' "
                        "that is not part of the built context; citation dropped."
                    ),
                )
            )
            ctx.tracer.emit(
                "citation_dropped",
                kind="event",
                payload={"core/evidence_id": evidence_id or "<missing>"},
            )
        return valid
