"""Scientific evidence context builder plugin (P0.5).

Renders retrieval candidates into a deterministic context text: each
evidence gets a stable [n] citation number, its evidence id and a
provenance line (source PDF, PDF page range, section path). Rendering is
a pure function of the candidates and the configuration, so identical
retrieval results produce identical context hashes.

The token budget is a deterministic whitespace-word estimate. When the
budget cuts the candidate list, truncation is reported as a diagnostic
and a trace event — never silently.
"""

from __future__ import annotations

from typing import Any

from rag_constructor.diagnostics import Diagnostic, Severity
from rag_constructor.domain.artifacts import (
    BuiltContext,
    Evidence,
    Query,
    RetrievalResult,
    built_context,
)
from rag_constructor.execution.context import ExecutionContext

PLUGIN = "scientific-evidence-context-builder"
VERSION = "0.1.0"


class ScientificEvidenceContextBuilder:
    def __init__(
        self,
        *,
        max_context_tokens: int = 6000,
        citation_style: str = "evidence-ids",
        include_section_path: bool = True,
        include_page_numbers: bool = True,
    ) -> None:
        self._max_tokens = max_context_tokens
        self._citation_style = citation_style
        self._include_section_path = include_section_path
        self._include_page_numbers = include_page_numbers

    def build(
        self, query: Query, retrieval: RetrievalResult, ctx: ExecutionContext
    ) -> BuiltContext:
        blocks: list[str] = []
        evidence_ids: list[str] = []
        citations: list[dict[str, Any]] = []
        used_tokens = 0
        truncated = 0

        for candidate in retrieval.candidates:
            block = self._render(len(evidence_ids) + 1, candidate)
            block_tokens = len(block.split())
            if used_tokens + block_tokens > self._max_tokens:
                truncated += 1
                continue
            used_tokens += block_tokens
            blocks.append(block)
            evidence_ids.append(candidate.evidence_id)
            citations.append({"n": len(evidence_ids), "evidence_id": candidate.evidence_id})

        if truncated:
            ctx.diagnostics.append(
                Diagnostic(
                    code="CONTEXT_TRUNCATED",
                    severity=Severity.INFO,
                    message=(
                        f"Context budget {self._max_tokens} tokens dropped "
                        f"{truncated} candidate(s) from the context."
                    ),
                )
            )
            ctx.tracer.emit(
                "context_truncated",
                kind="event",
                payload={
                    "core/dropped_candidates": truncated,
                    "core/token_budget": self._max_tokens,
                },
            )

        return built_context(
            text="\n\n".join(blocks),
            evidence_ids=evidence_ids,
            selection_policy={
                "citation_style": self._citation_style,
                "citations": citations,
            },
            token_budget=self._max_tokens,
        )

    def _render(self, n: int, evidence: Evidence) -> str:
        provenance = evidence.provenance
        lines = [f"[{n}] {evidence.payload.get('text', '')}"]
        if self._citation_style == "evidence-ids":
            lines.append(f"(evidence: {evidence.evidence_id})")
        lines.append(f"Source: {self._source_line(provenance)}")
        return "\n".join(lines)

    def _source_line(self, provenance: dict[str, Any]) -> str:
        parts = [provenance.get("source_pdf", "")]
        if self._include_page_numbers and "page_range" in provenance:
            start, end = provenance["page_range"]
            parts.append(f"pages {start}-{end}")
        section_path = provenance.get("section_path")
        if self._include_section_path and section_path:
            parts.append(f"section: {' > '.join(section_path)}")
        return ", ".join(part for part in parts if part)
