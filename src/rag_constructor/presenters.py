"""Search presenters: user-facing presentation of retrieval results.

DocumentGroupedSearchPresenter implements the declared
document-grouped-search-presenter plugin: ranked candidates are grouped
by their source document, groups follow the rank of their best
candidate, and per-document chunk counts are limited. Scores and
provenance survive unchanged — presentation never re-scores.
"""

from __future__ import annotations

from typing import Any

from rag_constructor.domain.artifacts import Query, RetrievalResult
from rag_constructor.execution.context import ExecutionContext

PLUGIN = "document-grouped-search-presenter"
VERSION = "0.1.0"


class DocumentGroupedSearchPresenter:
    def __init__(
        self, *, max_documents: int = 10, max_chunks_per_document: int = 2
    ) -> None:
        if max_documents < 1:
            msg = f"max_documents must be positive, got {max_documents}."
            raise ValueError(msg)
        if max_chunks_per_document < 1:
            msg = (
                "max_chunks_per_document must be positive, "
                f"got {max_chunks_per_document}."
            )
            raise ValueError(msg)
        self._max_documents = max_documents
        self._max_chunks = max_chunks_per_document

    def present(
        self, query: Query, retrieval: RetrievalResult, ctx: ExecutionContext
    ) -> dict[str, Any]:
        groups: dict[str, list] = {}
        order: list[str] = []
        for candidate in retrieval.candidates:
            document_id = candidate.provenance["source_document_id"]
            if document_id not in groups:
                groups[document_id] = []
                order.append(document_id)
            groups[document_id].append(candidate)

        results = [
            self._document_result(document_id, groups[document_id])
            for document_id in order[: self._max_documents]
        ]
        return {
            "results": results,
            "presentation": {
                "grouping": "document",
                "presenter": {"plugin": PLUGIN, "version": VERSION},
                "max_documents": self._max_documents,
                "max_chunks_per_document": self._max_chunks,
                "documents_returned": len(results),
            },
        }

    def _document_result(self, document_id: str, candidates: list) -> dict[str, Any]:
        selected = candidates[: self._max_chunks]
        return {
            "document_id": document_id,
            "source_pdf": candidates[0].provenance.get("source_pdf", ""),
            "chunks": [
                {
                    "chunk_id": candidate.provenance["chunk_id"],
                    "text": candidate.payload.get("text", ""),
                    "page_range": candidate.provenance.get("page_range"),
                    "section_path": candidate.provenance.get("section_path"),
                    "scores": dict(candidate.scores),
                }
                for candidate in selected
            ],
        }
