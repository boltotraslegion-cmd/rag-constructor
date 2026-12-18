"""Dense vector retriever plugin (P0.6).

Embeds the query with the same embedder component used at index time and
searches the vector store behind the index. Hits become text-chunk/v1
evidence with full scientific provenance (document, PDF, chunk id, page
range, section path) and retrieval score/rank. An empty index raises
NoResults — a correct domain outcome, not a failure.
"""

from __future__ import annotations

from typing import Any

from rag_constructor.domain.artifacts import (
    Query,
    RetrievalResult,
    build_evidence,
    retrieval_result,
    scientific_provenance,
)
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import NoResults

PLUGIN = "dense-vector-retriever"
VERSION = "0.1.0"


class DenseVectorRetriever:
    def __init__(
        self,
        *,
        embedder: Any,
        store: Any,
        index_id: str,
        top_k: int = 25,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._index_id = index_id
        self._top_k = top_k

    def retrieve(self, query: Query, ctx: ExecutionContext) -> RetrievalResult:
        vector = self._embedder.embed(query.text, ctx)
        hits = self._store.search(self._index_id, vector, top_k=self._top_k)
        if not hits:
            raise NoResults(
                f"Index '{self._index_id}' returned no candidates.",
                component=PLUGIN,
            )
        candidates = [self._to_evidence(hit, rank) for rank, hit in enumerate(hits, 1)]
        return retrieval_result(
            candidates=candidates,
            retriever={"plugin": PLUGIN, "version": VERSION},
            index_id=self._index_id,
            query_hash=query.query_hash,
        )

    @staticmethod
    def _to_evidence(hit: dict[str, Any], rank: int):
        chunk = hit["payload"]
        source_span = chunk.get("source_span", {})
        return build_evidence(
            kind="text-chunk/v1",
            payload={"text": chunk.get("content", "")},
            provenance=scientific_provenance(
                source_document_id=chunk["document_id"],
                source_pdf=source_span.get("source_pdf", chunk["document_id"]),
                chunk_id=chunk["chunk_id"],
                page_range=chunk["page_range"],
                section_path=chunk.get("section_path"),
            ),
            scores={"retrieval_score": hit["score"], "retrieval_rank": rank},
        )
