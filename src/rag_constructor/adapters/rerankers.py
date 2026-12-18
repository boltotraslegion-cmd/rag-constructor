"""Reranker plugins (P0.6).

DeterministicOverlapReranker is the offline test reranker: it re-scores
candidates by query/text token overlap with deterministic tie-breaking
on the original order. BgeCrossEncoderReranker wraps the real BGE cross
encoder; the model dependency is imported lazily so the core and the
offline suite never require it. Both preserve the original retrieval
scores — rerank scores are added alongside (architecture section 3.5).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from rag_constructor.domain.artifacts import Evidence, Query
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import ResourceUnavailable

OVERLAP_PLUGIN = "deterministic-overlap-reranker"
BGE_PLUGIN = "bge-cross-encoder-reranker"
VERSION = "0.1.0"


def with_rerank_scores(evidence: Evidence, score: float, rank: int) -> Evidence:
    return replace(
        evidence, scores={**evidence.scores, "rerank_score": score, "rerank_rank": rank}
    )


class DeterministicOverlapReranker:
    def __init__(self, *, top_n: int | None = None) -> None:
        self._top_n = top_n

    def rerank(
        self, query: Query, candidates: Sequence[Evidence], ctx: ExecutionContext
    ) -> list[Evidence]:
        query_tokens = set(query.text.lower().split())
        scored = [
            (
                self._overlap(query_tokens, candidate),
                position,
                candidate,
            )
            for position, candidate in enumerate(candidates)
        ]
        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        selected = scored[: self._top_n] if self._top_n is not None else scored
        return [
            with_rerank_scores(candidate, score, rank)
            for rank, (score, _, candidate) in enumerate(selected, start=1)
        ]

    @staticmethod
    def _overlap(query_tokens: set[str], candidate: Evidence) -> float:
        text_tokens = candidate.payload.get("text", "").lower().split()
        if not text_tokens or not query_tokens:
            return 0.0
        hits = sum(1 for token in text_tokens if token in query_tokens)
        return hits / len(query_tokens)


class BgeCrossEncoderReranker:
    def __init__(
        self,
        *,
        model: str = "BAAI/bge-reranker-v2-m3",
        top_n: int | None = None,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._model_name = model
        self._top_n = top_n
        self._model_factory = model_factory

    def rerank(
        self, query: Query, candidates: Sequence[Evidence], ctx: ExecutionContext
    ) -> list[Evidence]:
        if not candidates:
            return []
        model = self._load_model()
        pairs = [[query.text, c.payload.get("text", "")] for c in candidates]
        scores = [float(s) for s in model.compute_score(pairs)]
        scored = sorted(
            zip(scores, range(len(candidates)), candidates),
            key=lambda entry: (-entry[0], entry[1]),
        )
        selected = scored[: self._top_n] if self._top_n is not None else scored
        return [
            with_rerank_scores(candidate, score, rank)
            for rank, (score, _, candidate) in enumerate(selected, start=1)
        ]

    def _load_model(self) -> Any:
        if self._model_factory is not None:
            return self._model_factory(self._model_name)
        try:
            from FlagEmbedding import FlagReranker
        except ImportError:
            msg = (
                "The 'FlagEmbedding' package is not installed; "
                "bge-cross-encoder-reranker requires it at runtime."
            )
            raise ResourceUnavailable(msg, code="BGE_RERANKER_UNAVAILABLE", component=BGE_PLUGIN) from None
        return FlagReranker(self._model_name)
