"""POC metrics (architecture section 7).

Pure functions over gold anchors and ranked retrieved items. A gold anchor
matches a retrieved item when the document matches and the anchor page
falls inside the item's PDF page range — chunk IDs never participate, so
metrics survive re-chunking between builds.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlparse

from rag_constructor.domain.artifacts.evaluation import GoldAnchor


@dataclass(frozen=True)
class RankedItem:
    """One retrieved candidate reduced to what gold matching needs."""

    document_id: str
    page_range: tuple[int, int] | None = None
    source_pdf: str = ""


def _same_document(anchor: GoldAnchor, item: RankedItem) -> bool:
    if anchor.document_id == item.document_id:
        return True
    if item.source_pdf:
        return anchor.document_id == PurePosixPath(
            urlparse(item.source_pdf).path
        ).name
    return False


def matches(anchor: GoldAnchor, item: RankedItem) -> bool:
    if not _same_document(anchor, item):
        return False
    if item.page_range is None:
        return True
    start, end = item.page_range
    return start <= anchor.page <= end


def first_match_rank(anchors: Sequence[GoldAnchor], ranked: Sequence[RankedItem]) -> int | None:
    for rank, item in enumerate(ranked, start=1):
        if any(matches(anchor, item) for anchor in anchors):
            return rank
    return None


def hit_rate_at_k(
    rows: Iterable[tuple[Sequence[GoldAnchor], Sequence[RankedItem]]], k: int
) -> float:
    rows = list(rows)
    if not rows:
        return 0.0
    hits = sum(
        1
        for anchors, ranked in rows
        if (rank := first_match_rank(anchors, ranked)) is not None and rank <= k
    )
    return hits / len(rows)


def mean_reciprocal_rank(
    rows: Iterable[tuple[Sequence[GoldAnchor], Sequence[RankedItem]]]
) -> float:
    rows = list(rows)
    if not rows:
        return 0.0
    total = 0.0
    for anchors, ranked in rows:
        rank = first_match_rank(anchors, ranked)
        if rank is not None:
            total += 1.0 / rank
    return total / len(rows)


def recall_at_k(
    rows: Iterable[tuple[Sequence[GoldAnchor], Sequence[RankedItem]]], k: int
) -> float | None:
    """Mean fraction of gold anchors found in top-k.

    Defined only for questions with multiple required evidences; returns
    None when the dataset has no such questions (architecture section 7).
    """
    multi = [(anchors, ranked) for anchors, ranked in rows if len(anchors) > 1]
    if not multi:
        return None
    total = 0.0
    for anchors, ranked in multi:
        top = ranked[:k]
        found = sum(
            1 for anchor in anchors if any(matches(anchor, item) for item in top)
        )
        total += found / len(anchors)
    return total / len(multi)


def citation_validity(
    citations: Sequence[dict[str, Any]], known_evidence_ids: set[str]
) -> float | None:
    """Share of citations resolving to known evidence ids (scenario 10).

    None for answers without citations (abstentions measure separately).
    """
    if not citations:
        return None
    valid = sum(1 for c in citations if c.get("evidence_id") in known_evidence_ids)
    return valid / len(citations)


def provenance_complete(provenance: dict[str, Any]) -> bool:
    """Scientific evidence must lead to PDF, page range and chunk (5.2)."""
    page_range = provenance.get("page_range")
    return bool(
        provenance.get("source_document_id")
        and provenance.get("source_pdf")
        and provenance.get("chunk_id")
        and isinstance(page_range, (list, tuple))
        and len(page_range) == 2
    )
