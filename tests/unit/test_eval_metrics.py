"""POC retrieval/citation metrics (architecture section 7, P0.8).

Matching binds a gold anchor to a retrieved item when the document matches
and the anchor page falls inside the item's PDF page range.
"""

from rag_constructor.domain.artifacts.evaluation import GoldAnchor
from rag_constructor.evaluation.metrics import (
    RankedItem,
    citation_validity,
    hit_rate_at_k,
    mean_reciprocal_rank,
    provenance_complete,
    recall_at_k,
)


def anchor(document: str, page: int) -> GoldAnchor:
    return GoldAnchor(document_id=document, page=page)


def test_hit_rate_counts_questions_with_a_gold_match_in_top_k() -> None:
    rows = [
        ([anchor("a.pdf", 3)], [RankedItem("a.pdf", (1, 4))]),
        ([anchor("b.pdf", 2)], [RankedItem("a.pdf", (1, 4))]),
    ]

    assert hit_rate_at_k(rows, k=5) == 0.5


def test_anchor_page_must_fall_inside_the_retrieved_page_range() -> None:
    rows = [
        ([anchor("a.pdf", 9)], [RankedItem("a.pdf", (1, 4))]),
        ([anchor("a.pdf", 4)], [RankedItem("a.pdf", (1, 4))]),
    ]

    assert hit_rate_at_k(rows, k=5) == 0.5


def test_items_beyond_k_do_not_count_as_hits() -> None:
    rows = [
        (
            [anchor("a.pdf", 1)],
            [RankedItem("x.pdf", (1, 1))] * 5 + [RankedItem("a.pdf", (1, 1))],
        )
    ]

    assert hit_rate_at_k(rows, k=5) == 0.0
    assert hit_rate_at_k(rows, k=6) == 1.0


def test_mrr_uses_the_rank_of_the_first_gold_match() -> None:
    rows = [
        (
            [anchor("a.pdf", 1)],
            [RankedItem("x.pdf", (1, 1)), RankedItem("a.pdf", (1, 1))],
        ),
        ([anchor("b.pdf", 1)], [RankedItem("x.pdf", (1, 1))]),
    ]

    assert mean_reciprocal_rank(rows) == 0.25


def test_recall_at_k_covers_only_multi_anchor_questions() -> None:
    rows = [
        (
            [anchor("a.pdf", 1), anchor("b.pdf", 2)],
            [RankedItem("a.pdf", (1, 1))],
        ),
        ([anchor("c.pdf", 1)], [RankedItem("c.pdf", (1, 1))]),
    ]

    assert recall_at_k(rows, k=5) == 0.5


def test_recall_at_k_is_none_without_multi_anchor_questions() -> None:
    rows = [([anchor("c.pdf", 1)], [RankedItem("c.pdf", (1, 1))])]

    assert recall_at_k(rows, k=5) is None


def test_citation_validity_is_the_share_of_resolving_citations() -> None:
    citations = [
        {"n": 1, "evidence_id": "ev-1"},
        {"n": 2, "evidence_id": "ev-2"},
        {"n": 3, "evidence_id": "ev-ghost"},
    ]

    assert citation_validity(citations, {"ev-1", "ev-2"}) == 2 / 3


def test_citation_validity_of_an_abstaining_answer_is_none() -> None:
    assert citation_validity([], {"ev-1"}) is None


def test_provenance_complete_requires_pdf_page_and_chunk() -> None:
    complete = {
        "source_document_id": "doc",
        "source_pdf": "paper.pdf",
        "chunk_id": "c1",
        "page_range": [1, 2],
    }

    assert provenance_complete(complete) is True
    assert provenance_complete({**complete, "page_range": None}) is False
    assert provenance_complete({**complete, "chunk_id": ""}) is False
