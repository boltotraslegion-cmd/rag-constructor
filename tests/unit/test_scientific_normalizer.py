"""ScientificArticleNormalizer: section tree and bibliography exclusion (P0.5)."""

from rag_constructor.domain.artifacts import parsed_document_artifact
from rag_constructor.execution import ExecutionContext
from rag_constructor.scientific_profile.normalizer import ScientificArticleNormalizer

PARSER_IDENTITY = {"plugin": "docling-pdf-parser", "version": "0.1.0", "params": {}}


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_parsed(blocks, metadata=None):
    return parsed_document_artifact(
        source_artifact_id="src-1",
        parser=PARSER_IDENTITY,
        content={"blocks": blocks, "metadata": metadata or {}},
        provenance={"source_pdf": "corpus/paper.pdf"},
    )


def test_blocks_are_grouped_under_nested_section_headings() -> None:
    parsed = make_parsed(
        [
            {"kind": "heading", "text": "Introduction", "level": 1, "page": 1},
            {"kind": "paragraph", "text": "We study entropy.", "page": 1},
            {"kind": "heading", "text": "Methods", "level": 1, "page": 2},
            {"kind": "heading", "text": "Setup", "level": 2, "page": 2},
            {"kind": "paragraph", "text": "We simulated gases.", "page": 2},
        ]
    )

    normalized = ScientificArticleNormalizer().normalize(parsed, make_ctx())

    assert normalized.kind == "normalized-document/v1"
    sections = normalized.payload["sections"]
    assert [s["path"] for s in sections] == [
        ["Introduction"],
        ["Methods"],
        ["Methods", "Setup"],
    ]
    assert sections[0]["blocks"] == [
        {"kind": "paragraph", "text": "We study entropy.", "page": 1}
    ]
    assert sections[1]["blocks"] == []
    assert sections[2]["blocks"] == [
        {"kind": "paragraph", "text": "We simulated gases.", "page": 2}
    ]
    assert normalized.payload["parsed_artifact_id"] == parsed.artifact_id
    assert normalized.payload["source_artifact_id"] == "src-1"


def test_bibliography_section_is_excluded_and_recorded() -> None:
    parsed = make_parsed(
        [
            {"kind": "heading", "text": "Results", "level": 1, "page": 3},
            {"kind": "paragraph", "text": "Entropy increased.", "page": 3},
            {"kind": "heading", "text": "References", "level": 1, "page": 4},
            {"kind": "paragraph", "text": "[1] Boltzmann, L.", "page": 4},
        ]
    )

    normalized = ScientificArticleNormalizer().normalize(parsed, make_ctx())

    assert [s["path"] for s in normalized.payload["sections"]] == [["Results"]]
    assert normalized.payload["excluded"] == [
        {"path": ["References"], "reason": "bibliography"}
    ]


def test_bibliography_is_kept_when_exclusion_disabled() -> None:
    parsed = make_parsed(
        [
            {"kind": "heading", "text": "Bibliography", "level": 1, "page": 4},
            {"kind": "paragraph", "text": "[1] Boltzmann, L.", "page": 4},
        ]
    )

    normalized = ScientificArticleNormalizer(exclude_bibliography=False).normalize(
        parsed, make_ctx()
    )

    assert [s["path"] for s in normalized.payload["sections"]] == [["Bibliography"]]
    assert normalized.payload["excluded"] == []


def test_captions_are_dropped_when_keep_captions_is_false() -> None:
    parsed = make_parsed(
        [
            {"kind": "heading", "text": "Results", "level": 1, "page": 3},
            {"kind": "caption", "text": "Figure 1: Entropy curve.", "page": 3},
            {"kind": "paragraph", "text": "Entropy increased.", "page": 3},
        ]
    )

    normalized = ScientificArticleNormalizer(keep_captions=False).normalize(
        parsed, make_ctx()
    )

    assert normalized.payload["sections"][0]["blocks"] == [
        {"kind": "paragraph", "text": "Entropy increased.", "page": 3}
    ]


def test_non_main_text_blocks_are_dropped_in_main_text_only_mode() -> None:
    parsed = make_parsed(
        [
            {"kind": "heading", "text": "Results", "level": 1, "page": 3},
            {"kind": "page_header", "text": "Journal of Physics 42", "page": 3},
            {"kind": "paragraph", "text": "Entropy increased.", "page": 3},
            {"kind": "page_footer", "text": "317", "page": 3},
        ]
    )

    normalized = ScientificArticleNormalizer(main_text_only=True).normalize(
        parsed, make_ctx()
    )

    assert normalized.payload["sections"][0]["blocks"] == [
        {"kind": "paragraph", "text": "Entropy increased.", "page": 3}
    ]


def test_source_pdf_is_propagated_into_metadata() -> None:
    parsed = make_parsed(
        [{"kind": "paragraph", "text": "Body.", "page": 1}]
    )

    normalized = ScientificArticleNormalizer().normalize(parsed, make_ctx())

    assert normalized.payload["metadata"]["source_pdf"] == "corpus/paper.pdf"
