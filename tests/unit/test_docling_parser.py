"""DoclingPdfParser adapter: lazy vendor import, blocks, cache (P0.5).

Unit tests run fully offline: docling is never imported — the adapter is
exercised through an injected converter factory mimicking the docling
DocumentConverter API (convert(path).document.iterate_items()).
"""

import pytest

from rag_constructor.domain.artifacts import source_document
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import ResourceUnavailable
from rag_constructor.scientific_profile.docling_parser import DoclingPdfParser


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_source(uri: str = "corpus/paper.pdf"):
    return source_document(
        source_id="paper.pdf", uri=uri, content_hash="pdfhash-1"
    )


class FakeProv:
    def __init__(self, page_no: int) -> None:
        self.page_no = page_no


class FakeLabel:
    def __init__(self, value: str) -> None:
        self.value = value


class FakeItem:
    def __init__(self, label: str, text: str, page: int, level: int = 1) -> None:
        self.label = FakeLabel(label)
        self.text = text
        self.prov = [FakeProv(page)]
        self.level = level


class FakeDocument:
    def __init__(self, items) -> None:
        self._items = items

    def iterate_items(self):
        return iter(self._items)


class FakeResult:
    def __init__(self, document) -> None:
        self.document = document


class FakeConverter:
    def __init__(self, items) -> None:
        self._items = items
        self.calls = 0

    def convert(self, path: str) -> FakeResult:
        self.calls += 1
        return FakeResult(FakeDocument(self._items))


def test_missing_docling_is_structured_resource_unavailable(monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "docling", None)
    monkeypatch.setitem(sys.modules, "docling.document_converter", None)
    parser = DoclingPdfParser()

    with pytest.raises(ResourceUnavailable) as excinfo:
        parser.parse(make_source(), make_ctx())

    assert excinfo.value.code == "DOCLING_UNAVAILABLE"


def test_parse_produces_blocks_with_pages_and_section_levels() -> None:
    converter = FakeConverter(
        [
            (FakeItem("section_header", "Introduction", page=1, level=1), 0),
            (FakeItem("text", "We study entropy.", page=1), 1),
            (FakeItem("caption", "Figure 1: Curve.", page=2), 1),
        ]
    )
    parser = DoclingPdfParser(converter_factory=lambda: converter)

    parsed = parser.parse(make_source(), make_ctx())

    assert parsed.kind == "parsed-document/v1"
    assert parsed.payload["parser"]["plugin"] == "docling-pdf-parser"
    assert parsed.payload["content"]["blocks"] == [
        {"kind": "heading", "text": "Introduction", "level": 1, "page": 1},
        {"kind": "paragraph", "text": "We study entropy.", "page": 1},
        {"kind": "caption", "text": "Figure 1: Curve.", "page": 2},
    ]
    assert parsed.payload["provenance"]["source_pdf"] == "corpus/paper.pdf"
    assert parsed.payload["source_artifact_id"] == make_source().artifact_id


def test_tables_are_skipped_when_extract_tables_is_false() -> None:
    converter = FakeConverter(
        [
            (FakeItem("text", "Body text.", page=1), 1),
            (FakeItem("table", "1 2 3", page=1), 1),
        ]
    )
    parser = DoclingPdfParser(
        extract_tables=False, converter_factory=lambda: converter
    )

    parsed = parser.parse(make_source(), make_ctx())

    assert parsed.payload["content"]["blocks"] == [
        {"kind": "paragraph", "text": "Body text.", "page": 1}
    ]


class DictCache:
    def __init__(self) -> None:
        self._artifacts = {}

    def get(self, pdf_hash: str, fingerprint: str):
        return self._artifacts.get((pdf_hash, fingerprint))

    def put(self, pdf_hash: str, fingerprint: str, artifact) -> str:
        self._artifacts[(pdf_hash, fingerprint)] = artifact
        return artifact.artifact_id


def test_cache_hit_avoids_reconversion() -> None:
    items = [(FakeItem("text", "Body text.", page=1), 1)]
    converter = FakeConverter(items)
    cache = DictCache()
    parser = DoclingPdfParser(cache=cache, converter_factory=lambda: converter)
    source = make_source()

    first = parser.parse(source, make_ctx())
    second = parser.parse(source, make_ctx())

    assert converter.calls == 1
    assert second.artifact_id == first.artifact_id
    assert second.kind == "parsed-document/v1"
