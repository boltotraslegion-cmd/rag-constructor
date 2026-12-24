"""Shared fixtures: SystemSpec loading for unit and smoke tests."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rag_constructor.scientific_profile import DoclingPdfParser
from rag_constructor.specification import load_system_spec

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PATH = ROOT / "specs/system/examples/scientific-pdf.system.json"


@pytest.fixture
def example_spec() -> dict[str, Any]:
    """A fresh, mutable copy of the bundled scientific-pdf example spec."""
    return load_system_spec(EXAMPLE_PATH)


@pytest.fixture
def example_spec_factory() -> Callable[[], dict[str, Any]]:
    """Loader for tests that need several independent copies."""

    def load() -> dict[str, Any]:
        return load_system_spec(EXAMPLE_PATH)

    return load


class _FakeProv:
    def __init__(self, page_no: int) -> None:
        self.page_no = page_no


class _FakeItem:
    def __init__(self, label: str, text: str, page: int, level: int = 1) -> None:
        self.label = type("Label", (), {"value": label})()
        self.text = text
        self.prov = [_FakeProv(page)]
        self.level = level


class FakeDoclingConverter:
    """In-memory stand-in for the docling DocumentConverter."""

    def convert(self, path: str):
        items = [
            (_FakeItem("section_header", "Theory", page=1, level=1), 0),
            (_FakeItem("text", "Entropy always increases.", page=1), 1),
            (_FakeItem("text", "Proof sketch follows.", page=2), 1),
        ]
        document = type("Document", (), {"iterate_items": lambda self: iter(items)})()
        return type("Result", (), {"document": document})()


@pytest.fixture
def fake_docling_parser() -> DoclingPdfParser:
    """Docling parser wired to the in-memory converter (acceptance scenario 9)."""
    return DoclingPdfParser(converter_factory=FakeDoclingConverter)


@pytest.fixture
def offline_spec(example_spec_factory, tmp_path) -> dict[str, Any]:
    """Example spec rewritten to fully offline plugins over a fake corpus."""
    spec = example_spec_factory()
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "paper.pdf").write_bytes(b"%PDF-fake")
    spec["components"]["pdf_source"]["config"]["root"] = str(corpus)
    spec["components"]["embedder"] = {
        "plugin": "fake-embedder",
        "version": "0.1.0",
        "config": {"dimensions": 8},
    }
    spec["components"]["vector_backend"]["config"]["path"] = str(tmp_path / "qdrant")
    for name in ("search_reranker", "query_reranker"):
        spec["components"][name] = {
            "plugin": "deterministic-overlap-reranker",
            "version": "0.1.0",
            "config": {"top_n": 5},
        }
    spec["components"]["kimi_generator"] = {
        "plugin": "fake-generator",
        "version": "0.1.0",
        "config": {},
    }
    return spec
