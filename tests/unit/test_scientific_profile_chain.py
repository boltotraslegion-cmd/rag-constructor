"""Scientific profile chain: source -> parser -> normalizer -> chunker (P0.5).

Exercises the real plugin composition through their public contracts; the
docling converter is replaced by an in-memory fake (acceptance scenario 9
style: vendor parts are substituted without changing the pipeline).
"""

from rag_constructor.execution import ExecutionContext
from rag_constructor.scientific_profile import (
    DoclingPdfParser,
    FilesystemPdfSource,
    ScientificArticleNormalizer,
    ScientificSectionChunker,
)


class FakeProv:
    def __init__(self, page_no: int) -> None:
        self.page_no = page_no


class FakeItem:
    def __init__(self, label: str, text: str, page: int, level: int = 1) -> None:
        self.label = type("Label", (), {"value": label})()
        self.text = text
        self.prov = [FakeProv(page)]
        self.level = level


class FakeDocument:
    def __init__(self, items) -> None:
        self._items = items

    def iterate_items(self):
        return iter(self._items)


class FakeConverter:
    def convert(self, path: str):
        items = [
            (FakeItem("section_header", "Theory", page=1, level=1), 0),
            (FakeItem("text", "Entropy always increases.", page=1), 1),
            (FakeItem("text", "Proof sketch follows.", page=2), 1),
            (FakeItem("section_header", "References", page=3, level=1), 0),
            (FakeItem("text", "[1] Boltzmann.", page=3), 1),
        ]
        return type("Result", (), {"document": FakeDocument(items)})()


def test_profile_chain_produces_chunks_with_page_and_section_provenance(tmp_path) -> None:
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-fake")
    ctx = ExecutionContext(run_id="run-1", build_id="build-1")

    source = FilesystemPdfSource(root=str(tmp_path))
    parser = DoclingPdfParser(converter_factory=FakeConverter)
    normalizer = ScientificArticleNormalizer()
    chunker = ScientificSectionChunker(max_tokens=100)

    chunks = []
    for source_doc in source.iter_documents(ctx):
        parsed = parser.parse(source_doc, ctx)
        normalized = normalizer.normalize(parsed, ctx)
        chunks.extend(chunker.chunk(normalized, ctx))

    assert len(chunks) == 1
    (chunk,) = chunks
    assert chunk.payload["section_path"] == ["Theory"]
    assert chunk.payload["page_range"] == [1, 2]
    assert "Boltzmann" not in chunk.payload["content"]
    assert "Entropy always increases." in chunk.payload["content"]
