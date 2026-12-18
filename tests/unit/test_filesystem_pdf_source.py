"""FilesystemPdfSource: deterministic PDF enumeration (P0.5)."""

import pytest

from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import ResourceUnavailable
from rag_constructor.hashing import hash_file
from rag_constructor.scientific_profile.sources import FilesystemPdfSource


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def write_file(root, rel: str, content: bytes = b"%PDF-1.4 fake"):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_iterates_pdfs_recursively_in_deterministic_order(tmp_path) -> None:
    write_file(tmp_path, "b/paper2.pdf")
    write_file(tmp_path, "a/paper1.pdf")
    write_file(tmp_path, "notes.txt")

    source = FilesystemPdfSource(root=str(tmp_path))
    docs = list(source.iter_documents(make_ctx()))

    assert [d.payload["source_id"] for d in docs] == ["a/paper1.pdf", "b/paper2.pdf"]
    assert all(d.kind == "source-document/v1" for d in docs)


def test_source_document_carries_content_hash_and_uri(tmp_path) -> None:
    path = write_file(tmp_path, "paper1.pdf", content=b"%PDF-unique-bytes")

    source = FilesystemPdfSource(root=str(tmp_path))
    (doc,) = list(source.iter_documents(make_ctx()))

    assert doc.payload["content_hash"] == hash_file(path)
    assert doc.payload["uri"].endswith("paper1.pdf")
    assert doc.payload["metadata"]["filename"] == "paper1.pdf"


def test_missing_root_is_resource_unavailable(tmp_path) -> None:
    source = FilesystemPdfSource(root=str(tmp_path / "absent"))

    with pytest.raises(ResourceUnavailable, match="root"):
        list(source.iter_documents(make_ctx()))


def test_include_patterns_limit_selection(tmp_path) -> None:
    write_file(tmp_path, "keep/paper1.pdf")
    write_file(tmp_path, "drop/paper2.pdf")

    source = FilesystemPdfSource(root=str(tmp_path), include=["keep/*.pdf"])
    docs = list(source.iter_documents(make_ctx()))

    assert [d.payload["source_id"] for d in docs] == ["keep/paper1.pdf"]


def test_root_level_pdf_matches_doublestar_pattern(tmp_path) -> None:
    write_file(tmp_path, "paper1.pdf")

    source = FilesystemPdfSource(root=str(tmp_path), include=["**/*.pdf"])
    docs = list(source.iter_documents(make_ctx()))

    assert [d.payload["source_id"] for d in docs] == ["paper1.pdf"]


def test_repeated_iteration_is_reproducible(tmp_path) -> None:
    write_file(tmp_path, "a.pdf", content=b"one")
    write_file(tmp_path, "b.pdf", content=b"two")
    source = FilesystemPdfSource(root=str(tmp_path))

    first = [d.artifact_id for d in source.iter_documents(make_ctx())]
    second = [d.artifact_id for d in source.iter_documents(make_ctx())]

    assert first == second
