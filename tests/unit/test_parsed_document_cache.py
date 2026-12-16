from rag_constructor.domain.artifacts import parsed_document_artifact
from rag_constructor.storage import ParsedDocumentCache, hash_bytes, parser_fingerprint


def make_parsed(content_marker: str = "v1"):
    return parsed_document_artifact(
        source_artifact_id="f" * 64,
        parser={
            "plugin": "docling-pdf-parser",
            "version": "0.1.0",
            "params": {"ocr": False},
        },
        content={"sections": [{"title": "Intro", "text": content_marker}]},
        provenance={"uri": "corpus/paper.pdf"},
    )


PDF_BYTES = b"%PDF-1.7 paper content"


def test_parser_fingerprint_is_deterministic_and_param_sensitive() -> None:
    base = parser_fingerprint("docling-pdf-parser", "0.1.0", {"ocr": False})
    same = parser_fingerprint("docling-pdf-parser", "0.1.0", {"ocr": False})
    other_params = parser_fingerprint("docling-pdf-parser", "0.1.0", {"ocr": True})
    other_version = parser_fingerprint("docling-pdf-parser", "0.2.0", {"ocr": False})

    assert base == same
    assert base != other_params
    assert base != other_version


def test_cache_miss_returns_none(tmp_path) -> None:
    cache = ParsedDocumentCache(tmp_path / "cache")

    assert cache.get(hash_bytes(PDF_BYTES), parser_fingerprint("p", "1", {})) is None


def test_cache_hit_returns_stored_artifact(tmp_path) -> None:
    cache = ParsedDocumentCache(tmp_path / "cache")
    artifact = make_parsed()
    pdf_hash = hash_bytes(PDF_BYTES)
    fingerprint = parser_fingerprint("docling-pdf-parser", "0.1.0", {"ocr": False})

    cache.put(pdf_hash, fingerprint, artifact)

    assert cache.get(pdf_hash, fingerprint) == artifact


def test_different_parser_fingerprint_is_a_miss(tmp_path) -> None:
    cache = ParsedDocumentCache(tmp_path / "cache")
    pdf_hash = hash_bytes(PDF_BYTES)
    cache.put(pdf_hash, parser_fingerprint("p", "1", {"ocr": False}), make_parsed())

    assert cache.get(pdf_hash, parser_fingerprint("p", "1", {"ocr": True})) is None


def test_different_pdf_content_is_a_miss(tmp_path) -> None:
    cache = ParsedDocumentCache(tmp_path / "cache")
    fingerprint = parser_fingerprint("p", "1", {})
    cache.put(hash_bytes(PDF_BYTES), fingerprint, make_parsed())

    assert cache.get(hash_bytes(b"%PDF-1.7 other paper"), fingerprint) is None


def test_cache_persists_across_instances(tmp_path) -> None:
    root = tmp_path / "cache"
    artifact = make_parsed()
    pdf_hash = hash_bytes(PDF_BYTES)
    fingerprint = parser_fingerprint("p", "1", {})
    ParsedDocumentCache(root).put(pdf_hash, fingerprint, artifact)

    reopened = ParsedDocumentCache(root)

    assert reopened.get(pdf_hash, fingerprint) == artifact
