"""Docling PDF parser adapter plugin (P0.5).

The docling SDK is a vendor dependency of this plugin only: it is imported
lazily at parse time, so the core and the offline test suite never touch
it. A missing docling installation is a structured ResourceUnavailable
failure, not an ImportError crash.

Parsed blocks use the plugin's own versioned shape (kind/text/page/level),
consumed by the scientific normalizer. When a ParsedDocumentCache is
provided, parsing is skipped on a PDF-hash + parser-fingerprint hit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

from rag_constructor.domain.artifacts import Artifact, parsed_document_artifact
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import ResourceUnavailable
from rag_constructor.storage.parsed_cache import parser_fingerprint

PLUGIN = "docling-pdf-parser"
VERSION = "0.1.0"

_LABEL_KINDS = {
    "section_header": "heading",
    "title": "heading",
    "text": "paragraph",
    "paragraph": "paragraph",
    "caption": "caption",
    "page_header": "page_header",
    "page_footer": "page_footer",
    "footnote": "footnote",
}


class DoclingPdfParser:
    def __init__(
        self,
        *,
        ocr: bool = False,
        extract_tables: bool = False,
        preserve_provenance: bool = True,
        cache: Any = None,
        converter_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._params = {
            "ocr": ocr,
            "extract_tables": extract_tables,
            "preserve_provenance": preserve_provenance,
        }
        self._extract_tables = extract_tables
        self._cache = cache
        self._converter_factory = converter_factory

    def parse(self, source: Artifact, ctx: ExecutionContext) -> Artifact:
        fingerprint = parser_fingerprint(PLUGIN, VERSION, self._params)
        pdf_hash = source.payload["content_hash"]
        if self._cache is not None:
            cached = self._cache.get(pdf_hash, fingerprint)
            if cached is not None:
                ctx.tracer.emit(
                    "parsed_cache_hit",
                    kind="event",
                    payload={"core/pdf_hash": pdf_hash},
                )
                return cached

        result = self._converter(ctx).convert(self._pdf_path(source))
        document = result.document
        parsed = parsed_document_artifact(
            source_artifact_id=source.artifact_id,
            parser={"plugin": PLUGIN, "version": VERSION, "params": self._params},
            content={
                "blocks": list(self._blocks(document)),
                "metadata": self._metadata(document),
            },
            provenance={
                "source_id": source.payload["source_id"],
                "source_pdf": source.payload["uri"],
                "content_hash": pdf_hash,
            },
        )
        if self._cache is not None:
            self._cache.put(pdf_hash, fingerprint, parsed)
        return parsed

    def _converter(self, ctx: ExecutionContext) -> Any:
        if self._converter_factory is not None:
            return self._converter_factory()
        try:
            from docling.document_converter import DocumentConverter
        except ImportError:
            msg = (
                "The 'docling' package is not installed; "
                "docling-pdf-parser requires it at runtime."
            )
            raise ResourceUnavailable(msg, code="DOCLING_UNAVAILABLE", component=PLUGIN) from None
        return DocumentConverter()

    @staticmethod
    def _pdf_path(source: Artifact) -> str:
        uri = source.payload["uri"]
        if uri.startswith("file:"):
            return str(Path(url2pathname(urlparse(uri).path)))
        return uri

    def _blocks(self, document: Any) -> Iterable[dict[str, Any]]:
        for item, _level in document.iterate_items():
            label = getattr(getattr(item, "label", None), "value", None)
            if label is None:
                continue
            if label in ("table", "picture") and not self._extract_tables:
                continue
            kind = _LABEL_KINDS.get(label, label)
            text = getattr(item, "text", "") or ""
            if not text.strip():
                continue
            block: dict[str, Any] = {
                "kind": kind,
                "text": text.strip(),
                "page": self._page(item),
            }
            if kind == "heading":
                block["level"] = int(getattr(item, "level", 1) or 1)
            yield block

    @staticmethod
    def _page(item: Any) -> int | None:
        prov = getattr(item, "prov", None) or []
        for entry in prov:
            page_no = getattr(entry, "page_no", None)
            if page_no is not None:
                return int(page_no)
        return None

    @staticmethod
    def _metadata(document: Any) -> dict[str, Any]:
        name = getattr(document, "name", None)
        return {"title": name} if name else {}
