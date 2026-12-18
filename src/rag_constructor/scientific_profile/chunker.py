"""Scientific section-aware chunker plugin (P0.5).

Chunks a normalized document section by section: a chunk never crosses a
section boundary, keeps the section path and the PDF page range of the
words it contains, and carries the chunker fingerprint. Token counting is
a deterministic whitespace-word estimate. Chunk ids are stable: they are
derived from the document id and the chunk position, so re-indexing an
unchanged document reproduces the same chunks.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from rag_constructor.domain.artifacts import Artifact, chunk_artifact
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.hashing import hash_canonical

PLUGIN = "scientific-section-chunker"
VERSION = "0.1.0"


class ScientificSectionChunker:
    def __init__(
        self,
        *,
        max_tokens: int = 900,
        overlap_tokens: int = 80,
        include_section_path: bool = True,
        keep_page_provenance: bool = True,
    ) -> None:
        if overlap_tokens >= max_tokens:
            msg = f"overlap_tokens ({overlap_tokens}) must be smaller than max_tokens ({max_tokens})."
            raise ValueError(msg)
        self._max_tokens = max_tokens
        self._overlap_tokens = overlap_tokens
        self._include_section_path = include_section_path
        self._keep_page_provenance = keep_page_provenance
        self._fingerprint = hash_canonical(
            {
                "plugin": PLUGIN,
                "version": VERSION,
                "params": {
                    "max_tokens": max_tokens,
                    "overlap_tokens": overlap_tokens,
                    "include_section_path": include_section_path,
                    "keep_page_provenance": keep_page_provenance,
                },
            }
        )

    def chunk(self, document: Artifact, ctx: ExecutionContext) -> Iterable[Artifact]:
        document_id = document.artifact_id
        source_pdf = document.payload.get("metadata", {}).get("source_pdf")
        position = 0
        for section in document.payload["sections"]:
            words = self._section_words(section)
            for start in self._windows(len(words)):
                end = min(start + self._max_tokens, len(words))
                window = words[start:end]
                if not window:
                    continue
                pages = [page for _, page in window if page is not None]
                if pages and self._keep_page_provenance:
                    page_range = [min(pages), max(pages)]
                elif pages:
                    page_range = self._section_page_range(section)
                else:
                    page_range = [1, 1]
                section_path = section["path"] if self._include_section_path else []
                source_span: dict[str, Any] = {
                    "section_path": list(section["path"]),
                    "word_start": start,
                    "word_end": end,
                }
                if source_pdf:
                    source_span["source_pdf"] = source_pdf
                yield chunk_artifact(
                    document_id=document_id,
                    chunk_id=f"{document_id}:{position}",
                    content=" ".join(word for word, _ in window),
                    section_path=list(section_path),
                    page_range=page_range,
                    source_span=source_span,
                    chunker_fingerprint=self._fingerprint,
                )
                position += 1

    def _windows(self, word_count: int) -> Iterable[int]:
        if word_count <= self._max_tokens:
            yield 0
            return
        step = self._max_tokens - self._overlap_tokens
        start = 0
        while start < word_count:
            yield start
            if start + self._max_tokens >= word_count:
                return
            start += step

    @staticmethod
    def _section_words(section: dict[str, Any]) -> list[tuple[str, int | None]]:
        words: list[tuple[str, int | None]] = []
        for block in section["blocks"]:
            for word in block["text"].split():
                words.append((word, block.get("page")))
        return words

    @staticmethod
    def _section_page_range(section: dict[str, Any]) -> list[int]:
        pages = [b["page"] for b in section["blocks"] if b.get("page") is not None]
        return [min(pages), max(pages)] if pages else [1, 1]
