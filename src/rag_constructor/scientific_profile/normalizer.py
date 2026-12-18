"""Scientific article normalizer plugin (P0.5).

Builds a normalized-document/v1 artifact from a parsed document: headings
form a nested section tree, content blocks attach to their section, and
bibliography sections are excluded from the main text. Exclusions are
recorded in the artifact payload, never dropped silently.
"""

from __future__ import annotations

from typing import Any

from rag_constructor.domain.artifacts import Artifact, normalized_document
from rag_constructor.execution.context import ExecutionContext

PLUGIN = "scientific-article-normalizer"
VERSION = "0.1.0"

BIBLIOGRAPHY_TITLES = frozenset(
    {"references", "bibliography", "список литературы", "литература"}
)


def _is_bibliography(title: str) -> bool:
    return title.strip().lower().rstrip(".:") in BIBLIOGRAPHY_TITLES


NON_MAIN_KINDS = frozenset({"page_header", "page_footer", "footnote"})


class ScientificArticleNormalizer:
    def __init__(
        self,
        *,
        exclude_bibliography: bool = True,
        keep_captions: bool = True,
        main_text_only: bool = True,
    ) -> None:
        self._params = {
            "exclude_bibliography": exclude_bibliography,
            "keep_captions": keep_captions,
            "main_text_only": main_text_only,
        }

    def normalize(self, parsed: Artifact, ctx: ExecutionContext) -> Artifact:
        sections: list[dict[str, Any]] = []
        path_stack: list[tuple[int, str]] = []
        current: dict[str, Any] | None = None

        for block in parsed.payload["content"]["blocks"]:
            if block["kind"] == "heading":
                level = int(block.get("level", 1))
                while path_stack and path_stack[-1][0] >= level:
                    path_stack.pop()
                path_stack.append((level, block["text"]))
                current = {"path": [title for _, title in path_stack], "blocks": []}
                sections.append(current)
                continue
            if not self._keeps(block):
                continue
            if current is None:
                current = {"path": [], "blocks": []}
                sections.append(current)
            current["blocks"].append(block)

        if self._params["exclude_bibliography"]:
            sections, excluded = self._exclude_bibliography(sections)
        else:
            excluded = []

        metadata = dict(parsed.payload["content"].get("metadata", {}))
        source_pdf = parsed.payload.get("provenance", {}).get("source_pdf")
        if source_pdf and "source_pdf" not in metadata:
            metadata["source_pdf"] = source_pdf

        return normalized_document(
            parsed_artifact_id=parsed.artifact_id,
            source_artifact_id=parsed.payload["source_artifact_id"],
            normalizer={"plugin": PLUGIN, "version": VERSION, "params": self._params},
            sections=sections,
            metadata=metadata,
            excluded=excluded,
        )

    def _keeps(self, block: dict[str, Any]) -> bool:
        kind = block["kind"]
        if kind == "caption" and not self._params["keep_captions"]:
            return False
        if kind in NON_MAIN_KINDS and self._params["main_text_only"]:
            return False
        return True

    @staticmethod
    def _exclude_bibliography(
        sections: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        kept: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        excluded_root: list[str] | None = None
        for section in sections:
            path = section["path"]
            if excluded_root is not None:
                if path[: len(excluded_root)] == excluded_root:
                    continue
                excluded_root = None
            if path and _is_bibliography(path[-1]):
                excluded_root = path
                excluded.append({"path": path, "reason": "bibliography"})
                continue
            kept.append(section)
        return kept, excluded
