"""Filesystem PDF source plugin (P0.5).

Enumerates PDF files under a root directory and yields source-document/v1
artifacts. Enumeration is deterministic: documents are sorted by their
relative POSIX path, so repeated builds over an unchanged corpus produce
identical artifact sequences.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable
from pathlib import Path

from rag_constructor.domain.artifacts import Artifact, source_document
from rag_constructor.execution.context import ExecutionContext
from rag_constructor.execution.errors import ResourceUnavailable
from rag_constructor.hashing import hash_file

PLUGIN = "filesystem-pdf-source"
VERSION = "0.1.0"


class FilesystemPdfSource:
    def __init__(
        self,
        *,
        root: str | Path,
        include: Iterable[str] = ("**/*.pdf",),
        recursive: bool = True,
    ) -> None:
        self._root = Path(root)
        self._include = tuple(include)
        self._recursive = recursive

    def iter_documents(self, ctx: ExecutionContext) -> Iterable[Artifact]:
        if not self._root.is_dir():
            msg = f"PDF source root '{self._root}' does not exist or is not a directory."
            raise ResourceUnavailable(msg, code="SOURCE_ROOT_MISSING", component=PLUGIN)
        for path in self._iter_paths():
            relative = path.relative_to(self._root).as_posix()
            yield source_document(
                source_id=relative,
                uri=path.resolve().as_uri(),
                content_hash=hash_file(path),
                metadata={"filename": path.name, "size_bytes": path.stat().st_size},
            )

    def _iter_paths(self) -> Iterable[Path]:
        walker = self._root.rglob("*") if self._recursive else self._root.glob("*")
        matched = [
            path
            for path in walker
            if path.is_file() and self._matches(path.relative_to(self._root).as_posix())
        ]
        return sorted(matched, key=lambda p: p.relative_to(self._root).as_posix())

    def _matches(self, relative: str) -> bool:
        for pattern in self._include:
            if fnmatch.fnmatch(relative, pattern):
                return True
            if pattern.startswith("**/") and fnmatch.fnmatch(relative, pattern[3:]):
                return True
        return False
