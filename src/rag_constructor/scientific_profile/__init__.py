"""Scientific PDF product profile plugin implementations (P0.5).

These are plugin implementations, not core: the core never imports them.
Vendor SDKs (docling) are imported lazily inside the adapter only.
"""

from rag_constructor.scientific_profile.chunker import ScientificSectionChunker
from rag_constructor.scientific_profile.context_builder import (
    ScientificEvidenceContextBuilder,
)
from rag_constructor.scientific_profile.docling_parser import DoclingPdfParser
from rag_constructor.scientific_profile.normalizer import ScientificArticleNormalizer
from rag_constructor.scientific_profile.sources import FilesystemPdfSource

__all__ = [
    "DoclingPdfParser",
    "FilesystemPdfSource",
    "ScientificArticleNormalizer",
    "ScientificEvidenceContextBuilder",
    "ScientificSectionChunker",
]
