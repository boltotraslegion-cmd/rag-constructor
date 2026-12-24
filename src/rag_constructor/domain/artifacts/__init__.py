"""Versioned artifact envelope and constructors."""

from rag_constructor.domain.artifacts.base import Artifact, build_artifact
from rag_constructor.domain.artifacts.documents import (
    chunk_artifact,
    normalized_document,
    parsed_document_artifact,
    source_document,
)
from rag_constructor.domain.artifacts.evidence import (
    Evidence,
    build_evidence,
    scientific_provenance,
)
from rag_constructor.domain.artifacts.evaluation import (
    EvaluationDataset,
    EvaluationReport,
    EvaluationSuite,
    GoldAnchor,
    ReleaseManifest,
    VerificationReport,
)
from rag_constructor.domain.artifacts.manifests import (
    BuildManifest,
    IndexManifest,
    RunManifest,
)
from rag_constructor.domain.artifacts.representations import (
    index_artifact,
    representation_artifact,
)
from rag_constructor.domain.artifacts.retrieval import (
    Answer,
    BuiltContext,
    GenerationResult,
    Query,
    RetrievalResult,
    SearchResult,
    built_context,
    retrieval_result,
)

__all__ = [
    "Answer",
    "Artifact",
    "BuildManifest",
    "BuiltContext",
    "EvaluationDataset",
    "EvaluationReport",
    "EvaluationSuite",
    "Evidence",
    "GenerationResult",
    "GoldAnchor",
    "IndexManifest",
    "Query",
    "ReleaseManifest",
    "RetrievalResult",
    "RunManifest",
    "SearchResult",
    "VerificationReport",
    "built_context",
    "build_artifact",
    "build_evidence",
    "chunk_artifact",
    "index_artifact",
    "normalized_document",
    "parsed_document_artifact",
    "representation_artifact",
    "retrieval_result",
    "scientific_provenance",
    "source_document",
]
