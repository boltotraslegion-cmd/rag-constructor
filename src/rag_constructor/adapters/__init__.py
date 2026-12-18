"""Vendor/model adapters and offline doubles (P0.6).

Plugin implementations, not core. Real vendor SDKs and network clients
are imported lazily inside each adapter; `fakes` provides deterministic
offline doubles for the automatic test suite (acceptance scenario 9).
"""

from rag_constructor.adapters.chroma_local import ChromaPersistentBackend
from rag_constructor.adapters.dense_retriever import DenseVectorRetriever
from rag_constructor.adapters.fakes import FakeEmbedder, FakeGenerator
from rag_constructor.adapters.kimi import KimiChatGenerator
from rag_constructor.adapters.ollama import OllamaEmbeddingBuilder
from rag_constructor.adapters.qdrant_local import QdrantLocalBackend
from rag_constructor.adapters.rerankers import (
    BgeCrossEncoderReranker,
    DeterministicOverlapReranker,
)
from rag_constructor.adapters.vector_store import InMemoryVectorStore

__all__ = [
    "BgeCrossEncoderReranker",
    "ChromaPersistentBackend",
    "DenseVectorRetriever",
    "DeterministicOverlapReranker",
    "FakeEmbedder",
    "FakeGenerator",
    "InMemoryVectorStore",
    "KimiChatGenerator",
    "OllamaEmbeddingBuilder",
    "QdrantLocalBackend",
]
