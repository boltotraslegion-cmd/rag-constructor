"""Descriptors of the standard POC plugin set.

These describe plugin identity, contracts and versioned artifact kinds for
compile-time checks only; they contain no vendor SDK knowledge.
"""

from __future__ import annotations

from rag_constructor.plugins.descriptor import PluginDescriptor

BUILTIN_DESCRIPTORS: tuple[PluginDescriptor, ...] = (
    PluginDescriptor(
        name="filesystem-pdf-source",
        version="0.1.0",
        contract="source",
        produces=("source-document/v1",),
    ),
    PluginDescriptor(
        name="docling-pdf-parser",
        version="0.1.0",
        contract="parser",
        produces=("parsed-document/v1",),
        consumes=("source-document/v1",),
    ),
    PluginDescriptor(
        name="scientific-article-normalizer",
        version="0.1.0",
        contract="normalizer",
        produces=("normalized-document/v1",),
        consumes=("parsed-document/v1",),
    ),
    PluginDescriptor(
        name="scientific-section-chunker",
        version="0.1.0",
        contract="chunker",
        produces=("chunk/v1",),
        consumes=("normalized-document/v1",),
    ),
    PluginDescriptor(
        name="ollama-embedding",
        version="0.1.0",
        contract="representation_builder",
        produces=("dense-representation/v1",),
        consumes=("chunk/v1",),
    ),
    PluginDescriptor(
        name="qdrant-local-backend",
        version="0.1.0",
        contract="index_writer",
        produces=("dense-vector-index/v1",),
        consumes=("dense-representation/v1",),
    ),
    PluginDescriptor(
        name="standard-index-builder",
        version="0.1.0",
        contract="index_builder",
        produces=("dense-vector-index/v1",),
    ),
    PluginDescriptor(
        name="dense-vector-retriever",
        version="0.1.0",
        contract="retriever",
        produces=("retrieval-result/v1",),
        consumes=("dense-vector-index/v1",),
    ),
    PluginDescriptor(
        name="bge-cross-encoder-reranker",
        version="0.1.0",
        contract="reranker",
        consumes=("text-chunk/v1",),
    ),
    PluginDescriptor(
        name="document-grouped-search-presenter",
        version="0.1.0",
        contract="search_presenter",
        consumes=("text-chunk/v1",),
    ),
    PluginDescriptor(
        name="scientific-evidence-context-builder",
        version="0.1.0",
        contract="context_builder",
        consumes=("text-chunk/v1",),
    ),
    PluginDescriptor(
        name="kimi-chat-generator",
        version="0.1.0",
        contract="generator",
        produces=("generation-result/v1",),
    ),
    PluginDescriptor(
        name="standard-search-pipeline",
        version="0.1.0",
        contract="pipeline",
    ),
    PluginDescriptor(
        name="standard-query-pipeline",
        version="0.1.0",
        contract="pipeline",
    ),
)
