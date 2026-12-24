"""Instantiate plugin components from a resolved SystemSpec.

The factory is the composition root: it maps the locked plugin pins of a
build onto concrete classes and resolves {"component": ...} references.
The core never imports this module; vendor SDKs stay inside the adapters.

`overrides` substitutes component instances by name — the declared seam
that lets tests replace vendor parts (docling converter, Kimi generator)
without changing any pipeline (acceptance scenario 9).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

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
from rag_constructor.execution.errors import ContractError
from rag_constructor.presenters import DocumentGroupedSearchPresenter
from rag_constructor.runtime import (
    StandardIndexBuilder,
    StandardQueryPipeline,
    StandardSearchPipeline,
)
from rag_constructor.scientific_profile import (
    DoclingPdfParser,
    FilesystemPdfSource,
    ScientificArticleNormalizer,
    ScientificEvidenceContextBuilder,
    ScientificSectionChunker,
)
from rag_constructor.storage.parsed_cache import ParsedDocumentCache

_SIMPLE_COMPONENTS: dict[str, type] = {
    "filesystem-pdf-source": FilesystemPdfSource,
    "scientific-article-normalizer": ScientificArticleNormalizer,
    "scientific-section-chunker": ScientificSectionChunker,
    "scientific-evidence-context-builder": ScientificEvidenceContextBuilder,
    "document-grouped-search-presenter": DocumentGroupedSearchPresenter,
    "deterministic-overlap-reranker": DeterministicOverlapReranker,
    "bge-cross-encoder-reranker": BgeCrossEncoderReranker,
    "ollama-embedding": OllamaEmbeddingBuilder,
    "fake-embedder": FakeEmbedder,
    "kimi-chat-generator": KimiChatGenerator,
    "fake-generator": FakeGenerator,
}

_BACKENDS: dict[str, type] = {
    "qdrant-local-backend": QdrantLocalBackend,
    "chroma-persistent-backend": ChromaPersistentBackend,
}


def _unknown_plugin(plugin: str, role: str) -> ContractError:
    return ContractError(
        f"Plugin '{plugin}' declared as {role} cannot be instantiated: "
        "no implementation is registered for it.",
        code="UNKNOWN_PLUGIN",
        component=plugin,
    )


class ComponentFactory:
    def __init__(
        self,
        resolved_spec: Mapping[str, Any],
        *,
        build_dir: str | Path,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self._spec = resolved_spec
        self._build_dir = Path(build_dir)
        self._overrides = dict(overrides or {})
        self._instances: dict[str, Any] = {}

    def component(self, name: str) -> Any:
        if name not in self._instances:
            if name in self._overrides:
                self._instances[name] = self._overrides[name]
            else:
                self._instances[name] = self._construct(self._component_entry(name))
        return self._instances[name]

    def index_builder(self, index_name: str) -> StandardIndexBuilder:
        index = self._index_entry(index_name)
        entry = self._component_entry(index["builder"]["component"])
        if entry["plugin"] != "standard-index-builder":
            raise _unknown_plugin(entry["plugin"], "index builder")
        config = entry["config"]
        return StandardIndexBuilder(
            source=self.component(config["source"]["component"]),
            parser=self.component(config["parser"]["component"]),
            normalizer=self.component(config["normalizer"]["component"]),
            chunker=self.component(config["chunker"]["component"]),
            representation=self.component(config["representation"]["component"]),
            backend=self._backend_for_index(index_name),
            index_kind=index["artifact"]["kind"],
        )

    def pipeline(self, pipeline_name: str) -> Any:
        pipelines = self._spec.get("pipelines", {})
        if pipeline_name not in pipelines:
            raise ContractError(
                f"Pipeline '{pipeline_name}' is not declared in the build.",
                code="UNKNOWN_PIPELINE",
                component=pipeline_name,
            )
        entry = pipelines[pipeline_name]
        config = entry["config"]
        index_name = config["index"]["index"]
        retriever = self._retriever(config["retriever"], index_name)
        reranker_ref = config.get("reranker")
        reranker = (
            self.component(reranker_ref["component"]) if reranker_ref else None
        )
        plugin = entry["plugin"]
        if plugin == "standard-search-pipeline":
            return StandardSearchPipeline(
                name=pipeline_name,
                version=entry["version"],
                retriever=retriever,
                presenter=self.component(config["presenter"]["component"]),
                reranker=reranker,
            )
        if plugin == "standard-query-pipeline":
            return StandardQueryPipeline(
                name=pipeline_name,
                version=entry["version"],
                retriever=retriever,
                context_builder=self.component(config["context_builder"]["component"]),
                generator=self.component(config["generator"]["component"]),
                reranker=reranker,
            )
        raise _unknown_plugin(plugin, "pipeline")

    def _construct(self, entry: Mapping[str, Any]) -> Any:
        plugin = entry["plugin"]
        config = dict(entry.get("config", {}))
        if plugin == "docling-pdf-parser":
            cache = None
            if config.pop("cache_parsed_documents", False):
                cache = ParsedDocumentCache(
                    self._build_dir / "runtime" / "parsed-cache"
                )
            return DoclingPdfParser(cache=cache, **config)
        cls = _SIMPLE_COMPONENTS.get(plugin)
        if cls is None:
            raise _unknown_plugin(plugin, "component")
        return cls(**config)

    def _retriever(self, ref: Mapping[str, Any], index_name: str) -> Any:
        name = ref["component"]
        if name in self._overrides:
            return self._overrides[name]
        entry = self._component_entry(name)
        if entry["plugin"] != "dense-vector-retriever":
            raise _unknown_plugin(entry["plugin"], "retriever")
        config = entry.get("config", {})
        embedder = self.component(config["query_representation"]["component"])
        return DenseVectorRetriever(
            embedder=embedder,
            store=self._backend_for_index(index_name).open_store(),
            index_id=index_name,
            top_k=config.get("top_k", 25),
        )

    def _backend_for_index(self, index_name: str) -> Any:
        key = f"backend:{index_name}"
        if key not in self._instances:
            index = self._index_entry(index_name)
            builder = self._component_entry(index["builder"]["component"])
            entry = self._component_entry(builder["config"]["backend"]["component"])
            cls = _BACKENDS.get(entry["plugin"])
            if cls is None:
                raise _unknown_plugin(entry["plugin"], "index backend")
            self._instances[key] = cls(
                index_id=index_name, **entry.get("config", {})
            )
        return self._instances[key]

    def _component_entry(self, name: str) -> Mapping[str, Any]:
        components = self._spec.get("components", {})
        if name not in components:
            raise ContractError(
                f"Component '{name}' is not declared in the build.",
                code="UNKNOWN_COMPONENT",
                component=name,
            )
        return components[name]

    def _index_entry(self, index_name: str) -> Mapping[str, Any]:
        indexes = self._spec.get("indexes", {})
        if index_name not in indexes:
            raise ContractError(
                f"Index '{index_name}' is not declared in the build.",
                code="UNKNOWN_INDEX",
                component=index_name,
            )
        return indexes[index_name]
