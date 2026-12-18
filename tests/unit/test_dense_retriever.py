"""DenseVectorRetriever: query embedding + store search -> Evidence (P0.6).

NoResults on an empty index is a correct domain outcome, not a failure.
"""

import pytest

from rag_constructor.adapters.dense_retriever import DenseVectorRetriever
from rag_constructor.adapters.fakes import FakeEmbedder
from rag_constructor.adapters.vector_store import InMemoryVectorStore
from rag_constructor.domain.artifacts import Query, chunk_artifact
from rag_constructor.execution import ExecutionContext
from rag_constructor.execution.errors import NoResults


def make_ctx() -> ExecutionContext:
    return ExecutionContext(run_id="run-1", build_id="build-1")


def make_chunk(chunk_id: str, content: str):
    return chunk_artifact(
        document_id="doc-1",
        chunk_id=chunk_id,
        content=content,
        section_path=["Theory"],
        page_range=[2, 3],
        source_span={"section_path": ["Theory"], "word_start": 0, "word_end": 3, "source_pdf": "corpus/paper.pdf"},
        chunker_fingerprint="fake-chunker@0.0.1",
    )


def make_store(embedder: FakeEmbedder) -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    store.create_collection("main", size=8, distance="cosine")
    points = [
        {
            "id": chunk.payload["chunk_id"],
            "vector": embedder.embed(chunk.payload["content"]),
            "payload": chunk.payload,
        }
        for chunk in [
            make_chunk("c1", "entropy of mixing ideal gases"),
            make_chunk("c2", "titration of weak acids"),
        ]
    ]
    store.upsert("main", points)
    return store


def make_retriever(store: InMemoryVectorStore, top_k: int = 5) -> DenseVectorRetriever:
    return DenseVectorRetriever(
        embedder=FakeEmbedder(dimensions=8), store=store, index_id="main", top_k=top_k
    )


def test_retrieves_candidates_with_scores_and_provenance() -> None:
    retriever = make_retriever(make_store(FakeEmbedder(dimensions=8)))

    result = retriever.retrieve(Query(text="entropy of mixing ideal gases"), make_ctx())

    assert result.retriever["plugin"] == "dense-vector-retriever"
    assert result.index_id == "main"
    assert result.query_hash == Query(text="entropy of mixing ideal gases").query_hash
    first = result.candidates[0]
    assert first.kind == "text-chunk/v1"
    assert first.provenance["chunk_id"] == "c1"
    assert first.provenance["source_pdf"] == "corpus/paper.pdf"
    assert first.provenance["source_document_id"] == "doc-1"
    assert first.provenance["page_range"] == [2, 3]
    assert first.provenance["section_path"] == ["Theory"]
    assert first.scores["retrieval_rank"] == 1
    assert first.scores["retrieval_score"] == pytest.approx(1.0, abs=1e-6)


def test_top_k_limits_candidates() -> None:
    retriever = make_retriever(make_store(FakeEmbedder(dimensions=8)), top_k=1)

    result = retriever.retrieve(Query(text="entropy"), make_ctx())

    assert len(result.candidates) == 1


def test_empty_index_is_no_results_domain_outcome() -> None:
    store = InMemoryVectorStore()
    store.create_collection("main", size=8, distance="cosine")

    with pytest.raises(NoResults):
        make_retriever(store).retrieve(Query(text="anything"), make_ctx())
