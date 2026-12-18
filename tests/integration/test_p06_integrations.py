"""P0.6 real-integration smoke: runs only when the vendor package and the
local service are actually available; skipped in the offline suite."""

import os

import pytest

pytestmark = pytest.mark.integration


def _ollama_base_url() -> str | None:
    host = os.environ.get("OLLAMA_HOST")
    if not host:
        return None
    if not host.startswith("http"):
        host = f"http://{host}"
    return host.replace("0.0.0.0", "127.0.0.1")


def _ollama_reachable(base_url: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=2):
            return True
    except OSError:
        return False


OLLAMA_BASE_URL = _ollama_base_url()


@pytest.mark.skipif(
    not OLLAMA_BASE_URL or not _ollama_reachable(OLLAMA_BASE_URL),
    reason="no reachable Ollama server",
)
def test_ollama_embeds_real_text() -> None:
    from rag_constructor.adapters.ollama import OllamaEmbeddingBuilder
    from rag_constructor.execution import ExecutionContext
    from rag_constructor.execution.errors import ExecutionFailure

    embedder = OllamaEmbeddingBuilder(
        base_url=OLLAMA_BASE_URL, model="qwen3-embedding:0.6b"
    )
    try:
        vector = embedder.embed("entropy of mixing", ExecutionContext(run_id="r", build_id="b"))
    except ExecutionFailure as error:
        pytest.skip(f"Ollama at {OLLAMA_BASE_URL} cannot serve embeddings: {error.message}")
    vector = embedder.embed("entropy of mixing", ExecutionContext(run_id="r", build_id="b"))

    assert len(vector) > 0


def test_qdrant_local_roundtrip(tmp_path) -> None:
    pytest.importorskip("qdrant_client")
    from rag_constructor.adapters.fakes import FakeEmbedder
    from rag_constructor.adapters.qdrant_local import QdrantLocalBackend
    from rag_constructor.domain.artifacts import chunk_artifact
    from rag_constructor.execution import ExecutionContext

    ctx = ExecutionContext(run_id="r", build_id="b")
    chunk = chunk_artifact(
        document_id="doc-1",
        chunk_id="c1",
        content="entropy increases",
        section_path=["Intro"],
        page_range=[1, 1],
        source_span={},
        chunker_fingerprint="fake",
    )
    representation = FakeEmbedder(dimensions=8).build([chunk], ctx)
    backend = QdrantLocalBackend(path=str(tmp_path / "qdrant"), index_id="main")

    index = backend.write(representation, ctx)
    hits = backend.open_store().search("main", [0.0] * 8, top_k=1)

    assert index.kind == "dense-vector-index/v1"
    assert hits[0]["id"] == "c1"


def test_chroma_persistent_roundtrip(tmp_path) -> None:
    pytest.importorskip("chromadb")
    from rag_constructor.adapters.chroma_local import ChromaPersistentBackend
    from rag_constructor.adapters.fakes import FakeEmbedder
    from rag_constructor.domain.artifacts import chunk_artifact
    from rag_constructor.execution import ExecutionContext

    ctx = ExecutionContext(run_id="r", build_id="b")
    chunk = chunk_artifact(
        document_id="doc-1",
        chunk_id="c1",
        content="entropy increases",
        section_path=["Intro"],
        page_range=[1, 1],
        source_span={},
        chunker_fingerprint="fake",
    )
    representation = FakeEmbedder(dimensions=8).build([chunk], ctx)
    backend = ChromaPersistentBackend(path=str(tmp_path / "chroma"), index_id="main")

    index = backend.write(representation, ctx)
    hits = backend.open_store().search("main", [0.0] * 8, top_k=1)

    assert index.kind == "dense-vector-index/v1"
    assert hits[0]["id"] == "c1"


@pytest.mark.skipif(not os.environ.get("KIMI_API_KEY"), reason="no Kimi API key")
def test_kimi_generates_real_answer() -> None:
    from rag_constructor.adapters.kimi import KimiChatGenerator
    from rag_constructor.domain.artifacts import built_context
    from rag_constructor.execution import ExecutionContext

    context = built_context(
        text="[1] The sky is blue.\n(evidence: ev-1)",
        evidence_ids=["ev-1"],
        selection_policy={"citation_style": "evidence-ids", "citations": [{"n": 1, "evidence_id": "ev-1"}]},
    )
    result = KimiChatGenerator().generate(
        context, ExecutionContext(run_id="r", build_id="b")
    )

    assert result.text
