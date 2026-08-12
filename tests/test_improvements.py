"""Regression tests for plan fixes: caches, incremental index, SLA, keep_alive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from llm_index.cache import CacheHub
from llm_index.index import LLMIndexing
from llm_index.indexer import DocumentIndexer
from llm_index.ollama import normalize_keep_alive
from llm_index.rag import RAGEngine


class _FakeClient:
    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.calls = 0

    def is_alive(self) -> bool:
        return True

    def embed_batch(self, model, texts, *, keep_alive=None, batch_size=32, truncate=True):
        self.calls += 1
        rows = []
        for t in texts:
            rng = np.random.default_rng(abs(hash((model, t))) % (2**32))
            rows.append(rng.standard_normal(self.dim).astype(np.float32))
        return np.stack(rows, axis=0)

    def embed(self, model, text, *, keep_alive=None, truncate=True):
        return self.embed_batch(model, [text])[0]

    def generate(self, *args, **kwargs):
        raise RuntimeError("generate should not be called in fast tests")


def test_normalize_keep_alive_minus_one() -> None:
    assert normalize_keep_alive("-1") == -1
    assert normalize_keep_alive(-1) == -1
    assert normalize_keep_alive("30m") == "30m"


def test_cache_hub_disabled_has_no_disk(tmp_path: Path) -> None:
    hub = CacheHub.disabled()
    assert hub.enabled is False
    assert hub.embedding is None
    assert hub.answer is None
    assert hub.stats()["disk_dir"] is None


def test_no_cache_indexer_skips_embedding_cache(tmp_path: Path) -> None:
    client = _FakeClient()
    with DocumentIndexer(
        embed_model="nomic-embed-text",
        client=client,
        caches=False,
        warm=False,
    ) as indexer:
        stats = indexer.index_texts(
            ["Alpha paragraph about indexing systems."],
            sources=["a.md"],
        )
        indexer.save(tmp_path / "idx")
    assert stats.vectors == 1
    assert stats.embed_misses == 1
    assert client.calls >= 1
    assert indexer.caches is not None
    assert indexer.caches.enabled is False
    assert indexer.caches.embedding is None


def test_answer_cache_scoped_by_index_fingerprint(tmp_path: Path) -> None:
    caches = CacheHub.default(tmp_path / "cache")
    rng = np.random.default_rng(0)

    idx_a = LLMIndexing.for_model("nomic-embed-text")
    idx_a.answer_cache = caches.answer
    vecs = rng.standard_normal((4, 768), dtype=np.float32)
    idx_a.add(
        vecs,
        documents=[
            {
                "text": "Corpus A says the capital of indexing is memory.",
                "source": "a.md",
                "checksum": f"a{i}",
            }
            for i in range(4)
        ],
    )
    path_a = idx_a.write(tmp_path / "a")

    idx_b = LLMIndexing.for_model("nomic-embed-text")
    idx_b.answer_cache = caches.answer
    idx_b.add(
        vecs,
        documents=[
            {
                "text": "Corpus B says the capital of indexing is latency.",
                "source": "b.md",
                "checksum": f"b{i}",
            }
            for i in range(4)
        ],
    )
    path_b = idx_b.write(tmp_path / "b")

    client = _FakeClient()
    with RAGEngine.load(
        path_a, caches=caches, client=client, warm=False, mode="fast"
    ) as rag_a:
        # Monkeypatch embed path via client already faked
        rag_a.client = client
        ans_a = rag_a.ask("What is the capital of indexing?", k=2)
        assert ans_a.cache_hit is False
        ans_a2 = rag_a.ask("What is the capital of indexing?", k=2)
        assert ans_a2.cache_hit is True
        assert ans_a2.latency_ms < 500

    with RAGEngine.load(
        path_b, caches=caches, client=client, warm=False, mode="fast"
    ) as rag_b:
        rag_b.client = client
        ans_b = rag_b.ask("What is the capital of indexing?", k=2)
        # Different index fingerprint → must not reuse corpus-A's cached answer.
        assert ans_b.cache_hit is False
        assert "memory" not in ans_b.answer.lower()


def test_generate_budget_falls_back_extractive(tmp_path: Path) -> None:
    class SlowClient(_FakeClient):
        def generate(self, *args, **kwargs):
            import time

            time.sleep(0.2)
            return "slow llm answer"

    caches = CacheHub.disabled()
    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((8, 768), dtype=np.float32)
    index.add(
        vectors,
        documents=[
            {
                "text": "LLMIndexing compresses embeddings for local RAG workloads.",
                "source": "t.md",
                "checksum": f"t{i}",
            }
            for i in range(8)
        ],
    )
    path = index.write(tmp_path / "idx")
    client = SlowClient()
    with RAGEngine.load(
        path, caches=caches, client=client, warm=False, mode="generate", budget_ms=50
    ) as rag:
        rag.client = client
        result = rag.ask("What does LLMIndexing compress?", k=2, mode="generate", budget_ms=50)
    assert "slow llm answer" not in result.answer
    assert "compress" in result.answer.lower() or "embedding" in result.answer.lower()


def test_incremental_source_eviction(tmp_path: Path) -> None:
    client = _FakeClient()
    caches = CacheHub.disabled()
    with DocumentIndexer(
        embed_model="nomic-embed-text",
        client=client,
        caches=caches,
        warm=False,
    ) as indexer:
        indexer.index_texts(
            ["Version one of the document about bees and honey."],
            sources=["doc.md"],
        )
        assert len(indexer.index) == 1
        first_id = next(iter(indexer.index._docs))
        indexer.index_texts(
            ["Version two of the document about bees and honey production."],
            sources=["doc.md"],
        )
        assert first_id not in indexer.index._docs
        assert indexer.index.ids_for_source("doc.md")
        # Unchanged re-index skips
        before = len(indexer.index)
        stats = indexer.index_texts(
            ["Version two of the document about bees and honey production."],
            sources=["doc.md"],
        )
        assert stats.skipped_unchanged >= 1
        assert len(indexer.index) == before
        path = indexer.save(tmp_path / "idx")
        assert path.exists()


def test_purge_missing_removes_absent_sources() -> None:
    client = _FakeClient()
    with DocumentIndexer(
        embed_model="nomic-embed-text",
        client=client,
        caches=False,
        warm=False,
        purge_missing=True,
    ) as indexer:
        indexer.index_texts(
            ["Alpha text here forever.", "Beta text here forever."],
            sources=["a.md", "b.md"],
        )
        assert set(indexer.index.sources()) == {"a.md", "b.md"}
        indexer.index_texts(["Alpha text here forever."], sources=["a.md"])
        assert set(indexer.index.sources()) == {"a.md"}


def test_model_mismatch_raises() -> None:
    index = LLMIndexing.for_model("nomic-embed-text")
    client = _FakeClient(dim=1024)
    with pytest.raises(ValueError, match="dim"):
        DocumentIndexer(
            embed_model="mxbai-embed-large",
            client=client,
            caches=False,
            warm=False,
            index=index,
        )


def test_sync_writes_meta(tmp_path: Path) -> None:
    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(2)
    vectors = rng.standard_normal((4, 768), dtype=np.float32)
    index.add(vectors, documents=[{"text": f"t{i}", "source": "s", "checksum": f"c{i}"} for i in range(4)])
    out = tmp_path / "idx"
    path = index.sync(out)
    assert path is not None
    assert (out / "index.meta.json").exists()
    loaded = LLMIndexing.load(out)
    assert len(loaded) == 4
    assert loaded._docs


def test_search_meta_is_copied() -> None:
    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((4, 768), dtype=np.float32)
    index.add(
        vectors,
        documents=[{"text": f"t{i}", "source": "s", "checksum": f"c{i}"} for i in range(4)],
    )
    hits = index.search(vectors[0], k=1)
    hits[0].meta["text"] = "mutated"
    assert index._docs[hits[0].id]["text"] != "mutated"


def test_fast_ask_deterministic_under_budget(tmp_path: Path) -> None:
    caches = CacheHub.default(tmp_path / "c")
    client = _FakeClient()
    with DocumentIndexer(
        embed_model="nomic-embed-text",
        client=client,
        caches=caches,
        warm=False,
    ) as indexer:
        indexer.index_texts(
            [
                ("LLMIndexing compresses high-dimensional embeddings for local RAG. "
                "It keeps models warm with Ollama keep_alive.")
            ],
            sources=["doc.md"],
        )
        path = indexer.save(tmp_path / "idx")

    with RAGEngine.load(path, caches=caches, client=client, warm=False, mode="fast") as rag:
        rag.client = client
        first = rag.ask("What does LLMIndexing compress?", k=2)
        second = rag.ask("What does LLMIndexing compress?", k=2)
    assert first.latency_ms < 500
    assert second.cache_hit is True
    assert second.latency_ms < 500
    assert "compress" in first.answer.lower() or "embedding" in first.answer.lower()
