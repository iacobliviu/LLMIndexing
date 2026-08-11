"""Tests for embedding + search caches."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from llm_index.cache import EmbeddingCache, SearchCache, embed_with_cache
from llm_index.index import LLMIndexing


class _FakeClient:
    def __init__(self) -> None:
        self.calls = 0

    def embed_batch(self, model, texts, *, keep_alive=None, batch_size=32, truncate=True):
        self.calls += 1
        # Deterministic fake vectors from text length.
        rows = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            rows.append(rng.standard_normal(16).astype(np.float32))
        return np.stack(rows, axis=0)


def test_embedding_cache_memory_and_disk(tmp_path: Path) -> None:
    cache = EmbeddingCache(memory_size=32, disk_dir=tmp_path)
    client = _FakeClient()
    texts = ["alpha", "beta", "alpha"]

    v1, m1 = embed_with_cache(client, "m", texts, cache=cache, batch_size=8)
    assert m1["misses"] == 2  # alpha, beta (second alpha hits mem)
    assert m1["hits"] == 1
    assert client.calls == 1
    assert v1.shape == (3, 16)

    # Fresh cache object reading from disk — should not call client.
    cache2 = EmbeddingCache(memory_size=32, disk_dir=tmp_path)
    client2 = _FakeClient()
    v2, m2 = embed_with_cache(client2, "m", ["alpha", "beta"], cache=cache2)
    assert m2["hits"] == 2
    assert m2["misses"] == 0
    assert client2.calls == 0
    np.testing.assert_allclose(v2[0], v1[0])


def test_search_cache_hit_and_invalidate() -> None:
    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((32, 768), dtype=np.float32)
    index.add(vectors, documents=[{"text": f"t{i}", "checksum": f"c{i}"} for i in range(32)])

    q = vectors[0]
    h1 = index.search(q, k=3)
    assert index.search_cache is not None
    assert index.search_cache.stats.misses == 1

    h2 = index.search(q, k=3)
    assert index.search_cache.stats.hits == 1
    assert [x.id for x in h1] == [x.id for x in h2]

    index.add(vectors[:1], documents=[{"text": "new", "checksum": "new"}])
    _ = index.search(q, k=3)
    # Invalidation bumped epoch → previous entry not reused as a hit.
    assert index.search_cache.stats.misses >= 2


def test_checksum_skip() -> None:
    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((4, 768), dtype=np.float32)
    index.add(
        vectors,
        documents=[{"text": f"t{i}", "checksum": f"chk{i}", "source": "s"} for i in range(4)],
    )
    assert index.known_checksum("chk2") is not None
    assert index.known_checksum("missing") is None


def test_embed_with_cache_without_cache_calls_client() -> None:
    client = _FakeClient()
    vecs, meta = embed_with_cache(client, "m", ["a", "b"], cache=None)
    assert meta["misses"] == 2
    assert client.calls == 1
    assert vecs.shape[0] == 2
