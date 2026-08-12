"""Memory-growth / leak regression checks (no live Ollama required)."""

from __future__ import annotations

import gc
import resource
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from llm_index.index import LLMIndexing
from llm_index.ollama import OllamaClient


def _rss_kb() -> int:
    # ru_maxrss is bytes on macOS, kilobytes on Linux.
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage)


def test_repeated_load_does_not_grow_unbounded(tmp_path: Path) -> None:
    """Previously LLMIndexing.load() allocated an empty engine then replaced it."""
    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((128, 768), dtype=np.float32)
    index.add(vectors, documents=[{"text": f"t{i}", "source": "m"} for i in range(128)])
    out = tmp_path / "idx"
    index.write(out)

    gc.collect()
    tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[1]

    peaks: list[int] = []
    for _ in range(40):
        loaded = LLMIndexing.load(out)
        _ = loaded.search(vectors[0], k=5)
        del loaded
        gc.collect()
        peaks.append(tracemalloc.get_traced_memory()[1])

    final_peak = peaks[-1]
    early = max(peaks[:5])
    # Allow modest allocator noise, but reject clear linear growth.
    assert final_peak < early * 2.5 + 5_000_000, (
        f"suspected leak: early_peak={early} final_peak={final_peak} peaks={peaks[-5:]}"
    )
    # Absolute ceiling relative to baseline after many loads.
    assert final_peak - baseline < 40_000_000, (
        f"peak grew too much vs baseline: {final_peak - baseline}"
    )
    tracemalloc.stop()


def test_add_remove_keeps_docs_and_index_aligned() -> None:
    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(2)
    for round_i in range(20):
        vectors = rng.standard_normal((32, 768), dtype=np.float32)
        ids = index.add(
            vectors,
            documents=[{"text": f"r{round_i}-{i}", "source": "m"} for i in range(32)],
        )
        for doc_id in ids[::2]:
            index.remove(doc_id)
        # Sidecar must not retain removed ids; remaining docs stay in engine.
        for doc_id in ids[::2]:
            assert doc_id not in index._docs
            assert doc_id not in index
        assert all(doc_id in index for doc_id in index._docs)
        assert len(index._docs) == (round_i + 1) * 16


def test_ollama_client_close_releases_httpx() -> None:
    clients = []
    for _ in range(50):
        c = OllamaClient()
        clients.append(c)
        c.close()
    # After close, internal client is cleared.
    assert all(getattr(c, "_client", None) is None for c in clients)


def _ollama_alive() -> bool:
    try:
        with OllamaClient() as client:
            return client.is_alive()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _ollama_alive(), reason="Ollama is not running")
def test_search_loop_rss_stable(tmp_path: Path) -> None:
    """Soft RSS check: many retrieve cycles should not balloon max RSS unboundedly."""
    from llm_index.rag import RAGEngine

    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((64, 768), dtype=np.float32)
    index.add(vectors, documents=[{"text": f"d{i}", "source": "m"} for i in range(64)])
    path = index.write(tmp_path / "idx")

    with RAGEngine.load(path, chat_model="llama3.2:3b", warm=True) as rag:
        gc.collect()
        before = _rss_kb()
        for i in range(30):
            rag.retrieve(f"query number {i} about LLMIndexing", k=3)
        gc.collect()
        after = _rss_kb()

    # ru_maxrss is a high-water mark; allow growth from first model warm, but
    # reject multi-hundred-MB creep during the loop alone.
    # On macOS units are bytes; normalize roughly.
    delta = after - before
    # If macOS bytes: 200MB = 200e6; if Linux KB: 200MB = 200000
    limit = 250_000_000 if after > 10_000_000 else 250_000
    assert delta < limit, f"RSS high-water grew by {delta} (before={before}, after={after})"
