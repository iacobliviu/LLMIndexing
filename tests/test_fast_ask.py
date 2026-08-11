"""Fast-path (<500ms) answer tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from llm_index.cache import CacheHub
from llm_index.index import LLMIndexing
from llm_index.rag import RAGEngine, extractive_answer
from llm_index.index import SearchHit


def test_extractive_answer_picks_relevant_sentence() -> None:
    hits = [
        SearchHit(
            id=1,
            score=0.9,
            text=(
                "Unrelated preamble about weather. "
                "LLMIndexing compresses high-dimensional embeddings without training. "
                "Something else entirely."
            ),
            source="a.md",
        )
    ]
    ans = extractive_answer("What is LLMIndexing?", hits)
    assert "LLMIndexing" in ans
    assert "compresses" in ans.lower()


def test_ask_fast_under_budget(tmp_path: Path) -> None:
    """With cached embeddings, fast mode must stay under 500ms."""
    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(0)
    # Build a tiny synthetic index — ask will still go through Ollama for embed
    # unless we seed the embedding cache. Seed via CacheHub after first miss
    # is hard without Ollama; instead mock by putting extractive-only path:
    # retrieve needs real embeds. Skip if Ollama down.
    from llm_index.ollama import OllamaClient

    with OllamaClient() as client:
        if not client.is_alive():
            return

    docs = [
        {
            "text": (
                "LLMIndexing is an online vector quantization algorithm from Google Research. "
                "It compresses embeddings without a separate training phase."
            ),
            "source": "tq.md",
            "checksum": "c1",
        },
        {
            "text": (
                "Ollama warming keeps models resident with keep_alive so cold starts disappear."
            ),
            "source": "ow.md",
            "checksum": "c2",
        },
    ]
    # Embed via real Ollama once, then reuse cache for timed asks.
    caches = CacheHub.default(tmp_path / "cache")
    from llm_index.indexer import DocumentIndexer

    with DocumentIndexer(
        embed_model="nomic-embed-text",
        caches=caches,
        warm=True,
        index=index,
    ) as indexer:
        indexer.index_texts([d["text"] for d in docs], sources=[d["source"] for d in docs])
        path = indexer.save(tmp_path / "idx")

    with RAGEngine.load(
        path,
        caches=caches,
        mode="fast",
        budget_ms=500,
        warm=True,
        keep_alive="30m",
    ) as rag:
        # Warm / fill caches outside the timed window.
        _ = rag.ask("What is LLMIndexing?", k=2, mode="fast")
        # Timed request (answer may be cached → should be << 500ms)
        r1 = rag.ask("What is LLMIndexing?", k=2, mode="fast")
        assert r1.latency_ms < 500, f"cached ask too slow: {r1.latency_ms}ms"
        assert r1.within_budget
        assert "LLMIndexing" in r1.answer or "quant" in r1.answer.lower()

        # Fresh question still under budget in fast mode (embed+search+extract).
        r2 = rag.ask("Why does Ollama warming matter?", k=2, mode="fast")
        assert r2.latency_ms < 500, f"fast ask too slow: {r2.latency_ms}ms"
        assert r2.within_budget
