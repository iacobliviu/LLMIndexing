"""Fast-path (<500ms) answer tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_index.index import SearchHit
from llm_index.rag import extractive_answer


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


@pytest.mark.integration
def test_ask_fast_under_budget(tmp_path: Path) -> None:
    """With cached embeddings, fast mode must stay under 500ms."""
    from llm_index.cache import CacheHub
    from llm_index.index import LLMIndexing
    from llm_index.indexer import DocumentIndexer
    from llm_index.ollama import OllamaClient
    from llm_index.rag import RAGEngine

    with OllamaClient() as client:
        if not client.is_alive():
            pytest.skip("Ollama is not running")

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
    caches = CacheHub.default(tmp_path / "cache")
    index = LLMIndexing.for_model("nomic-embed-text")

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
        _ = rag.ask("What is LLMIndexing?", k=2, mode="fast")
        r1 = rag.ask("What is LLMIndexing?", k=2, mode="fast")
        assert r1.latency_ms < 500, f"cached ask too slow: {r1.latency_ms}ms"
        assert r1.within_budget
        assert r1.cache_hit is True
        assert "LLMIndexing" in r1.answer or "quant" in r1.answer.lower()

        r2 = rag.ask("Why does Ollama warming matter?", k=2, mode="fast")
        assert r2.latency_ms < 500, f"fast ask too slow: {r2.latency_ms}ms"
        assert r2.within_budget
