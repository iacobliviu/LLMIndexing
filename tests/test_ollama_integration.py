"""Integration tests against a live Ollama daemon (skipped if unreachable)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_index.indexer import DocumentIndexer
from llm_index.ollama import OllamaClient, OllamaWarmer
from llm_index.rag import RAGEngine

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus"


def _ollama_reachable() -> bool:
    try:
        with OllamaClient(timeout=3.0) as client:
            return client.is_alive()
    except Exception:  # noqa: BLE001
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _ollama_reachable(), reason="Ollama is not running"),
]


def test_warm_embed() -> None:
    with OllamaWarmer() as warmer:
        result = warmer.warm_embed("nomic-embed-text", keep_alive="5m")
    assert result.ok, result.detail
    assert "dim=" in result.detail


def test_index_and_ask(tmp_path) -> None:
    out = tmp_path / "index"
    with DocumentIndexer(embed_model="nomic-embed-text", warm=True) as indexer:
        stats = indexer.index_directory(CORPUS)
        indexer.save(out)
    assert stats.chunks >= 1
    assert stats.warmed

    with RAGEngine.load(out, chat_model="llama3.2:3b", warm=True, mode="fast", budget_ms=500) as rag:
        hits = rag.retrieve("LLMIndexing compression memory", k=3)
        assert hits
        answer = rag.ask("In one sentence, what is LLMIndexing?", k=3, mode="fast")
    assert answer.answer
    assert answer.hits
    assert answer.latency_ms < 500, f"fast ask exceeded budget: {answer.latency_ms}ms"
    assert answer.within_budget
