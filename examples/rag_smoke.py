"""Smoke example: warm Ollama → index corpus → ask a question.

Requires:
  ollama serve
  ollama pull nomic-embed-text
  ollama pull llama3.2:3b
"""

from __future__ import annotations

from pathlib import Path

from llm_index import DocumentIndexer, OllamaWarmer, RAGEngine

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
OUT = ROOT / "data" / "index"


def main() -> None:
    print("Warming Ollama models…")
    with OllamaWarmer() as warmer:
        for r in warmer.warm(
            embed_model="nomic-embed-text",
            chat_model="llama3.2:3b",
            keep_alive="30m",
        ):
            print(f"  {r.kind} {r.model}: {'ok' if r.ok else 'FAIL'} ({r.elapsed_ms:.0f}ms)")

    print(f"Indexing {CORPUS} …")
    with DocumentIndexer(embed_model="nomic-embed-text", warm=True) as indexer:
        stats = indexer.index_directory(CORPUS)
        path = indexer.save(OUT)
        print(
            f"  files={stats.files} chunks={stats.chunks} "
            f"dim={stats.dim} bits={stats.bit_width} → {path}"
        )

    print("Asking…")
    with RAGEngine.load(OUT, chat_model="llama3.2:3b") as rag:
        result = rag.ask("What is LLMIndexing and why does memory matter?", k=4)
        print(result.answer)
        print("\nSources:")
        for hit in result.hits:
            print(f"  {hit.score:.4f}  {hit.source}")


if __name__ == "__main__":
    main()
