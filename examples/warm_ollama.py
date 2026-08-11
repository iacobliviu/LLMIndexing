"""Warm Ollama embed + chat models without indexing."""

from llm_index import OllamaWarmer


def main() -> None:
    with OllamaWarmer() as warmer:
        results = warmer.warm(
            embed_model="nomic-embed-text",
            chat_model="llama3.2:3b",
            keep_alive="-1",  # keep resident until explicitly unloaded
        )
    for r in results:
        mark = "✓" if r.ok else "✗"
        print(f"{mark} {r.kind:8} {r.model:24} {r.elapsed_ms:8.0f}ms  {r.detail}")


if __name__ == "__main__":
    main()
