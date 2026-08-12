# llm-index

**LLMIndexing + Ollama warming + caches + sub-500ms answers.**

Default `ask` uses **fast mode**: LLMIndexing retrieve + extractive answer from
top chunks (no chat-model round-trip). Local LLM generation alone often takes
multiple seconds, so chat generation is opt-in via `--mode generate`.

Also includes durable embedding cache, search LRU, answer cache, and Ollama
warming.

## Install

```bash
cd llm-index
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Default `ask` targets **sub-500ms** with extractive answers. `mode=generate`
rarely meets that budget on CPU and falls back to extractive when time runs out.

## Quick start

```bash
llm-index warm -e nomic-embed-text -c llama3.2:3b --keep-alive 30m
llm-index index ./data/corpus -o ./data/index -e nomic-embed-text
llm-index search ./data/index "What is LLMIndexing?"
llm-index ask ./data/index "What is LLMIndexing?"
llm-index ask ./data/index "What is LLMIndexing?" --mode generate --budget-ms 500
llm-index cache stats
```

## Python API

```python
from llm_index import LLMIndexing, DocumentIndexer, RAGEngine, OllamaWarmer, CacheHub

index = LLMIndexing.for_model("nomic-embed-text")

caches = CacheHub.default("~/.cache/llm-index")
with DocumentIndexer(embed_model="nomic-embed-text", caches=caches, warm=True) as indexer:
    stats = indexer.index_directory("./data/corpus")
    indexer.save("./data/index")

with RAGEngine.load("./data/index", mode="fast", budget_ms=500, caches=caches) as rag:
    result = rag.ask("What is LLMIndexing?")
    assert result.latency_ms < 500
```

## License

MIT
