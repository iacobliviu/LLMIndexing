Ollama model warming
====================

Ollama unloads models from memory after a default idle window (usually five
minutes). The next request then pays a cold-start cost while weights are
copied into GPU or system RAM.

Warming sends a tiny request with keep_alive so the model stays loaded:

- Embedding models: POST /api/embed with keep_alive
- Chat models: POST /api/generate or /api/chat with keep_alive

A keep_alive of -1 pins the model indefinitely for the current Ollama process.
Duration strings such as 30m or 1h are usually better for shared machines.

For RAG, warm both the embedding model and the chat model before serving
traffic. That removes cold starts from retrieval and from generation.
