LLMIndexing for vector search
=============================

LLMIndexing is a local compressed vector index for LLM embeddings.
It packs high-dimensional vectors into 2 or 4 bits per coordinate and
searches them with fast SIMD kernels.

A corpus of 10 million float32 vectors at 1536 dimensions needs about 31 GB
of RAM. With LLMIndexing at 2-bit width, the same corpus fits in roughly 4 GB
and can be searched quickly on a laptop or private VPC.


Why local RAG cares
-------------------

Privacy-sensitive retrieval benefits from a fully local stack:

1. An open embedding model served by Ollama.
2. A compressed LLMIndexing vector store that stays on disk / in process memory.
3. A local chat model for answer generation.

Cold starts hurt UX. Warming Ollama models with keep_alive keeps the embedder
and the chat model resident so the first query is fast.


Best indexing defaults
----------------------

For most Ollama embedding models, 4-bit LLMIndexing is the sweet spot:
strong recall with about 8x compression versus float32.

Low-dimensional models such as all-MiniLM (384-d) should prefer 4-bit over
2-bit, because low-dim regimes lose more recall at aggressive compression.

Chunk text into semantically coherent windows sized for the embedder.
Paragraph-aware packing with a modest overlap preserves continuity across
boundaries without exploding the number of vectors.
