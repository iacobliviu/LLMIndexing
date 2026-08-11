"""Optimal LLMIndexing profiles for common Ollama embedding models.

Profiles encode the settings that maximize recall / memory tradeoffs for each
embedding family: dimension, bit width, chunking, batch size, and whether to
L2-normalize before encoding (most modern embedders already return unit vectors;
LLMIndexing still expects float32 and benefits from consistent norms).
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Best-indexing preset for one embedding model."""

    name: str
    dim: int
    bit_width: int = 4
    chunk_size: int = 512
    chunk_overlap: int = 64
    embed_batch_size: int = 32
    calibrate_sample: int = 1024
    normalize: bool = True
    keep_alive: str = "30m"
    # Asymmetric retrieval prefixes (nomic / mxbai style). Empty = no prefix.
    document_prefix: str = ""
    query_prefix: str = ""
    notes: str = ""

    def with_overrides(self, **kwargs: object) -> "ModelProfile":
        return replace(self, **kwargs)

    def format_document(self, text: str) -> str:
        if not self.document_prefix:
            return text
        return f"{self.document_prefix}{text}"

    def format_query(self, text: str) -> str:
        if not self.query_prefix:
            return text
        return f"{self.query_prefix}{text}"


# Known Ollama embedding models and tuned LLMIndexing settings.
# 4-bit is the default sweet spot (recall ≈ FAISS PQ, ~8× compression vs fp32).
# Prefer 2-bit only when memory is the hard constraint on huge corpora.
_PROFILES: dict[str, ModelProfile] = {
    "nomic-embed-text": ModelProfile(
        name="nomic-embed-text",
        dim=768,
        bit_width=4,
        chunk_size=512,
        chunk_overlap=64,
        embed_batch_size=64,
        document_prefix="search_document: ",
        query_prefix="search_query: ",
        notes="Strong local embedder; uses Nomic asymmetric task prefixes.",
    ),
    "nomic-embed-text-v1.5": ModelProfile(
        name="nomic-embed-text-v1.5",
        dim=768,
        bit_width=4,
        chunk_size=512,
        chunk_overlap=64,
        embed_batch_size=64,
        document_prefix="search_document: ",
        query_prefix="search_query: ",
    ),
    "mxbai-embed-large": ModelProfile(
        name="mxbai-embed-large",
        dim=1024,
        bit_width=4,
        chunk_size=512,
        chunk_overlap=80,
        embed_batch_size=32,
        document_prefix="",
        query_prefix="Represent this sentence for searching relevant passages: ",
        notes="Higher dim → 4-bit; query prefix improves asymmetric retrieval.",
    ),
    "bge-m3": ModelProfile(
        name="bge-m3",
        dim=1024,
        bit_width=4,
        chunk_size=480,
        chunk_overlap=80,
        embed_batch_size=24,
        notes="Multilingual; moderate batch size to avoid Ollama VRAM spikes.",
    ),
    "bge-large": ModelProfile(
        name="bge-large",
        dim=1024,
        bit_width=4,
        chunk_size=480,
        chunk_overlap=64,
        embed_batch_size=32,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "all-minilm": ModelProfile(
        name="all-minilm",
        dim=384,
        bit_width=4,
        chunk_size=384,
        chunk_overlap=48,
        embed_batch_size=96,
        notes="Low-dim regime: prefer 4-bit (2-bit loses more recall at d=384).",
    ),
    "all-minilm:l6-v2": ModelProfile(
        name="all-minilm:l6-v2",
        dim=384,
        bit_width=4,
        chunk_size=384,
        chunk_overlap=48,
        embed_batch_size=96,
    ),
    "snowflake-arctic-embed": ModelProfile(
        name="snowflake-arctic-embed",
        dim=1024,
        bit_width=4,
        chunk_size=512,
        chunk_overlap=64,
        embed_batch_size=32,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "snowflake-arctic-embed2": ModelProfile(
        name="snowflake-arctic-embed2",
        dim=1024,
        bit_width=4,
        chunk_size=512,
        chunk_overlap=64,
        embed_batch_size=32,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "embeddinggemma": ModelProfile(
        name="embeddinggemma",
        dim=768,
        bit_width=4,
        chunk_size=512,
        chunk_overlap=64,
        embed_batch_size=48,
        document_prefix="title: none | text: ",
        query_prefix="task: search result | query: ",
    ),
    "qwen3-embedding": ModelProfile(
        name="qwen3-embedding",
        dim=1024,
        bit_width=4,
        chunk_size=512,
        chunk_overlap=80,
        embed_batch_size=24,
        query_prefix="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
    ),
    # Chat / generative models are not embedders; profiles exist so warming can
    # still attach a keep_alive policy when used as the RAG LLM.
    "llama3.2": ModelProfile(
        name="llama3.2",
        dim=0,
        keep_alive="15m",
        notes="Chat model — not for embedding; used as RAG generator.",
    ),
    "llama3.2:3b": ModelProfile(
        name="llama3.2:3b",
        dim=0,
        keep_alive="15m",
        notes="Chat model — not for embedding; used as RAG generator.",
    ),
    "llama3.1": ModelProfile(
        name="llama3.1",
        dim=0,
        keep_alive="15m",
        notes="Chat model — not for embedding; used as RAG generator.",
    ),
    "mistral": ModelProfile(
        name="mistral",
        dim=0,
        keep_alive="15m",
        notes="Chat model — not for embedding; used as RAG generator.",
    ),
    "qwen2.5": ModelProfile(
        name="qwen2.5",
        dim=0,
        keep_alive="15m",
        notes="Chat model — not for embedding; used as RAG generator.",
    ),
    "phi3": ModelProfile(
        name="phi3",
        dim=0,
        keep_alive="10m",
        notes="Chat model — not for embedding; used as RAG generator.",
    ),
}


def list_profiles() -> list[ModelProfile]:
    return sorted(_PROFILES.values(), key=lambda p: p.name)


def get_profile(model: str, *, dim: int | None = None) -> ModelProfile:
    """Resolve a best-indexing profile for an Ollama model name.

    Exact match first, then longest prefix match (e.g. ``nomic-embed-text:latest``
    → ``nomic-embed-text``). Unknown embedders get a safe 4-bit default; pass
    ``dim`` (or let the indexer probe Ollama) so the index is sized correctly.
    """
    key = model.strip()
    if key in _PROFILES:
        profile = _PROFILES[key]
    else:
        # Strip tag: "nomic-embed-text:latest" → "nomic-embed-text"
        base = key.split(":", 1)[0]
        if base in _PROFILES:
            profile = _PROFILES[base]
        else:
            matches = [name for name in _PROFILES if key.startswith(name) or base.startswith(name)]
            if matches:
                best = max(matches, key=len)
                profile = _PROFILES[best]
            else:
                profile = ModelProfile(
                    name=key,
                    dim=dim or 768,
                    bit_width=4,
                    notes="Unknown model — using safe 4-bit LLMIndexing defaults.",
                )

    if dim is not None and dim > 0 and dim != profile.dim:
        return profile.with_overrides(dim=dim, name=key)
    if key != profile.name:
        return profile.with_overrides(name=key)
    return profile


def is_embedding_profile(profile: ModelProfile) -> bool:
    return profile.dim > 0
