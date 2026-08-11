"""Document ingest pipeline: chunk → cached embed (Ollama) → LLMIndexing index."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from llm_index.cache import CacheHub, embed_with_cache
from llm_index.chunking import Chunk, chunk_text
from llm_index.index import LLMIndexing
from llm_index.ollama import OllamaClient, OllamaWarmer
from llm_index.profiles import ModelProfile, get_profile, is_embedding_profile


_TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".csv", ".json", ".py", ".ts", ".js"}


@dataclass
class IndexStats:
    files: int = 0
    chunks: int = 0
    vectors: int = 0
    skipped_unchanged: int = 0
    embed_hits: int = 0
    embed_misses: int = 0
    embed_model: str = ""
    dim: int = 0
    bit_width: int = 0
    warmed: bool = False
    path: str = ""


@dataclass
class DocumentIndexer:
    """Best-indexing pipeline for LLM embeddings via Ollama + LLMIndexing.

    Speedups over bare LLMIndexing ingest:
    - durable embedding cache (skip Ollama for unchanged chunk text)
    - checksum dedup against an existing index (incremental re-index)
    - search-cache wiring on the live LLMIndexing
    """

    embed_model: str = "nomic-embed-text"
    host: str = "http://127.0.0.1:11434"
    bit_width: int | None = None
    warm: bool = True
    keep_alive: str | None = None
    cache_dir: str | Path | None = None
    caches: CacheHub | None = None
    skip_unchanged: bool = True
    client: OllamaClient | None = None
    profile: ModelProfile | None = None
    index: LLMIndexing | None = None
    _owns_client: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.client is None:
            self.client = OllamaClient(host=self.host)
            self._owns_client = True

        if self.caches is None:
            self.caches = CacheHub.default(self.cache_dir)

        profile = self.profile or get_profile(self.embed_model)
        if not is_embedding_profile(profile):
            raise ValueError(
                f"{self.embed_model!r} looks like a chat model. "
                "Pass an embedding model (e.g. nomic-embed-text)."
            )

        # Probe dim from Ollama when unknown / mismatched tags.
        if profile.dim <= 0 or profile.name != self.embed_model.split(":", 1)[0]:
            if self.client.is_alive():
                dim = self.client.probe_embedding_dim(
                    self.embed_model,
                    keep_alive=self.keep_alive or profile.keep_alive,
                )
                profile = get_profile(self.embed_model, dim=dim)

        if self.bit_width is not None:
            profile = profile.with_overrides(bit_width=self.bit_width)

        self.profile = profile
        if self.index is None:
            self.index = LLMIndexing(profile=profile, search_cache=self.caches.search)
        elif self.index.search_cache is None:
            self.index.search_cache = self.caches.search

    def close(self) -> None:
        if self.caches is not None:
            self.caches.save_stats()
        if self._owns_client and self.client is not None:
            self.client.close()

    def __enter__(self) -> "DocumentIndexer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def ensure_warm(self) -> bool:
        if not self.warm:
            return False
        assert self.client is not None and self.profile is not None
        warmer = OllamaWarmer(self.client)
        result = warmer.warm_embed(
            self.embed_model,
            keep_alive=self.keep_alive or self.profile.keep_alive,
            profile=self.profile,
        )
        return result.ok

    def index_texts(
        self,
        texts: Sequence[str],
        *,
        sources: Sequence[str] | None = None,
    ) -> IndexStats:
        assert (
            self.client is not None
            and self.profile is not None
            and self.index is not None
            and self.caches is not None
        )
        warmed = self.ensure_warm()

        all_chunks: list[Chunk] = []
        srcs = list(sources) if sources is not None else [f"text:{i}" for i in range(len(texts))]
        if len(srcs) != len(texts):
            raise ValueError("sources length must match texts")

        next_id = 0
        for text, source in zip(texts, srcs):
            parts = chunk_text(text, source=source, profile=self.profile, start_id=next_id)
            all_chunks.extend(parts)
            next_id += len(parts)

        if not all_chunks:
            return IndexStats(
                files=len(texts),
                embed_model=self.embed_model,
                dim=self.profile.dim,
                bit_width=self.profile.bit_width,
                warmed=warmed,
            )

        # Incremental: skip chunks whose checksum is already in the index.
        skipped = 0
        if self.skip_unchanged:
            fresh: list[Chunk] = []
            seen: set[str] = set()
            for chunk in all_chunks:
                if chunk.checksum in seen:
                    skipped += 1
                    continue
                seen.add(chunk.checksum)
                if self.index.known_checksum(chunk.checksum) is not None:
                    skipped += 1
                    continue
                fresh.append(chunk)
            all_chunks = fresh

        if not all_chunks:
            return IndexStats(
                files=len(texts),
                chunks=0,
                vectors=0,
                skipped_unchanged=skipped,
                embed_model=self.embed_model,
                dim=self.profile.dim,
                bit_width=self.profile.bit_width,
                warmed=warmed,
            )

        # Asymmetric task prefixes + embedding cache (disk+RAM).
        embed_inputs = [self.profile.format_document(c.text) for c in all_chunks]
        vectors, embed_meta = embed_with_cache(
            self.client,
            self.embed_model,
            embed_inputs,
            cache=self.caches.embedding,
            keep_alive=self.keep_alive or self.profile.keep_alive,
            batch_size=self.profile.embed_batch_size,
        )

        # Optional TQ+ calibration when the installed LLMIndexing supports it.
        if vectors.shape[0] > 0:
            sample_n = min(self.profile.calibrate_sample, vectors.shape[0])
            self.index.calibrate(vectors[:sample_n])

        ids = self.index.add(vectors, documents=[c.to_meta() for c in all_chunks])
        self.caches.save_stats()
        return IndexStats(
            files=len(texts),
            chunks=len(all_chunks),
            vectors=len(ids),
            skipped_unchanged=skipped,
            embed_hits=embed_meta["hits"],
            embed_misses=embed_meta["misses"],
            embed_model=self.embed_model,
            dim=self.profile.dim,
            bit_width=self.profile.bit_width,
            warmed=warmed,
        )

    def index_files(self, paths: Iterable[str | Path]) -> IndexStats:
        texts: list[str] = []
        sources: list[str] = []
        for p in paths:
            path = Path(p)
            if not path.is_file():
                continue
            try:
                texts.append(path.read_text(encoding="utf-8", errors="ignore"))
                sources.append(str(path))
            except OSError:
                continue
        return self.index_texts(texts, sources=sources)

    def index_directory(self, directory: str | Path, *, recursive: bool = True) -> IndexStats:
        root = Path(directory)
        if not root.is_dir():
            raise FileNotFoundError(directory)
        pattern = "**/*" if recursive else "*"
        files = [
            p
            for p in root.glob(pattern)
            if p.is_file() and (p.suffix.lower() in _TEXT_SUFFIXES or p.suffix == "")
        ]
        return self.index_files(files)

    def save(self, path: str | Path) -> Path:
        assert self.index is not None
        out = self.index.write(path)
        return out
