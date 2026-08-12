"""High-speed caches that sit above LLMIndexing / Ollama.

Layers
------
1. EmbeddingCache — content-addressed (model + text) → float32 vector.
   Memory LRU + optional durable disk store so re-indexing unchanged chunks
   never hits Ollama again.
2. SearchCache — LRU of (query fingerprint, k, allowlist) → hit list.
   Invalidated on every index mutation.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np


def _sha256_text(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def _model_slug(model: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in model)


@dataclass(slots=True)
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    disk_hits: int = 0
    evictions: int = 0

    @property
    def requests(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        n = self.requests
        return (self.hits / n) if n else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "disk_hits": self.disk_hits,
            "evictions": self.evictions,
            "hit_rate": round(self.hit_rate, 4),
            "requests": self.requests,
        }


class EmbeddingCache:
    """Content-addressed embedding cache (RAM LRU + optional disk)."""

    def __init__(
        self,
        *,
        memory_size: int = 4096,
        disk_dir: str | Path | None = None,
    ) -> None:
        self.memory_size = max(16, memory_size)
        self.disk_dir = Path(disk_dir) if disk_dir else None
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self._mem: OrderedDict[str, np.ndarray] = OrderedDict()
        self.stats = CacheStats()
        self._lock = threading.RLock()

    def key(self, model: str, text: str) -> str:
        return _sha256_text("emb", model, text)

    def _disk_path(self, model: str, key: str) -> Path | None:
        if self.disk_dir is None:
            return None
        return self.disk_dir / "emb" / _model_slug(model) / key[:2] / f"{key}.npy"

    def get(self, model: str, text: str) -> np.ndarray | None:
        key = self.key(model, text)
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                self.stats.hits += 1
                return self._mem[key].copy()

            path = self._disk_path(model, key)
            if path is not None and path.exists():
                try:
                    vec = np.load(path).astype(np.float32, copy=False)
                    self._put_mem(key, vec)
                    self.stats.hits += 1
                    self.stats.disk_hits += 1
                    return vec.copy()
                except OSError:
                    pass

            self.stats.misses += 1
            return None

    def put(self, model: str, text: str, vector: np.ndarray) -> None:
        key = self.key(model, text)
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        with self._lock:
            self._put_mem(key, vec)
            self.stats.writes += 1
            path = self._disk_path(model, key)
            if path is not None:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # atomic-ish write: tmp then replace
                    tmp = path.with_suffix(".tmp.npy")
                    np.save(tmp, vec)
                    tmp.replace(path)
                except OSError:
                    pass

    def _put_mem(self, key: str, vec: np.ndarray) -> None:
        if key in self._mem:
            self._mem.move_to_end(key)
            self._mem[key] = vec
            return
        self._mem[key] = vec
        while len(self._mem) > self.memory_size:
            self._mem.popitem(last=False)
            self.stats.evictions += 1

    def get_many(
        self, model: str, texts: Sequence[str]
    ) -> tuple[list[np.ndarray | None], list[int]]:
        """Return per-text vectors (None if miss) and the miss indices."""
        out: list[np.ndarray | None] = []
        misses: list[int] = []
        for i, text in enumerate(texts):
            vec = self.get(model, text)
            out.append(vec)
            if vec is None:
                misses.append(i)
        return out, misses

    def put_many(self, model: str, texts: Sequence[str], vectors: np.ndarray) -> None:
        if len(texts) != vectors.shape[0]:
            raise ValueError("texts/vectors length mismatch")
        for text, row in zip(texts, vectors):
            self.put(model, text, row)

    def clear(self, *, disk: bool = False) -> None:
        with self._lock:
            self._mem.clear()
            self.stats = CacheStats()
            if disk and self.disk_dir is not None:
                emb = self.disk_dir / "emb"
                if emb.exists():
                    for p in emb.rglob("*.npy"):
                        try:
                            p.unlink()
                        except OSError:
                            pass


class SearchCache:
    """In-memory LRU for dense search results. Cleared on index mutations."""

    def __init__(self, max_size: int = 512) -> None:
        self.max_size = max(8, max_size)
        self._mem: OrderedDict[str, list[Any]] = OrderedDict()
        self.stats = CacheStats()
        self._lock = threading.RLock()
        self._epoch = 0  # bumped on invalidate

    def _fingerprint(
        self,
        query: np.ndarray,
        k: int,
        allowlist: Sequence[int] | None,
    ) -> str:
        q = np.ascontiguousarray(query, dtype=np.float32).reshape(-1)
        # Round to reduce float noise; still unique enough for identical queries.
        q_bytes = np.round(q, decimals=5).tobytes()
        h = hashlib.sha256()
        h.update(q_bytes)
        h.update(b"|")
        h.update(str(k).encode())
        h.update(b"|")
        h.update(str(self._epoch).encode())
        if allowlist is not None:
            al = np.asarray(sorted({int(x) for x in allowlist}), dtype=np.uint64)
            h.update(al.tobytes())
        return h.hexdigest()

    def get(
        self,
        query: np.ndarray,
        k: int,
        allowlist: Sequence[int] | None = None,
    ) -> list[Any] | None:
        key = self._fingerprint(query, k, allowlist)
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                self.stats.hits += 1
                return list(self._mem[key])
            self.stats.misses += 1
            return None

    def put(
        self,
        query: np.ndarray,
        k: int,
        hits: list[Any],
        allowlist: Sequence[int] | None = None,
    ) -> None:
        key = self._fingerprint(query, k, allowlist)
        with self._lock:
            self._mem[key] = list(hits)
            self._mem.move_to_end(key)
            self.stats.writes += 1
            while len(self._mem) > self.max_size:
                self._mem.popitem(last=False)
                self.stats.evictions += 1

    def invalidate(self) -> None:
        with self._lock:
            self._mem.clear()
            self._epoch += 1

    def clear(self) -> None:
        self.invalidate()
        self.stats = CacheStats()


class AnswerCache:
    """LRU + optional disk cache for full answers (sub-ms on repeat asks)."""

    def __init__(
        self,
        *,
        memory_size: int = 1024,
        disk_dir: str | Path | None = None,
    ) -> None:
        self.memory_size = max(16, memory_size)
        self.disk_dir = Path(disk_dir) / "answers" if disk_dir else None
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self._mem: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.stats = CacheStats()
        self._lock = threading.RLock()
        self._epoch = 0

    def key(
        self,
        *,
        mode: str,
        query: str,
        k: int,
        embed_model: str,
        chat_model: str,
        index_fp: str = "",
    ) -> str:
        return _sha256_text(
            "ans",
            mode,
            query.strip().lower(),
            str(k),
            embed_model,
            chat_model,
            index_fp,
            str(self._epoch),
        )

    def _path(self, key: str) -> Path | None:
        if self.disk_dir is None:
            return None
        return self.disk_dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                self.stats.hits += 1
                return dict(self._mem[key])
            path = self._path(key)
            if path is not None and path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    self._put_mem(key, data)
                    self.stats.hits += 1
                    self.stats.disk_hits += 1
                    return dict(data)
                except (OSError, json.JSONDecodeError):
                    pass
            self.stats.misses += 1
            return None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._put_mem(key, payload)
            self.stats.writes += 1
            path = self._path(key)
            if path is not None:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(path)
                except OSError:
                    pass

    def _put_mem(self, key: str, payload: dict[str, Any]) -> None:
        self._mem[key] = dict(payload)
        self._mem.move_to_end(key)
        while len(self._mem) > self.memory_size:
            self._mem.popitem(last=False)
            self.stats.evictions += 1

    def invalidate(self) -> None:
        """Drop memory entries and bump epoch so stale disk keys stop matching."""
        with self._lock:
            self._mem.clear()
            self._epoch += 1

    def clear(self, *, disk: bool = False) -> None:
        with self._lock:
            self._mem.clear()
            self.stats = CacheStats()
            self._epoch += 1
            if disk and self.disk_dir is not None and self.disk_dir.exists():
                for p in self.disk_dir.rglob("*.json"):
                    try:
                        p.unlink()
                    except OSError:
                        pass


@dataclass
class CacheHub:
    """Shared cache bundle used by indexer + RAG.

    Pass ``CacheHub.disabled()`` (or ``caches=False`` to callers) to skip
    durable embedding/answer caches entirely — never opens ``~/.cache/llm-index``.
    """

    embedding: EmbeddingCache | None = None
    search: SearchCache | None = field(default_factory=SearchCache)
    answer: AnswerCache | None = None
    enabled: bool = True

    @classmethod
    def default(cls, cache_dir: str | Path | None = None) -> CacheHub:
        root = Path(cache_dir).expanduser() if cache_dir else Path.home() / ".cache" / "llm-index"
        return cls(
            embedding=EmbeddingCache(memory_size=8192, disk_dir=root),
            search=SearchCache(max_size=1024),
            answer=AnswerCache(memory_size=2048, disk_dir=root),
            enabled=True,
        )

    @classmethod
    def disabled(cls) -> CacheHub:
        """No disk caches; ephemeral search LRU only."""
        return cls(
            embedding=None,
            search=SearchCache(max_size=256),
            answer=None,
            enabled=False,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "embedding": self.embedding.stats.as_dict() if self.embedding else None,
            "search": self.search.stats.as_dict() if self.search else None,
            "answer": self.answer.stats.as_dict() if self.answer else None,
            "disk_dir": str(self.embedding.disk_dir)
            if self.embedding and self.embedding.disk_dir
            else None,
        }

    def clear(self, *, disk: bool = False) -> None:
        if self.embedding is not None:
            self.embedding.clear(disk=disk)
        if self.search is not None:
            self.search.clear()
        if self.answer is not None:
            self.answer.clear(disk=disk)

    def save_stats(self) -> None:
        if self.embedding is None or self.embedding.disk_dir is None:
            return
        path = self.embedding.disk_dir / "stats.json"
        try:
            path.write_text(json.dumps(self.stats(), indent=2), encoding="utf-8")
        except OSError:
            pass


def resolve_caches(caches: CacheHub | Literal[False] | None, cache_dir: str | Path | None = None) -> CacheHub:
    """Normalize caller cache args: None→default, False→disabled, hub→as-is."""
    if caches is False:
        return CacheHub.disabled()
    if caches is None:
        return CacheHub.default(cache_dir)
    return caches


def embed_with_cache(
    client: Any,
    model: str,
    texts: Sequence[str],
    *,
    cache: EmbeddingCache | None,
    keep_alive: str | None = None,
    batch_size: int = 32,
) -> tuple[np.ndarray, dict[str, int]]:
    """Embed texts, filling only cache misses from ``client.embed_batch``.

    Duplicate strings inside one call are embedded once and reused.
    Returns ``(vectors, meta)`` where meta has ``hits``, ``misses``, ``total``.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32), {"hits": 0, "misses": 0, "total": 0}

    if cache is None:
        # Still de-dupe within the batch to avoid redundant Ollama work.
        unique: list[str] = []
        index_of: dict[str, int] = {}
        mapping: list[int] = []
        for t in texts:
            if t not in index_of:
                index_of[t] = len(unique)
                unique.append(t)
            mapping.append(index_of[t])
        uniq_vecs = client.embed_batch(
            model, unique, keep_alive=keep_alive, batch_size=batch_size
        )
        out = uniq_vecs[np.asarray(mapping, dtype=np.int64)]
        return out, {"hits": 0, "misses": len(unique), "total": len(texts)}

    cached, miss_idx = cache.get_many(model, texts)
    # De-dupe misses: same text may miss multiple times before put.
    unique_miss_texts: list[str] = []
    unique_miss_pos: dict[str, int] = {}
    miss_map: list[tuple[int, int]] = []  # (global_i, unique_i)
    for i in miss_idx:
        t = texts[i]
        if t not in unique_miss_pos:
            unique_miss_pos[t] = len(unique_miss_texts)
            unique_miss_texts.append(t)
        miss_map.append((i, unique_miss_pos[t]))

    # hits = already-cached rows + in-batch duplicates that share one Ollama call
    meta = {
        "hits": len(texts) - len(unique_miss_texts),
        "misses": len(unique_miss_texts),
        "total": len(texts),
    }

    if unique_miss_texts:
        fresh = client.embed_batch(
            model,
            unique_miss_texts,
            keep_alive=keep_alive,
            batch_size=batch_size,
        )
        cache.put_many(model, unique_miss_texts, fresh)
        for global_i, unique_i in miss_map:
            cached[global_i] = fresh[unique_i]

    dim = int(cached[0].shape[0])  # type: ignore[union-attr]
    out = np.empty((len(texts), dim), dtype=np.float32)
    for i, vec in enumerate(cached):
        assert vec is not None
        out[i] = vec
    return out, meta
