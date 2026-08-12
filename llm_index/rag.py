"""Retrieval-augmented generation optimized for <500ms answers.

Default ``mode="fast"`` builds an extractive answer from LLMIndexing hits
(no chat-model round-trip). Local LLM generation typically takes multiple
seconds on CPU, so ``mode="generate"`` rarely meets a 500ms budget and falls
back to extractive when time runs out.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from typing_extensions import Self

from llm_index.cache import CacheHub, embed_with_cache, resolve_caches
from llm_index.index import LLMIndexing, SearchHit
from llm_index.ollama import OllamaClient, OllamaWarmer, normalize_keep_alive
from llm_index.profiles import get_profile

DEFAULT_SYSTEM = (
    "You are a careful assistant. Answer using only the provided context. "
    "If the context is insufficient, say you do not know. Keep answers short."
)

AnswerMode = Literal["fast", "generate"]
DEFAULT_BUDGET_MS = 500


@dataclass
class RAGAnswer:
    answer: str
    hits: list[SearchHit]
    embed_model: str
    chat_model: str
    prompt_chars: int = 0
    cache_hit: bool = False
    embed_from_cache: bool = False
    mode: str = "fast"
    latency_ms: float = 0.0
    within_budget: bool = True


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def extractive_answer(query: str, hits: list[SearchHit], *, max_chars: int = 480) -> str:
    """Build a sub-millisecond answer from ranked chunks (no LLM)."""
    if not hits:
        return "I could not find relevant information in the index."

    q_terms = set(_WORD_RE.findall(query.lower()))
    scored: list[tuple[float, str]] = []
    for hit in hits:
        text = (hit.text or "").strip()
        if not text:
            continue
        for sent in _SENTENCE_RE.split(text):
            sent = " ".join(sent.split())
            if len(sent) < 24:
                continue
            terms = set(_WORD_RE.findall(sent.lower()))
            overlap = len(q_terms & terms) / max(1, len(q_terms))
            score = float(hit.score) * 0.65 + overlap * 0.35
            scored.append((score, sent))

    if not scored:
        best = " ".join((hits[0].text or "").split())
        return best[:max_chars] + ("…" if len(best) > max_chars else "")

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen: list[str] = []
    seen: set[str] = set()
    total = 0
    for _, sent in scored:
        key = sent.lower()
        if key in seen:
            continue
        seen.add(key)
        if total + len(sent) + 1 > max_chars and chosen:
            break
        chosen.append(sent)
        total += len(sent) + 1
        if len(chosen) >= 3:
            break
    return " ".join(chosen)


@dataclass
class RAGEngine:
    """Low-latency RAG: LLMIndexing retrieve + extractive/generate answer."""

    index: LLMIndexing
    embed_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2:3b"
    host: str = "http://127.0.0.1:11434"
    keep_alive: str | int | None = "30m"
    system: str = DEFAULT_SYSTEM
    warm: bool = True
    mode: AnswerMode = "fast"
    budget_ms: int = DEFAULT_BUDGET_MS
    cache_dir: str | Path | None = None
    caches: CacheHub | Literal[False] | None = None
    client: OllamaClient | None = None
    _owns_client: bool = field(default=False, init=False, repr=False)
    _warmed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.keep_alive = normalize_keep_alive(self.keep_alive)
        if self.client is None:
            self.client = OllamaClient(host=self.host)
            self._owns_client = True
        self.caches = resolve_caches(self.caches, self.cache_dir)
        assert isinstance(self.caches, CacheHub)
        if self.index.search_cache is None and self.caches.search is not None:
            self.index.search_cache = self.caches.search
        elif self.caches.search is None:
            pass
        else:
            self.caches.search = self.index.search_cache
        if self.index.answer_cache is None and self.caches.answer is not None:
            self.index.answer_cache = self.caches.answer
        # Do NOT warm here — defer until a cache miss needs embeds/generation.

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        embed_model: str | None = None,
        chat_model: str = "llama3.2:3b",
        host: str = "http://127.0.0.1:11434",
        warm: bool = True,
        keep_alive: str | int | None = "30m",
        cache_dir: str | Path | None = None,
        caches: CacheHub | Literal[False] | None = None,
        client: OllamaClient | None = None,
        mode: AnswerMode = "fast",
        budget_ms: int = DEFAULT_BUDGET_MS,
    ) -> RAGEngine:
        index = LLMIndexing.load(path)
        return cls(
            index=index,
            embed_model=embed_model or index.profile.name,
            chat_model=chat_model,
            host=host,
            warm=warm,
            keep_alive=keep_alive,
            cache_dir=cache_dir,
            caches=caches,
            client=client,
            mode=mode,
            budget_ms=budget_ms,
        )

    def close(self) -> None:
        if isinstance(self.caches, CacheHub):
            self.caches.save_stats()
        if self._owns_client and self.client is not None:
            self.client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def ensure_warm(self, *, chat: bool = False) -> list[Any]:
        if not self.warm or self._warmed:
            return []
        assert self.client is not None
        warmer = OllamaWarmer(self.client)
        results = warmer.warm(
            embed_model=self.embed_model,
            chat_model=self.chat_model if chat else None,
            keep_alive=self.keep_alive,
        )
        self._warmed = all(r.ok for r in results) if results else True
        return results

    def _embed_query(self, query: str) -> tuple[Any, bool]:
        assert self.client is not None and isinstance(self.caches, CacheHub)
        embed_profile = self.index.profile
        if embed_profile.name.split(":", 1)[0] != self.embed_model.split(":", 1)[0]:
            embed_profile = get_profile(self.embed_model)
        ka = self.keep_alive or embed_profile.keep_alive
        text = embed_profile.format_query(query)
        vectors, meta = embed_with_cache(
            self.client,
            self.embed_model,
            [text],
            cache=self.caches.embedding,
            keep_alive=ka,
            batch_size=1,
        )
        return vectors[0], meta["hits"] > 0

    def retrieve(self, query: str, *, k: int = 5) -> list[SearchHit]:
        self.ensure_warm(chat=False)
        vec, _ = self._embed_query(query)
        return self.index.search(vec, k=k)

    def ask(
        self,
        query: str,
        *,
        k: int = 3,
        allowlist: Sequence[int] | None = None,
        mode: AnswerMode | None = None,
        budget_ms: int | None = None,
    ) -> RAGAnswer:
        """Answer a question. Default ``mode=\"fast\"`` targets <500ms."""
        assert self.client is not None and isinstance(self.caches, CacheHub)
        t0 = time.perf_counter()
        use_mode: AnswerMode = mode or self.mode
        budget = self.budget_ms if budget_ms is None else budget_ms
        index_fp = self.index.fingerprint()

        if self.caches.answer is not None:
            cache_key = self.caches.answer.key(
                mode=use_mode,
                query=query,
                k=k,
                embed_model=self.embed_model,
                chat_model=self.chat_model if use_mode == "generate" else "extractive",
                index_fp=index_fp,
            )
            cached = self.caches.answer.get(cache_key)
        else:
            cache_key = ""
            cached = None

        if cached is not None:
            hits = [
                SearchHit(
                    id=int(h["id"]),
                    score=float(h["score"]),
                    text=str(h.get("text", "")),
                    source=str(h.get("source", "")),
                    meta=dict(h.get("meta") or {}),
                )
                for h in cached.get("hits", [])
            ]
            latency = (time.perf_counter() - t0) * 1000
            return RAGAnswer(
                answer=str(cached.get("answer", "")),
                hits=hits,
                embed_model=self.embed_model,
                chat_model=self.chat_model,
                prompt_chars=int(cached.get("prompt_chars", 0)),
                cache_hit=True,
                embed_from_cache=True,
                mode=use_mode,
                latency_ms=latency,
                within_budget=latency <= budget,
            )

        self.ensure_warm(chat=use_mode == "generate")
        vec, embed_cached = self._embed_query(query)
        hits = self.index.search(vec, k=k, allowlist=allowlist)

        prompt_chars = 0
        if use_mode == "fast":
            answer = extractive_answer(query, hits)
        else:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            answer, prompt_chars = self._generate_with_budget(
                query, hits, budget_ms=budget, elapsed_ms=elapsed_ms
            )

        latency = (time.perf_counter() - t0) * 1000
        result = RAGAnswer(
            answer=answer,
            hits=hits,
            embed_model=self.embed_model,
            chat_model=self.chat_model,
            prompt_chars=prompt_chars,
            cache_hit=False,
            embed_from_cache=embed_cached,
            mode=use_mode,
            latency_ms=latency,
            within_budget=latency <= budget,
        )
        if self.caches.answer is not None and cache_key:
            self.caches.answer.put(
                cache_key,
                {
                    "answer": result.answer,
                    "prompt_chars": result.prompt_chars,
                    "hits": [
                        {
                            "id": h.id,
                            "score": h.score,
                            "text": h.text,
                            "source": h.source,
                            "meta": {
                                mk: mv
                                for mk, mv in (h.meta or {}).items()
                                if isinstance(mv, (str, int, float, bool)) or mv is None
                            },
                        }
                        for h in hits
                    ],
                },
            )
        self.caches.save_stats()
        return result

    def _generate_with_budget(
        self,
        query: str,
        hits: list[SearchHit],
        *,
        budget_ms: int,
        elapsed_ms: float = 0.0,
    ) -> tuple[str, int]:
        """Try LLM generation with remaining budget; else extractive fallback."""
        assert self.client is not None
        context = self._format_context(hits, max_chars=900)
        prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer in one or two short sentences:"
        )
        chat_ka = self.keep_alive or get_profile(self.chat_model).keep_alive
        remaining_ms = max(0.0, budget_ms - elapsed_ms)
        # Skip generate entirely when almost no budget left (CPU LLMs need seconds).
        if remaining_ms < 80:
            return extractive_answer(query, hits), len(prompt)

        def _call() -> str:
            return self.client.generate(  # type: ignore[union-attr]
                self.chat_model,
                prompt,
                system=self.system,
                keep_alive=chat_ka,
                options={
                    "temperature": 0.0,
                    "num_predict": 64,
                    "num_ctx": 2048,
                },
            )

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(_call)
                text = fut.result(timeout=remaining_ms / 1000.0)
            return text.strip(), len(prompt)
        except (FuturesTimeout, Exception):  # noqa: BLE001
            return extractive_answer(query, hits), len(prompt)

    @staticmethod
    def _format_context(hits: list[SearchHit], *, max_chars: int = 1800) -> str:
        if not hits:
            return "(no matching documents)"
        blocks: list[str] = []
        total = 0
        for i, hit in enumerate(hits, start=1):
            src = hit.source or f"doc:{hit.id}"
            body = " ".join((hit.text or "").split())
            block = f"[{i}] source={src} score={hit.score:.4f}\n{body}"
            if total + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            total += len(block)
        return "\n\n".join(blocks)
