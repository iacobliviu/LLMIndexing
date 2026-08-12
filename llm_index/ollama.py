"""Ollama HTTP client with explicit model warming / keep-alive."""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
from typing_extensions import Self

from llm_index.profiles import ModelProfile, get_profile


def normalize_keep_alive(value: str | int | None) -> str | int | None:
    """Ollama accepts duration strings (``30m``) or integer seconds; ``-1`` pins.

    A string ``\"-1\"`` is rejected by Ollama (``time: missing unit``), so coerce
    it to the integer ``-1``.
    """
    if value is None:
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if s == "-1":
        return -1
    if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
        return int(s)
    return s


@dataclass(slots=True)
class WarmResult:
    model: str
    kind: str  # "embed" | "generate" | "chat"
    ok: bool
    elapsed_ms: float
    keep_alive: str | int
    detail: str = ""


@dataclass
class OllamaClient:
    """Thin Ollama API wrapper used for embeddings, generation, and warming."""

    host: str = "http://127.0.0.1:11434"
    timeout: float = 120.0
    _client: httpx.Client = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._client = httpx.Client(
            base_url=self.host.rstrip("/"),
            timeout=httpx.Timeout(self.timeout, connect=10.0),
        )

    def close(self) -> None:
        client = getattr(self, "_client", None)
        if client is not None:
            client.close()
            self._client = None  # type: ignore[assignment]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        # Safety net for callers that forget close()/context manager.
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # --- discovery ---------------------------------------------------------

    def is_alive(self) -> bool:
        try:
            r = self._client.get("/")
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        r = self._client.get("/api/tags")
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def show(self, model: str) -> dict[str, Any]:
        r = self._client.post("/api/show", json={"name": model})
        r.raise_for_status()
        return r.json()

    def probe_embedding_dim(self, model: str, keep_alive: str = "0") -> int:
        """Run one tiny embed to discover vector dimension."""
        vec = self.embed(model, "dimension probe", keep_alive=keep_alive)
        return int(vec.shape[0])

    # --- embeddings --------------------------------------------------------

    def embed(
        self,
        model: str,
        text: str,
        *,
        keep_alive: str | None = None,
        truncate: bool = True,
    ) -> np.ndarray:
        payload: dict[str, Any] = {
            "model": model,
            "input": text,
            "truncate": truncate,
        }
        if keep_alive is not None:
            payload["keep_alive"] = normalize_keep_alive(keep_alive)
        r = self._client.post("/api/embed", json=payload)
        if r.status_code == 404:
            # Older Ollama: /api/embeddings
            return self._embed_legacy(model, text, keep_alive=keep_alive)
        r.raise_for_status()
        data = r.json()
        embeddings = data.get("embeddings") or []
        if not embeddings:
            raise RuntimeError(f"Ollama returned no embeddings for model={model!r}")
        return np.asarray(embeddings[0], dtype=np.float32)

    def embed_batch(
        self,
        model: str,
        texts: Sequence[str],
        *,
        keep_alive: str | None = None,
        truncate: bool = True,
        batch_size: int = 32,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        rows: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            chunk = list(texts[i : i + batch_size])
            payload: dict[str, Any] = {
                "model": model,
                "input": chunk,
                "truncate": truncate,
            }
            if keep_alive is not None:
                payload["keep_alive"] = normalize_keep_alive(keep_alive)
            r = self._client.post("/api/embed", json=payload)
            if r.status_code == 404:
                for t in chunk:
                    rows.append(self._embed_legacy(model, t, keep_alive=keep_alive))
                continue
            r.raise_for_status()
            embeddings = r.json().get("embeddings") or []
            if len(embeddings) != len(chunk):
                raise RuntimeError(
                    f"Expected {len(chunk)} embeddings, got {len(embeddings)}"
                )
            rows.extend(np.asarray(e, dtype=np.float32) for e in embeddings)
        return np.stack(rows, axis=0).astype(np.float32, copy=False)

    def _embed_legacy(
        self,
        model: str,
        text: str,
        *,
        keep_alive: str | None = None,
    ) -> np.ndarray:
        payload: dict[str, Any] = {"model": model, "prompt": text}
        if keep_alive is not None:
            payload["keep_alive"] = normalize_keep_alive(keep_alive)
        r = self._client.post("/api/embeddings", json=payload)
        r.raise_for_status()
        emb = r.json().get("embedding")
        if emb is None:
            raise RuntimeError(f"Ollama /api/embeddings returned no embedding for {model!r}")
        return np.asarray(emb, dtype=np.float32)

    # --- generation --------------------------------------------------------

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        system: str | None = None,
        keep_alive: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
        }
        if system:
            payload["system"] = system
        if keep_alive is not None:
            payload["keep_alive"] = normalize_keep_alive(keep_alive)
        if options:
            payload["options"] = options
        r = self._client.post("/api/generate", json=payload)
        r.raise_for_status()
        return str(r.json().get("response", ""))

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        keep_alive: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if keep_alive is not None:
            payload["keep_alive"] = normalize_keep_alive(keep_alive)
        if options:
            payload["options"] = options
        r = self._client.post("/api/chat", json=payload)
        r.raise_for_status()
        msg = r.json().get("message") or {}
        return str(msg.get("content", ""))


class OllamaWarmer:
    """Preload Ollama models into memory so the first real request is fast.

    Warming uses a tiny forward pass and sets ``keep_alive`` so the model stays
    resident for subsequent embed / generate calls during indexing and RAG.
    """

    def __init__(self, client: OllamaClient | None = None) -> None:
        self.client = client or OllamaClient()
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def warm_embed(
        self,
        model: str,
        *,
        keep_alive: str | None = None,
        profile: ModelProfile | None = None,
    ) -> WarmResult:
        profile = profile or get_profile(model)
        ka = keep_alive or profile.keep_alive
        t0 = time.perf_counter()
        try:
            vec = self.client.embed(model, "warmup", keep_alive=ka)
            elapsed = (time.perf_counter() - t0) * 1000
            return WarmResult(
                model=model,
                kind="embed",
                ok=True,
                elapsed_ms=elapsed,
                keep_alive=ka,
                detail=f"dim={vec.shape[0]}",
            )
        except Exception as exc:  # noqa: BLE001 — surface as WarmResult
            elapsed = (time.perf_counter() - t0) * 1000
            return WarmResult(
                model=model,
                kind="embed",
                ok=False,
                elapsed_ms=elapsed,
                keep_alive=ka,
                detail=str(exc),
            )

    def warm_generate(
        self,
        model: str,
        *,
        keep_alive: str | None = None,
        profile: ModelProfile | None = None,
    ) -> WarmResult:
        profile = profile or get_profile(model)
        ka = keep_alive or profile.keep_alive
        t0 = time.perf_counter()
        try:
            text = self.client.generate(
                model,
                "Reply with OK.",
                system="You are a warmup probe. Reply with exactly: OK",
                keep_alive=ka,
                options={"num_predict": 4, "temperature": 0},
            )
            elapsed = (time.perf_counter() - t0) * 1000
            return WarmResult(
                model=model,
                kind="generate",
                ok=True,
                elapsed_ms=elapsed,
                keep_alive=ka,
                detail=text.strip()[:80],
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - t0) * 1000
            return WarmResult(
                model=model,
                kind="generate",
                ok=False,
                elapsed_ms=elapsed,
                keep_alive=ka,
                detail=str(exc),
            )

    def warm(
        self,
        *,
        embed_model: str | None = None,
        chat_model: str | None = None,
        keep_alive: str | None = None,
    ) -> list[WarmResult]:
        """Warm embedding and/or chat models for low-latency RAG."""
        results: list[WarmResult] = []
        if embed_model:
            results.append(self.warm_embed(embed_model, keep_alive=keep_alive))
        if chat_model:
            results.append(self.warm_generate(chat_model, keep_alive=keep_alive))
        return results

    def warm_all_listed(
        self,
        models: Iterable[str] | None = None,
        *,
        keep_alive: str = "10m",
    ) -> list[WarmResult]:
        """Warm every local Ollama model (or an explicit list)."""
        names = list(models) if models is not None else self.client.list_models()
        out: list[WarmResult] = []
        for name in names:
            profile = get_profile(name)
            if profile.dim > 0 or "embed" in name.lower():
                out.append(self.warm_embed(name, keep_alive=keep_alive, profile=profile))
            else:
                out.append(self.warm_generate(name, keep_alive=keep_alive, profile=profile))
        return out
