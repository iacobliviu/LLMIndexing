#!/usr/bin/env python3
"""Warmup-aware RSS leak check for llm-index / LLMIndexing / httpx."""

from __future__ import annotations

import gc
import statistics
import time
from pathlib import Path

import numpy as np

from llm_index.backend import LLMIndexingEngine
from llm_index.index import LLMIndexing
from llm_index.ollama import OllamaClient


def rss_mb() -> float:
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS: bytes; Linux: kilobytes
    return usage / (1024 * 1024) if usage > 10_000_000 else usage / 1024


def measure(name: str, *, warmup: int, measured: int, fn) -> dict:
    for _ in range(warmup):
        fn()
        gc.collect()
    samples = []
    for _ in range(measured):
        fn()
        gc.collect()
        samples.append(rss_mb())
    return {
        "name": name,
        "rss_mb_median": round(statistics.median(samples), 3),
        "rss_mb_max": round(max(samples), 3),
        "rss_mb_min": round(min(samples), 3),
    }


def main() -> None:
    dim = 768
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((256, dim), dtype=np.float32)

    def raw_once() -> None:
        idx = LLMIndexingEngine(dim=dim, bit_width=4)
        ids = np.arange(256, dtype=np.uint64)
        idx.add_with_ids(vectors, ids)
        _ = idx.search(vectors[:1], k=5)
        del idx

    def wrap_once() -> None:
        index = LLMIndexing.for_model("nomic-embed-text", dim=dim)
        index.add(vectors, documents=[{"text": f"t{i}"} for i in range(256)])
        _ = index.search(vectors[0], k=5)
        del index

    def client_once() -> None:
        with OllamaClient() as client:
            _ = client.is_alive()

    rows = [
        measure("raw_engine_churn", warmup=5, measured=40, fn=raw_once),
        measure("llmindexing_churn", warmup=5, measured=40, fn=wrap_once),
        measure("ollama_client_close", warmup=5, measured=40, fn=client_once),
    ]
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
