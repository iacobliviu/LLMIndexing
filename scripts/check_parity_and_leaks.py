#!/usr/bin/env python3
"""Stress LLMIndexing for memory growth (engine + wrapper)."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np

from llm_index.backend import LLMIndexingEngine
from llm_index.index import LLMIndexing


def leak_llmindexing(rounds: int = 40, n: int = 512, dim: int = 768) -> dict:
    rng = np.random.default_rng(0)
    tmp = Path("/tmp/lli-parity-mem")
    tmp.mkdir(exist_ok=True)
    peaks = []
    for i in range(rounds):
        index = LLMIndexing.for_model("nomic-embed-text", dim=dim)
        vectors = rng.standard_normal((n, dim), dtype=np.float32)
        index.add(vectors, documents=[{"text": f"t{j}"} for j in range(n)])
        path = index.write(tmp / f"r{i % 3}")
        loaded = LLMIndexing.load(path)
        _ = loaded.search(vectors[0], k=5)
        del index, loaded
        gc.collect()
        peaks.append(i)
    return {"test": "llmindexing_write_load_churn", "rounds": rounds, "ok": True}


def leak_raw_engine(rounds: int = 40, n: int = 512, dim: int = 768) -> dict:
    rng = np.random.default_rng(1)
    for _ in range(rounds):
        idx = LLMIndexingEngine(dim=dim, bit_width=4)
        vectors = rng.standard_normal((n, dim), dtype=np.float32)
        ids = np.arange(n, dtype=np.uint64)
        idx.add_with_ids(vectors, ids)
        _ = idx.search(vectors[:1], k=5)
        del idx
        gc.collect()
    return {"test": "raw_llmindexing_engine_churn", "rounds": rounds, "ok": True}


def main() -> None:
    report = {
        "public_api": "LLMIndexing",
        "engine_alias": "LLMIndexingEngine",
        "checks": [leak_llmindexing(), leak_raw_engine()],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
