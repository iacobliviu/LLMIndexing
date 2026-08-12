#!/usr/bin/env python3
"""Stress LLMIndexing write/load churn and raw engine churn for memory growth.

Fails (exit 1) if doc sidecar drifts from engine ids or load loses vectors.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np

from llm_index.backend import LLMIndexingEngine
from llm_index.index import LLMIndexing


def leak_llmindexing(rounds: int = 20, n: int = 256, dim: int = 768) -> dict:
    rng = np.random.default_rng(0)
    tmp = Path("/tmp/lli-parity-mem")
    tmp.mkdir(exist_ok=True)
    ok = True
    errors: list[str] = []
    for i in range(rounds):
        index = LLMIndexing.for_model("nomic-embed-text", dim=dim)
        vectors = rng.standard_normal((n, dim), dtype=np.float32)
        ids = index.add(vectors, documents=[{"text": f"t{j}", "source": "s"} for j in range(n)])
        if len(ids) != n or len(index._docs) != n:
            ok = False
            errors.append(f"round {i}: add mismatch ids={len(ids)} docs={len(index._docs)}")
        path = index.write(tmp / f"r{i % 3}")
        loaded = LLMIndexing.load(path)
        if len(loaded) != n or len(loaded._docs) != n:
            ok = False
            errors.append(f"round {i}: load mismatch engine={len(loaded)} docs={len(loaded._docs)}")
        hits = loaded.search(vectors[0], k=5)
        if not hits:
            ok = False
            errors.append(f"round {i}: empty search")
        # Remove half and ensure sidecar stays aligned.
        loaded.remove(ids[::2])
        for doc_id in ids[::2]:
            if doc_id in loaded._docs:
                ok = False
                errors.append(f"round {i}: removed id {doc_id} still in docs")
        del index, loaded
        gc.collect()
    return {
        "test": "llmindexing_write_load_churn",
        "rounds": rounds,
        "ok": ok,
        "errors": errors[:10],
    }


def leak_raw_engine(rounds: int = 20, n: int = 256, dim: int = 768) -> dict:
    rng = np.random.default_rng(1)
    ok = True
    errors: list[str] = []
    for i in range(rounds):
        idx = LLMIndexingEngine(dim=dim, bit_width=4)
        vectors = rng.standard_normal((n, dim), dtype=np.float32)
        ids = np.arange(n, dtype=np.uint64)
        idx.add_with_ids(vectors, ids)
        scores, out_ids = idx.search(vectors[:1], k=5)
        if len(np.asarray(out_ids).reshape(-1)) == 0:
            ok = False
            errors.append(f"round {i}: empty raw search")
        del idx
        gc.collect()
    return {
        "test": "raw_llmindexing_engine_churn",
        "rounds": rounds,
        "ok": ok,
        "errors": errors[:10],
    }


def main() -> int:
    report = {
        "public_api": "LLMIndexing",
        "engine_alias": "LLMIndexingEngine",
        "checks": [leak_llmindexing(), leak_raw_engine()],
    }
    print(json.dumps(report, indent=2))
    return 0 if all(c["ok"] for c in report["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
