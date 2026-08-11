"""Unit tests that do not require a live Ollama server."""

from __future__ import annotations

import numpy as np
import pytest

from llm_index.chunking import chunk_text
from llm_index.index import LLMIndexing
from llm_index.profiles import get_profile, is_embedding_profile, list_profiles


def test_nomic_profile_defaults() -> None:
    p = get_profile("nomic-embed-text")
    assert p.dim == 768
    assert p.bit_width == 4
    assert is_embedding_profile(p)
    assert p.format_document("hello").startswith("search_document:")
    assert p.format_query("hello").startswith("search_query:")


def test_profile_tag_stripping() -> None:
    p = get_profile("nomic-embed-text:latest")
    assert p.dim == 768
    assert p.name == "nomic-embed-text:latest"


def test_chat_model_not_embedding() -> None:
    p = get_profile("llama3.2:3b")
    assert p.dim == 0
    assert not is_embedding_profile(p)


def test_list_profiles_nonempty() -> None:
    assert len(list_profiles()) >= 5


def test_chunk_text_respects_budget() -> None:
    profile = get_profile("nomic-embed-text")
    text = "\n\n".join(f"Paragraph {i}. " + ("word " * 40) for i in range(12))
    chunks = chunk_text(text, source="t.md", profile=profile)
    assert len(chunks) >= 2
    assert all(c.source == "t.md" for c in chunks)
    assert all(c.checksum for c in chunks)


def test_llm_index_add_search_roundtrip(tmp_path) -> None:
    index = LLMIndexing.for_model("nomic-embed-text")
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((64, 768), dtype=np.float32)
    docs = [{"text": f"row {i}", "source": "synth"} for i in range(64)]
    ids = index.add(vectors, documents=docs)
    assert len(ids) == 64

    hits = index.search(vectors[0], k=3)
    assert len(hits) == 3
    assert hits[0].id in ids
    assert hits[0].text.startswith("row")

    out = index.write(tmp_path / "idx")
    assert out.exists()
    loaded = LLMIndexing.load(tmp_path / "idx")
    hits2 = loaded.search(vectors[0], k=3)
    assert hits2[0].id == hits[0].id


def test_dim_mismatch_raises() -> None:
    index = LLMIndexing.for_model("nomic-embed-text")
    bad = np.zeros((2, 128), dtype=np.float32)
    with pytest.raises(ValueError, match="dim"):
        index.add(bad)
