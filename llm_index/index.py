"""LLMIndexing — compressed vector index with model-aware configuration."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from llm_index.backend import LLMIndexingEngine
from llm_index.cache import AnswerCache, SearchCache, _sha256_text
from llm_index.profiles import ModelProfile, get_profile

# On-disk suffix for the LLMIndexing engine payload (+ legacy .tvim fallback).
_INDEX_SUFFIX = ".lli"
_LEGACY_SUFFIX = ".tvim"


def _profile_from_meta(raw: dict[str, Any]) -> ModelProfile:
    """Load a ModelProfile, ignoring unknown/missing fields from older saves."""
    allowed = set(ModelProfile.__dataclass_fields__)
    clean = {k: v for k, v in raw.items() if k in allowed}
    if "name" not in clean or "dim" not in clean:
        raise ValueError("index metadata is missing required profile fields")
    return ModelProfile(**clean)  # type: ignore[arg-type]


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if x.ndim == 1:
        n = float(np.linalg.norm(x))
        return x if n < eps else (x / n).astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (x / norms).astype(np.float32, copy=False)


def _as_f32_2d(vectors: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D vectors, got shape {arr.shape}")
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    return arr


def _resolve_index_paths(root: Path) -> tuple[Path, Path]:
    """Return (engine_path, meta_path) for a directory or file stem."""
    if root.is_dir() or not root.suffix:
        base = root if root.is_dir() or not root.suffix else root.parent
        if not root.suffix:
            base = root
            base.mkdir(parents=True, exist_ok=True)
        if root.is_dir():
            base = root
        for name in (f"index{_INDEX_SUFFIX}", f"index{_LEGACY_SUFFIX}"):
            candidate = base / name
            if candidate.exists():
                return candidate, base / "index.meta.json"
        return base / f"index{_INDEX_SUFFIX}", base / "index.meta.json"

    if root.suffix in (_INDEX_SUFFIX, _LEGACY_SUFFIX):
        return root, root.with_suffix(".meta.json")

    # stem path like ./data/index → prefer .lli, fall back to legacy
    lli = root.with_suffix(_INDEX_SUFFIX)
    legacy = root.with_suffix(_LEGACY_SUFFIX)
    if lli.exists():
        return lli, root.with_suffix(".meta.json")
    if legacy.exists():
        return legacy, root.with_suffix(".meta.json")
    return lli, root.with_suffix(".meta.json")


@dataclass
class SearchHit:
    id: int
    score: float
    text: str = ""
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMIndexing:
    """Compressed vector index for LLM embeddings (LLMIndexing engine).

    Layers on top of the quantized ANN engine:
    - model profile defaults (dim, bit_width, normalize)
    - document metadata sidecar
    - search result cache
    - optional kernel warming via ``prepare()``
    """

    profile: ModelProfile
    path: Path | None = None
    search_cache: SearchCache | None = field(default=None, repr=False)
    answer_cache: AnswerCache | None = field(default=None, repr=False)
    _index: Any = field(init=False, repr=False)
    _docs: dict[int, dict[str, Any]] = field(default_factory=dict, repr=False)
    _next_id: int = field(default=1, repr=False)
    _checksum_to_id: dict[str, int] = field(default_factory=dict, repr=False)
    _source_to_ids: dict[str, list[int]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.profile.dim <= 0:
            raise ValueError(
                f"Profile {self.profile.name!r} has dim=0 — pick an embedding model"
            )
        if self.search_cache is None:
            self.search_cache = SearchCache(max_size=1024)
        self._index = LLMIndexingEngine(
            dim=self.profile.dim, bit_width=self.profile.bit_width
        )
        self._warm_kernels()
        self._rebuild_maps()

    def _rebuild_maps(self) -> None:
        self._checksum_to_id = {}
        self._source_to_ids = {}
        for doc_id, meta in self._docs.items():
            cs = meta.get("checksum")
            if isinstance(cs, str) and cs:
                self._checksum_to_id[cs] = int(doc_id)
            src = meta.get("source")
            if isinstance(src, str) and src:
                self._source_to_ids.setdefault(src, []).append(int(doc_id))

    def _rebuild_checksum_map(self) -> None:
        self._rebuild_maps()

    def fingerprint(self) -> str:
        """Stable-ish identity for answer-cache scoping."""
        return _sha256_text(
            str(self.path or ""),
            self.profile.name,
            str(self.profile.dim),
            str(self.profile.bit_width),
            str(self._next_id),
            str(len(self._docs)),
        )

    def _invalidate_caches(self) -> None:
        if self.search_cache is not None:
            self.search_cache.invalidate()
        if self.answer_cache is not None:
            self.answer_cache.invalidate()

    def ids_for_source(self, source: str) -> list[int]:
        return list(self._source_to_ids.get(source, []))

    def remove_source(self, source: str) -> int:
        """Remove all chunks previously indexed from ``source``. Returns count."""
        ids = self.ids_for_source(source)
        if ids:
            self.remove(ids)
        return len(ids)

    def sources(self) -> list[str]:
        return sorted(self._source_to_ids.keys())

    @classmethod
    def for_model(
        cls,
        model: str,
        *,
        dim: int | None = None,
        bit_width: int | None = None,
        path: str | Path | None = None,
    ) -> LLMIndexing:
        profile = get_profile(model, dim=dim)
        if bit_width is not None:
            profile = profile.with_overrides(bit_width=bit_width)
        return cls(profile=profile, path=Path(path) if path else None)

    @classmethod
    def load(cls, path: str | Path) -> LLMIndexing:
        root = Path(path)
        if root.suffix == ".json":
            meta_path = root
            index_path = meta_path.with_suffix("").with_suffix(_INDEX_SUFFIX)
            if not index_path.exists():
                index_path = meta_path.with_suffix("").with_suffix(_LEGACY_SUFFIX)
        else:
            index_path, meta_path = _resolve_index_paths(root)

        if not index_path.exists():
            raise FileNotFoundError(f"LLMIndexing engine file not found near {root}")
        if not meta_path.exists():
            raise FileNotFoundError(f"LLMIndexing metadata not found: {meta_path}")

        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        profile = _profile_from_meta(meta["profile"])
        # Bypass __post_init__ so we don't allocate an empty engine only to
        # throw it away (avoids transient memory spikes on repeated loads).
        obj = object.__new__(cls)
        obj.profile = profile
        obj.path = index_path
        obj.search_cache = SearchCache(max_size=1024)
        obj.answer_cache = None
        obj._docs = {int(k): v for k, v in meta.get("docs", {}).items()}
        obj._next_id = int(meta.get("next_id", 1))
        obj._checksum_to_id = {}
        obj._source_to_ids = {}
        obj._index = LLMIndexingEngine.load(str(index_path))
        obj._rebuild_maps()
        obj._warm_kernels()
        return obj

    def _warm_kernels(self) -> None:
        """Warm the engine search caches (rotation / blocked layout)."""
        prepare = getattr(self._index, "prepare", None)
        if callable(prepare):
            try:
                prepare()
            except TypeError:
                try:
                    prepare(1)
                except Exception:  # noqa: BLE001
                    pass
            except Exception:  # noqa: BLE001
                pass

    def _prepare_vectors(self, vectors: np.ndarray) -> np.ndarray:
        vecs = _as_f32_2d(vectors)
        if vecs.shape[1] != self.profile.dim:
            raise ValueError(
                f"Vector dim {vecs.shape[1]} != profile dim {self.profile.dim}"
            )
        if self.profile.normalize:
            vecs = _l2_normalize(vecs)
        return np.ascontiguousarray(vecs, dtype=np.float32)

    def add(
        self,
        vectors: np.ndarray | Sequence[Sequence[float]],
        *,
        ids: Sequence[int] | None = None,
        documents: Sequence[dict[str, Any]] | None = None,
    ) -> list[int]:
        vecs = self._prepare_vectors(vectors)
        n = vecs.shape[0]
        if ids is None:
            ids_arr = np.arange(self._next_id, self._next_id + n, dtype=np.uint64)
            self._next_id += n
        else:
            if len(ids) != n:
                raise ValueError("ids length must match number of vectors")
            ids_arr = np.asarray(ids, dtype=np.uint64)
            self._next_id = max(self._next_id, int(ids_arr.max()) + 1)

        self._index.add_with_ids(vecs, ids_arr)

        if documents is not None:
            if len(documents) != n:
                raise ValueError("documents length must match number of vectors")
            for i, doc in zip(ids_arr.tolist(), documents):
                meta = dict(doc)
                # Prefer engine id over chunk-local packing id in sidecar.
                meta["id"] = int(i)
                self._docs[int(i)] = meta
                cs = meta.get("checksum")
                if isinstance(cs, str) and cs:
                    self._checksum_to_id[cs] = int(i)
                src = meta.get("source")
                if isinstance(src, str) and src:
                    self._source_to_ids.setdefault(src, []).append(int(i))

        self._invalidate_caches()
        return [int(i) for i in ids_arr.tolist()]

    def remove(self, ids: int | Sequence[int]) -> None:
        if isinstance(ids, int):
            id_list = [ids]
        else:
            id_list = list(ids)
        if not hasattr(self._index, "remove"):
            raise RuntimeError("Underlying LLMIndexing engine does not support remove()")
        for i in id_list:
            self._index.remove(int(i))
            meta = self._docs.pop(int(i), None)
            if meta:
                cs = meta.get("checksum")
                if isinstance(cs, str) and self._checksum_to_id.get(cs) == int(i):
                    self._checksum_to_id.pop(cs, None)
                src = meta.get("source")
                if isinstance(src, str) and src in self._source_to_ids:
                    self._source_to_ids[src] = [
                        x for x in self._source_to_ids[src] if x != int(i)
                    ]
                    if not self._source_to_ids[src]:
                        self._source_to_ids.pop(src, None)
        self._invalidate_caches()

    def known_checksum(self, checksum: str) -> int | None:
        """Return existing doc id for a chunk checksum, if already indexed."""
        return self._checksum_to_id.get(checksum)

    def calibrate(self, sample: np.ndarray | Sequence[Sequence[float]]) -> bool:
        """Run engine calibration when supported.

        Returns True if calibration ran, False if unsupported by the engine.
        Prefer calling this *before* bulk add for best recall.
        """
        calibrate = getattr(self._index, "calibrate", None)
        if not callable(calibrate):
            return False
        vecs = self._prepare_vectors(sample)
        calibrate(vecs)
        return True

    def sync(self, path: str | Path | None = None) -> Path | None:
        """Incremental durable save of engine + metadata sidecar when supported."""
        sync = getattr(self._index, "sync", None)
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("No path provided for sync()")

        if target.is_dir() or not target.suffix:
            target.mkdir(parents=True, exist_ok=True)
            index_path = Path(target) / f"index{_INDEX_SUFFIX}"
            meta_path = Path(target) / "index.meta.json"
        elif target.suffix in (_INDEX_SUFFIX, _LEGACY_SUFFIX):
            index_path = target.with_suffix(_INDEX_SUFFIX)
            meta_path = target.with_suffix(".meta.json")
        else:
            index_path = target.with_suffix(_INDEX_SUFFIX)
            meta_path = target.with_suffix(".meta.json")

        index_path.parent.mkdir(parents=True, exist_ok=True)
        if callable(sync):
            sync(str(index_path))
        else:
            self._index.write(str(index_path))
        self._persist_meta(meta_path)
        self.path = index_path
        self._invalidate_caches()
        return index_path

    def _persist_meta(self, meta_path: Path) -> None:
        payload = {
            "profile": asdict(self.profile),
            "next_id": self._next_id,
            "docs": {str(k): v for k, v in self._docs.items()},
            "count": len(self._docs),
            "engine": "LLMIndexing",
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def __contains__(self, doc_id: object) -> bool:
        if not isinstance(doc_id, (int, np.integer)):
            return False
        if hasattr(self._index, "contains"):
            try:
                return bool(self._index.contains(int(doc_id)))
            except Exception:  # noqa: BLE001
                return int(doc_id) in self._docs
        return int(doc_id) in self._docs

    def __len__(self) -> int:
        try:
            return len(self._index)  # type: ignore[arg-type]
        except TypeError:
            return len(self._docs)

    def search(
        self,
        query: np.ndarray | Sequence[float],
        k: int = 10,
        *,
        allowlist: Sequence[int] | None = None,
        use_cache: bool = True,
    ) -> list[SearchHit]:
        q = self._prepare_vectors(query)

        if use_cache and self.search_cache is not None and allowlist is None:
            cached = self.search_cache.get(q[0], k, allowlist)
            if cached is not None:
                return cached  # type: ignore[return-value]

        kwargs: dict[str, Any] = {"k": k}
        if allowlist is not None:
            kwargs["allowlist"] = np.asarray(allowlist, dtype=np.uint64)

        try:
            scores, ids = self._index.search(q, **kwargs)
        except TypeError:
            # Older engine builds without allowlist kw.
            scores, ids = self._index.search(q, k)

        scores_1d = np.asarray(scores[0] if np.ndim(scores) > 1 else scores)
        ids_1d = np.asarray(ids[0] if np.ndim(ids) > 1 else ids)

        hits: list[SearchHit] = []
        for score, raw_id in zip(scores_1d.tolist(), ids_1d.tolist()):
            doc_id = int(raw_id)
            if doc_id < 0:
                continue
            meta = self._docs.get(doc_id, {})
            hits.append(
                SearchHit(
                    id=doc_id,
                    score=float(score),
                    text=str(meta.get("text", "")),
                    source=str(meta.get("source", "")),
                    meta=dict(meta),
                )
            )

        if use_cache and self.search_cache is not None and allowlist is None:
            self.search_cache.put(q[0], k, hits, allowlist)
        return hits

    def write(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("No path provided for write()")

        if target.suffix in (_INDEX_SUFFIX, _LEGACY_SUFFIX):
            index_path = target.with_suffix(_INDEX_SUFFIX)
            meta_path = target.with_suffix(".meta.json")
        elif target.is_dir() or not target.suffix:
            target.mkdir(parents=True, exist_ok=True)
            index_path = target / f"index{_INDEX_SUFFIX}"
            meta_path = target / "index.meta.json"
        else:
            index_path = target.with_suffix(_INDEX_SUFFIX)
            meta_path = target.with_suffix(".meta.json")

        index_path.parent.mkdir(parents=True, exist_ok=True)
        self._index.write(str(index_path))
        self._persist_meta(meta_path)
        self.path = index_path
        self._invalidate_caches()
        return index_path

    @property
    def size(self) -> int:
        return len(self)

    @property
    def calibration_state(self) -> str:
        state = getattr(self._index, "calibration_state", None)
        if state is None:
            return "unsupported"
        return str(state)

    @property
    def dim(self) -> int:
        return self.profile.dim

    @property
    def bit_width(self) -> int:
        return self.profile.bit_width


# Back-compat alias for older imports.
LLMIndex = LLMIndexing
