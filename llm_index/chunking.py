"""Text chunking tuned per embedding-model profile."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from llm_index.profiles import ModelProfile

_WS_RE = re.compile(r"\s+")
_PARA_RE = re.compile(r"\n{2,}")


@dataclass(slots=True)
class Chunk:
    id: int
    text: str
    source: str
    start: int
    end: int
    checksum: str

    def to_meta(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "start": self.start,
            "end": self.end,
            "checksum": self.checksum,
            "text": self.text,
        }


def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _token_estimate(text: str) -> int:
    # Cheap approx used for chunk budgets (≈4 chars / token for English).
    return max(1, (len(text) + 3) // 4)


def chunk_text(
    text: str,
    *,
    source: str,
    profile: ModelProfile,
    start_id: int = 0,
) -> list[Chunk]:
    """Split text into overlapping chunks sized for the embedding model.

    Strategy: paragraph-aware packing into ``profile.chunk_size`` token budgets,
    with ``profile.chunk_overlap`` carried into the next window. This preserves
    sentence boundaries better than naive fixed character slicing and matches
    what LLMIndexing recall cares about (semantically coherent units).
    """
    if not text or not text.strip():
        return []

    size = max(64, profile.chunk_size)
    overlap = max(0, min(profile.chunk_overlap, size // 2))
    paragraphs = [p.strip() for p in _PARA_RE.split(text) if p.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_tokens = 0
    char_cursor = 0
    # Map paragraph → original offset for metadata.
    offsets: list[int] = []
    search_from = 0
    for p in paragraphs:
        idx = text.find(p, search_from)
        if idx < 0:
            idx = search_from
        offsets.append(idx)
        search_from = idx + len(p)

    def flush(force: bool = False) -> None:
        nonlocal buf, buf_tokens, char_cursor
        if not buf:
            return
        if not force and buf_tokens < size:
            return
        body = "\n\n".join(buf)
        body = body.strip()
        if not body:
            buf, buf_tokens = [], 0
            return
        start = char_cursor
        end = start + len(body)
        cid = start_id + len(chunks)
        digest = hashlib.sha1(f"{source}\0{body}".encode()).hexdigest()[:16]
        chunks.append(
            Chunk(id=cid, text=body, source=source, start=start, end=end, checksum=digest)
        )
        if overlap > 0 and not force:
            # Keep a trailing overlap window for continuity.
            keep: list[str] = []
            keep_tok = 0
            for part in reversed(buf):
                t = _token_estimate(part)
                if keep_tok + t > overlap and keep:
                    break
                keep.append(part)
                keep_tok += t
            keep.reverse()
            buf = keep
            buf_tokens = keep_tok
            # Approximate next start as end - overlap chars.
            char_cursor = max(start, end - overlap * 4)
        else:
            buf, buf_tokens = [], 0
            char_cursor = end

    for para, off in zip(paragraphs, offsets):
        # If a single paragraph exceeds the budget, hard-split by sentences/words.
        ptok = _token_estimate(para)
        if ptok > size:
            flush(force=True)
            char_cursor = off
            for piece in _hard_split(para, size):
                buf = [piece]
                buf_tokens = _token_estimate(piece)
                flush(force=True)
            continue

        if buf_tokens + ptok > size and buf:
            flush(force=True)
            char_cursor = off
        if not buf:
            char_cursor = off
        buf.append(para)
        buf_tokens += ptok
        if buf_tokens >= size:
            flush(force=True)

    flush(force=True)
    return chunks


def _hard_split(text: str, size: int) -> list[str]:
    words = text.split()
    out: list[str] = []
    buf: list[str] = []
    tok = 0
    for w in words:
        wt = _token_estimate(w)
        if tok + wt > size and buf:
            out.append(" ".join(buf))
            buf, tok = [], 0
        buf.append(w)
        tok += wt
    if buf:
        out.append(" ".join(buf))
    return out or [text]
