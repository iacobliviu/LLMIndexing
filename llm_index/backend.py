"""Private vector-engine backend for LLMIndexing.

The compressed ANN implementation is loaded from an optional installed
engine package. Callers should only use :class:`~llm_index.index.LLMIndexing`
— never import this module's vendor symbols from application code.
"""

from __future__ import annotations

try:
    # Vendor engine (install-time dependency). Kept private so the public
    # API is branded LLMIndexing only.
    from turbovec import IdMapIndex as _VendorIdMapIndex
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "LLMIndexing requires the 'turbovec' package for the vector engine. "
        "Install with: pip install turbovec"
    ) from exc

# Internal alias — do not re-export from llm_index.__init__.
LLMIndexingEngine = _VendorIdMapIndex

__all__ = ["LLMIndexingEngine"]
