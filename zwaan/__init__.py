"""Zwaan Inference: hardware-adaptive native LLM inference engine.

This package provides the thin, zero-dependency Python HTTP/SSE client SDK
for the Rust control-plane daemon (`zwaand`, legacy alias `argusd`).
"""

from zwaan.client import SseEvent, ZwaanClient, ZwaanClientError

__all__ = ["ZwaanClient", "ZwaanClientError", "SseEvent", "__version__"]
__version__ = "3.0.0.dev0"
