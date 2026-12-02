"""ARGUS: hardware-aware adaptive compute and memory runtime for llama.cpp.

Architecture (v2.2.0):
- ``rust/`` (``argusd`` + ``argus``): Native Rust control plane, process supervisor,
  hardware telemetry (sysfs D3cold + dynamic NVML), P1 adaptive VRAM planner, HTTP/SSE
  API, and embedded bare WebUI (zero Python required at runtime).
- ``argus_cache/csrc`` (``libargus``): C++/CUDA P3 double-buffered layer-major prefill,
  S1/K1 tiered KV, elastic host RAM watchdog, heterogeneous CPU/GPU overlap, and runtime
  dynamic ``moe_top_k``.
- :mod:`argus_cache.client`: Thin, zero-dependency Python HTTP/SSE client SDK for ``argusd``.
"""

from argus_cache.client import ArgusClient, ArgusClientError, SseEvent

__all__ = ["ArgusClient", "ArgusClientError", "SseEvent", "__version__"]
__version__ = "2.2.0"
