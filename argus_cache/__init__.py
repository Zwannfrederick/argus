"""ARGUS: hardware-aware adaptive compute and memory runtime for llama.cpp.

Architecture (v2.2.1):
- ``rust/`` (``argusd`` + ``argus``): Native Rust control plane, process supervisor,
  OpenAI-compatible ``/v1/*`` gateway, hardware telemetry (sysfs D3cold + dynamic NVML),
  P1 adaptive VRAM planner, metadata caches, embedded bare WebUI, and native
  ``argus bench`` / ``argus profile`` / ``argus replay`` tooling (zero Python required at runtime).
- ``argus_cache/csrc`` (``libargus``): C++/CUDA P3 double-buffered layer-major prefill
  (default-ON coalescing + fingerprint-keyed K-aware crossover policies), S1/K1 tiered KV,
  elastic host RAM watchdog, heterogeneous CPU/GPU overlap, native C++ VoC, runtime
  dynamic ``moe_top_k``, and default-OFF diagnostic profiler & expert routing telemetry.
- :mod:`argus_cache.client`: Thin, zero-dependency Python HTTP/SSE client SDK for ``argusd``.
"""

from argus_cache.client import ArgusClient, ArgusClientError, SseEvent

__all__ = ["ArgusClient", "ArgusClientError", "SseEvent", "__version__"]
__version__ = "2.2.1"
