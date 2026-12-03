"""ARGUS: general-purpose hardware-adaptive inference runtime for llama.cpp.

Architecture (v2.3.0):
- ``rust/`` (``argusd`` + ``argus``): Native Rust control plane, OS-flock singleton daemon,
  composable ``ModelCapabilities`` GGUF inspector, universal hardware discovery (CPU topology,
  root-port-clamped PCIe link ceilings, NVML, RAM/swap/PSI), architecture-aware ``PlacementPlan``
  (Dense, MoE, Hybrid, Pure SSM, Multimodal, Embedding, unknown ``--fit`` fallback),
  ``CalibrationStore`` + ``argus tune`` auto-tuner, capability-gated OpenAI ``/v1/*`` gateway,
  embedded bare WebUI, native systemd/Waybar integration, and zero-Python ``argus bench`` /
  ``argus doctor`` / ``argus profile`` / ``argus replay`` tooling.
- ``argus_cache/csrc`` (``libargus``): C++/CUDA P3 double-buffered layer-major MoE prefill,
  S1/K1 tiered KV, explicit lifecycle shutdown, generalized Dense+MoE elastic host RAM watchdog,
  heterogeneous CPU/GPU overlap, native C++ VoC, runtime dynamic ``moe_top_k``, and default-OFF
  Level-1/2 decode profiler (including Dense CPU ``GGML_OP_MUL_MAT``).
- :mod:`argus_cache.client`: Thin, zero-dependency Python HTTP/SSE client SDK for ``argusd``.
"""

from argus_cache.client import ArgusClient, ArgusClientError, SseEvent

__all__ = ["ArgusClient", "ArgusClientError", "SseEvent", "__version__"]
__version__ = "2.3.0"
