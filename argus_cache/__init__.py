"""ARGUS: hardware-aware adaptive compute and memory runtime for llama.cpp.

Core components:
- ``argus_cache/csrc`` (``libargus``): C++/CUDA P3 layer-major prefill, S1/K1 tiered KV,
  elastic host RAM watchdog, heterogeneous CPU/GPU overlap, and runtime dynamic ``moe_top_k``.
- :mod:`argus_cache.adapters.llama_server`: GGUF layout planner and ``llama-server`` launcher.
- :mod:`argus_cache.voc`: Pure-NumPy self-supervised VoC gate & single-pass KV-preserving router.
- :mod:`argus_cache.cli`: Service controller and terminal chat CLI.
- :mod:`argus_cache.webui`: Minimal Ollama-style bare chat WebUI.
"""

__version__ = "2.0.1"
