"""ARGUS: hardware-aware resource management for llama.cpp inference.

The runtime is ``libargus`` (``argus_cache/csrc``), compiled into llama.cpp through
the patches in ``integrations/llama.cpp``. This package carries its launcher
(:mod:`argus_cache.adapters.llama_server`) and ARGUS Studio (:mod:`argus_cache.webui`).
"""
