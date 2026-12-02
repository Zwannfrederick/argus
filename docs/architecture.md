# ARGUS Architecture (v2.0.1)

ARGUS is a hardware-aware **adaptive compute and memory runtime** compiled into `llama.cpp` (`libargus`), paired with a pure-NumPy VoC dynamic-K router, multi-LoRA cassette management, and a bare Ollama-style chat WebUI.

Its scope is strictly four optimization axes on consumer GPU/RAM hardware (4 GB VRAM + 32 GB DDR4):
1. **Compute:** runtime per-request `moe_top_k`, per-layer `moe_top_k_layers` schedules, and reasoning-budget routing.
2. **Memory:** elastic host MoE RAM pinning (`Dynamic RAM Watchdog`), non-active GGUF page reclaim, and exact `K1`/`S1`/`C1` tiered quantized KV caches.
3. **Bandwidth:** phase-shared `P3` layer-major MoE prefill, `ARGUS_HETERO_OVERLAP` async GPU shared-MLP ↔ CPU routed-MoE overlap (`qwen35moe`, `gemma4`), watermarked `argus_kv_mirrors_attach()`, and `P0` zero-perturbation decode roofline profiling (`ARGUS_DECODE_PROFILE=1|2`).
4. **Capability:** single-pass `preserve_kv` VoC routing (`argus_cache/voc.py`) and GGUF-verified multi-LoRA specialist cassette hot-swap (`argus_cache/adapters/lora.py`).

---

## System Map

```text
llama.cpp (5bacb7c) + integrations/llama.cpp/argus.patch + argus_cache/csrc/ (libargus)
  |
  +-- [1. Memory & Desktop Coexistence]
  |   - argus_dynamic_ram.cpp:
  |     * Reclaims OS page cache for GPU-offloaded GGUF regions on load.
  |     * Priority-pins host MoE layers (loop-core 3x layers first on inkling2_loop).
  |     * Runs a 512 MiB hysteresis watchdog under ARGUS_AUTO=1 (both MADV_RANDOM and MADV_NORMAL)
  |       to yield upper layers when desktop/IDE needs RAM.
  |   - argus_telemetry.h + argus_decode_profile.h -> GET /props ["argus"]:
  |     * Lock-free atomic counters (P3, S1/K1, KV mirror cells, RAM pinned/reclaimed, active moe_top_k).
  |     * Optional P0 decode profiler (ARGUS_DECODE_PROFILE=1|2, GET /props?reset_profile=1):
  |       non-overlapping host timeline + async CUDA hardware event timings (gpu_pre_hw_ms,
  |       gpu_post_hw_ms, overlap_upper_bound_ms, event_ring_overflows) + Level-2 CPU
  |       MUL_MAT_ID/barrier breakdown.
  |
  +-- [2. Prefill Plane]
  |   - ggml_layer_prefill.cpp (P3 Layer-Major MoE Prefill):
  |     * Detaches KV mirrors, borrows the phase-shared VRAM arena to stage one layer's
  |       --cpu-moe experts on GPU across all ubatches (1x PCIe transfer/layer).
  |     * Works cleanly alongside --embeddings --pooling last (skips pooling on intermediate layers).
  |     * ARGUS_P3_COALESCE=1 collapses hybrid checkpoint splits to one prefill pass per request.
  |   - ggml_kv_tiers.cpp (P2 GPU Prefill Attention & Minimal Mirror Re-Attach):
  |     * Tracks active_cells watermark per KV tensor so argus_kv_mirrors_attach() copies only
  |       populated rows [0, active_cells) instead of full mirror capacity.
  |
  +-- [3. Decode & Adaptive Compute Plane]
  |   - ggml_decode_attention.cpp (K1) + ggml_split_attention.cu (S1/C1):
  |     * Exact grouped SIMD CPU decode over host KV + quantized (f16/q8_0/q4_0) GPU mirror,
  |       merged via exact log-sum-exp. Mirrors refresh automatically on slot restore.
  |   - Heterogeneous Overlap (qwen35moe.cpp & gemma4.cpp + ggml-backend.cpp):
  |     * Pre-launches GPU shared MLP / shared expert asynchronously while CPU runs routed MoE.
  |   - Dynamic & Per-Layer MoE Top-K (llama-graph.{h,cpp}, server-context.cpp):
  |     * Per-request `moe_top_k` and per-layer `moe_top_k_layers` (up to 128 layers) without restart.
  |   - Single-Pass KV-Preserving VoC Probe (server-context.cpp + argus_cache/voc.py):
  |     * `/embeddings` accepts `preserve_kv: true`, creating a single `end-1` SWA-safe checkpoint
  |       and keeping slot KV intact.
  |     * Slot tracks `(prompt_moe_top_k, prompt_moe_top_k_layers)`: matching `K=2 -> K=2` reuses
  |       cached KV (zero double prefill); escalating `K=2 -> K=4/8` invalidates cleanly (zero KV leak).
  |
  +-- [4. Python Runtime, Multi-LoRA & Bare Chat UI]
      - argus_cache/adapters/llama_server.py: GGUF layout parser, MoE & --no-mmproj-offload VRAM planner.
      - argus_cache/adapters/lora.py: GGUF tensor/dim compatibility verifier, VRAM-gated multi-LoRA
        discovery (max 4, config precedence, configurable via extra_dirs / ARGUS_LORA_DIRS).
      - argus_cache/voc.py: Pure-NumPy VoC gate loader (`voc_gate_q40.npz`), single-pass router, hourglass profile.
      - argus_cache/webui/server.py + static/: Bare Ollama-style chat UI (:8090) with serialized slot lock,
        per-request LoRA isolation, and multi-LoRA cassette switcher.
      - scripts/argus_service.py + argus_cache/chat_cli.py: Service controller and terminal chat CLI.
```

---

## Design Invariants

1. **Exactness first:** `K1`/`S1`/`C1`, `P3`, and `ARGUS_HETERO_OVERLAP` never approximate attention or logits; every path is tested against reference (`< 2e-6` vs `float64`) and greedy token parity.
2. **Feature-flagged:** Every runtime lever is toggleable via `ARGUS_*` environment variables or per-request JSON fields for controlled A/B comparisons.
3. **Graceful fallback:** Unsupported attention features (MLA, ALiBi, soft-cap, sinks, `-np > 1`, fused `kv_rows`) fall back to stock `llama.cpp` KV at load time.
4. **Zero PyTorch dependency:** `argus_cache` imports only Python stdlib (plus `fastapi`/`uvicorn`/`httpx`/`numpy` for optional WebUI & VoC).
