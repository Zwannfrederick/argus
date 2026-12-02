# ARGUS Architecture (v2.1.0)

ARGUS is a hardware-aware **adaptive compute and memory runtime** compiled into `llama.cpp` (`libargus`), paired with an adaptive VRAM & RAM budget planner, pure-NumPy VoC dynamic-K router, multi-LoRA cassette management, and a bare Ollama-style chat WebUI.

Its scope is strictly four optimization axes on consumer GPU/RAM hardware (4 GB VRAM + 32 GB DDR4):
1. **Compute:** runtime per-request `moe_top_k`, per-layer `moe_top_k_layers`, `CPU_REPACK` AVX-512/AVX2 `Q4_0_8x8` MoE decode, and reasoning-budget routing.
2. **Memory:** adaptive VRAM & RAM budget planner (`balanced`/`decode`/`prefill`/`coexist`), elastic host MoE RAM pinning (`Dynamic RAM Watchdog`), non-active GGUF page reclaim, and exact `K1`/`S1`/`C1` tiered quantized KV caches with GPU-resident Hadamard rotation (`k_rot`/`v_rot` on `CUDA0`).
3. **Bandwidth:** double-buffered async `P3` DMA layer-major MoE prefill (`ARGUS_P3_BUFFERS=auto|1|2`) with cooperative Copy-Engine yielding and bit-exact `Q4_0_8x8` streaming un-repack, `ARGUS_HETERO_OVERLAP` (`qwen35moe`, `gemma4`), watermarked `argus_kv_mirrors_attach()`, and `P0` zero-perturbation decode roofline profiling (`ARGUS_DECODE_PROFILE=1|2`).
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
  |   - ggml_layer_prefill.cpp + ggml_cuda_external.cu (P3 Double-Buffered Async DMA):
  |     * Detaches KV mirrors, borrows the phase-shared VRAM arena (slot 0) and leases slot 1
  |       on-demand only during prefill (freed immediately in argus_expert_cache_unload()).
  |     * Dedicated low-priority non-blocking dma_stream + 2x2 MiB pinned bounce ring + background
  |       staging worker (memcpy or bit-exact streaming Q4_0_8x8 un-repack) + cooperative Copy-Engine
  |       yield during brief ubatch H2D input copies.
  |     * Sizes slot offsets via ggml_backend_buft_get_alloc_size() (safe for CUDA 512-elem quant pad).
  |     * Works cleanly alongside --embeddings --pooling last; ARGUS_P3_COALESCE=1 collapses splits.
  |   - ggml_kv_tiers.cpp (P2 GPU Prefill Attention & Minimal Mirror Re-Attach):
  |     * Tracks active_cells watermark per KV tensor so argus_kv_mirrors_attach() copies only
  |       populated rows [0, active_cells) instead of full mirror capacity.
  |
  +-- [3. Decode & Adaptive Compute Plane]
  |   - ggml_decode_attention.cpp (K1) + ggml_split_attention.cu (S1/C1) + llama-kv-cache.cpp:
  |     * Exact grouped SIMD CPU decode over host KV + quantized (f16/q8_0/q4_0) GPU mirror,
  |       merged via exact log-sum-exp. Places Q4_0 Hadamard k_rot/v_rot on CUDA0 under -nkvo
  |       (eliminating 25 per-layer CPU bounces on Gemma 4: 87 -> 62 splits/tok).
  |   - Heterogeneous Overlap (qwen35moe.cpp, gemma4.cpp, llama-graph.cpp, ggml-backend.cpp):
  |     * Pre-launches GPU shared MLP / shared expert asynchronously while CPU runs routed MoE
  |       (30/30 launches on both mmap and CPU_REPACK Q4_0_8x8).
  |   - Dynamic & Per-Layer MoE Top-K (llama-graph.{h,cpp}, server-context.cpp):
  |     * Per-request `moe_top_k` and per-layer `moe_top_k_layers` (up to 128 layers) without restart.
  |   - Single-Pass KV-Preserving VoC Probe (server-context.cpp + argus_cache/voc.py):
  |     * `/embeddings` accepts `preserve_kv: true`, creating a single `end-1` SWA-safe checkpoint
  |       and keeping slot KV intact.
  |     * Slot tracks `(prompt_moe_top_k, prompt_moe_top_k_layers)`: matching `K=2 -> K=2` reuses
  |       cached KV (zero double prefill); escalating `K=2 -> K=4/8` invalidates cleanly (zero KV leak).
  |
  +-- [4. Python Runtime, Adaptive VRAM Planner, Multi-LoRA & Bare Chat UI]
      - argus_cache/adapters/llama_server.py: GGUF layout parser (tied-embedding aware, quant types), launcher.
      - argus_cache/adapters/vram_planner.py: P1 adaptive VRAM & RAM budget planner (balanced/decode/prefill/
        coexist, -nkvo shared arena, +240 MiB GPU-MoE compute overhead, RAM-gated Q4_0 CPU_REPACK).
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
