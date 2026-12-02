# ARGUS Architecture (v2.0)

ARGUS is a hardware-aware **adaptive compute and memory runtime** compiled into `llama.cpp` (`libargus`), paired with a pure-NumPy VoC dynamic-K router and a bare Ollama-style chat WebUI.

Its single goal: **maximize usable throughput and context length on consumer GPU/RAM hardware (4 GB VRAM + 32 GB DDR4) without freezing the desktop**, by attacking the actual physical bottleneck — PCIe and DDR4 bandwidth — on two orthogonal axes:
1. **Memory & Bandwidth Plane (`libargus` C++/CUDA):** eliminate redundant expert PCIe transfers (`P3`), eliminate 8× CPU KV re-reads (`K1`/`S1`/`C1`), overlap GPU shared-MLP with CPU routed MoE (`ARGUS_HETERO_OVERLAP`), and keep host RAM elastic for desktop coexistence (`Dynamic RAM Watchdog`).
2. **Adaptive Compute Plane (Runtime `moe_top_k` + `KAT-LoRA` + Single-Pass `VoC`):** instead of speculative decoding / MTP (which empirically *slows* 128-expert DDR4 MoE by `10–19%` due to multi-token expert read amplification), dynamically divide DDR4 expert reads per request (`moe_top_k ∈ {2, 4, 8}`) and per layer (`moe_top_k_layers`) using a self-supervised `11 KB` VoC gate (`voc_gate_q40.npz`) over preserved slot KV.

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
  |   - argus_telemetry.h -> GET /props ["argus"]:
  |     * Lock-free atomic counters (P3, S1/K1, KV mirror cells, RAM pinned/reclaimed, active moe_top_k).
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
  |       N-1 tokens (zero double prefill); escalating `K=2 -> K=4/8` invalidates cleanly (zero KV contamination).
  |
  +-- [4. Python Runtime & Bare Chat UI]
      - argus_cache/adapters/llama_server.py: GGUF layout parser, MoE & --no-mmproj-offload VRAM planner.
      - argus_cache/voc.py: Pure-NumPy VoC gate loader (`voc_gate_q40.npz`), single-pass router, hourglass profile.
      - argus_cache/webui/server.py + static/: Bare Ollama-style chat UI (:8090) + LoRA hot-swap proxy.
      - scripts/argus_service.py + argus_cache/chat_cli.py: Service controller and terminal chat CLI.
```

---

## Design Invariants

1. **Exactness first:** `K1`/`S1`/`C1`, `P3`, and `ARGUS_HETERO_OVERLAP` never approximate attention or logits; every path is tested against reference (`< 2e-6` vs `float64`) and greedy token parity.
2. **Feature-flagged:** Every runtime lever is toggleable via `ARGUS_*` environment variables or per-request JSON fields for controlled A/B comparisons.
3. **Graceful fallback:** Unsupported attention features (MLA, ALiBi, soft-cap, sinks, `-np > 1`, fused `kv_rows`) fall back to stock `llama.cpp` KV at load time.
4. **Zero PyTorch dependency:** `argus_cache` imports only Python stdlib (plus `fastapi`/`uvicorn`/`httpx`/`numpy` for optional WebUI & VoC).
