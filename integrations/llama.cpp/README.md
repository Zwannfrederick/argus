# `llama.cpp` Integration (`libargus` v2.2.1)

Pinned upstream revision: `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` (`llama.cpp` master — unified binary for `gemma4`, `qwen35moe`, `inkling2`, `inkling2_loop`, and dense models).  
Patch file: [`argus.patch`](argus.patch) (single unified patch).  
Core implementation: `argus_cache/csrc/`:
- `argus_config.h` — unified configuration, autonomous mode (`ARGUS_AUTO=1`), default-ON `ARGUS_P3_COALESCE=1`, separate `CPU_REPACK` vs `mmap` P3 crossover policies, per-K `ARGUS_P3_MIN_TOKENS_BY_K`, and default-OFF `ARGUS_CUDA_GRAPH_EXT=0`
- `argus_hetero.h` — Linux/GPU hardware probe, adaptive `n_ubatch`, VRAM budget planner
- `argus_telemetry.h` / `argus_decode_profile.h` / `argus_expert_stats.h` — lock-free atomic counters, default-OFF Level-1/Level-2 decode profiler (`ARGUS_DECODE_PROFILE=1|2`, including `last_gpu_split_hw_ms`, `lm_head_hw_ms`, `logits_d2h_hw_ms`, `sample_ms`, `gpu_active_hw_ms`, `gpu_idle_ms`), and opt-in router-level expert routing telemetry & buffered binary `ARGETRC` v1 trace (`ARGUS_EXPERT_STATS=1`, `ARGUS_EXPERT_TRACE=<path>`), exposed via `GET /props` (`"argus"`), `GET /argus/expert-stats`, and `POST /argus/reset`
- `argus_voc.h` — native C++ single-pass Value-of-Computation gate (`ARGUS_VOC_DIR` / `--argus-voc-dir`), eliminating Python/NumPy from VoC routing
- `argus_dynamic_ram.h` / `argus_dynamic_ram.cpp` — elastic host MoE RAM watchdog (512 MiB hysteresis, active under both `MADV_RANDOM` and `MADV_NORMAL`), non-active GGUF page reclaim, and looped-MoE priority pinning
- `ggml_decode_attention.cpp` / `ggml_decode_simd.h` — `K1` exact grouped SIMD CPU decode (`f32`/`f16`/`q8_0`/`q4_0`, bit-identical across thread counts)
- `ggml_kv_tiers.cpp` / `ggml_split_attention.cu` — `S1` split GPU+CPU decode, `C1` quantized mirror write-through (`f16`/`q8_0`/`q4_0`), `P2` GPU prefill attention, watermarked `argus_kv_mirrors_attach()` (copies only `[0, active_cells)`), and `~llama_io_read_{host,file,device}()` slot-restore refresh
- `ggml_layer_prefill.h` / `ggml_layer_prefill.cpp` — `P3` layer-major MoE prefill with phase-shared VRAM arena (`qwen35moe`, `gemma4`), default-ON coalescing (`ARGUS_P3_COALESCE=1`), per-K crossover thresholds, and full compatibility with `--embeddings --pooling last`, SWA, prefix reuse, and KV restore
- `gemma4.cpp` & `qwen35moe.cpp` — `ARGUS_HETERO_OVERLAP` async GPU shared-MLP / shared-expert overlap with CPU routed MoE
- Runtime dynamic MoE & Single-Pass VoC (`llama_set_argus_moe_top_k`, `llama_set_argus_moe_top_k_layers`, `preserve_kv`) — per-request `moe_top_k` (`0..64`), per-layer `moe_top_k_layers` (up to 128 layers), and `preserve_kv: true` on `/embeddings` with `end-1` SWA checkpoint and strict `moe_top_k` KV-match guard

## Build

Verify the checkout commit before applying the patch:

```bash
git -C /path/to/llama.cpp rev-parse HEAD
# expected: 5bacb7c868a2bc98682de15f447fc1ce17c9c49c

git -C /path/to/llama.cpp apply --check /path/to/ARGUS/integrations/llama.cpp/argus.patch
git -C /path/to/llama.cpp apply /path/to/ARGUS/integrations/llama.cpp/argus.patch

cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=ON \
  -DARGUS_CORE_DIR=/path/to/ARGUS/argus_cache/csrc

cmake --build /path/to/llama.cpp/build-cuda --target llama-server -j"$(nproc)"
```

## Verification Suite

```bash
# 1. Native Rust control plane, OpenAI gateway, caching, and CLI tests
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml

# 2. WebUI Markdown XSS tests (Node)
node tests/webui_markdown_xss.test.mjs

# 3. Thin Python SDK & packaging hygiene tests
.venv/bin/python -m pytest -q tests/test_import_hygiene.py tests/test_python_client.py

# 4. Native llama.cpp-next C++/CUDA kernel, P3 policy, expert telemetry & slot-restore suite
ARGUS_TEST_CUDA=1 \
ARGUS_LLAMA_CPP_DIR="$PWD/scratch/llama.cpp-next" \
ARGUS_LLAMA_BUILD=build-cuda \
ARGUS_TEST_GGUF="$PWD/scratch/models/stories15M.gguf" \
ARGUS_TEST_QUANT_GGUF="$PWD/scratch/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  .venv/bin/python -m pytest -v tests/test_native_libargus.py
```

## Live Runtime Telemetry (`GET /props["argus"]` & `argus profile`)

Use `argus profile [--json] [--reset]` (via `argusd`'s `/api/profile` and `POST /api/profile/reset`) or query `GET /props` directly when running standalone `llama-server`:

```json
{
  "enabled": true,
  "auto": true,
  "k1": true,
  "p3_ready": true,
  "p3_coalesce": true,
  "p3_calls": 2,
  "p3_tokens": 3178,
  "p3_arena_mib": 498.0,
  "kv_mirror_cells": 65536,
  "kv_total_cells": 65536,
  "kv_mirror_mib": 360.0,
  "kv_budget_mib": 1149.4,
  "s1_gpu_calls": 70,
  "s1_split_calls": 0,
  "k1_cpu_calls": 90,
  "ram_pinned_layers": 30,
  "ram_total_layers": 30,
  "ram_pinned_mib": 12544.0,
  "ram_total_mib": 12544.0,
  "ram_reclaimed_mib": 1120.0,
  "ram_loop_prioritized": false,
  "dynamic_ram": true,
  "hetero_overlap": true,
  "moe_top_k": 2,
  "moe_top_k_per_layer": false
}
```
