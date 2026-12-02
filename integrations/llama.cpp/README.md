# `llama.cpp` Integration (`libargus` v2.0)

Pinned upstream revision: `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` (`llama.cpp` master — unified binary for `gemma4`, `qwen35moe`, `inkling2`, `inkling2_loop`, and dense models).  
Patch file: [`argus.patch`](argus.patch) (single unified patch).  
Core implementation: `argus_cache/csrc/`:
- `argus_config.h` — unified configuration & autonomous mode (`ARGUS_AUTO=1`)
- `argus_hetero.h` — Linux/GPU hardware probe, adaptive `n_ubatch`, VRAM budget planner
- `argus_telemetry.h` / `argus_decode_profile.h` — lock-free atomic counters and optional `P0` decode profiler (`ARGUS_DECODE_PROFILE=1|2`, `GET /props?reset_profile=1`) exported via `llama_argus_telemetry_json()` to `GET /props` (`"argus"`)
- `argus_dynamic_ram.h` / `argus_dynamic_ram.cpp` — elastic host MoE RAM watchdog (512 MiB hysteresis, active under both `MADV_RANDOM` and `MADV_NORMAL`), non-active GGUF page reclaim, and looped-MoE priority pinning
- `ggml_decode_attention.cpp` / `ggml_decode_simd.h` — `K1` exact grouped SIMD CPU decode (`f32`/`f16`/`q8_0`/`q4_0`, bit-identical across thread counts)
- `ggml_kv_tiers.cpp` / `ggml_split_attention.cu` — `S1` split GPU+CPU decode, `C1` quantized mirror write-through (`f16`/`q8_0`/`q4_0`), `P2` GPU prefill attention, watermarked `argus_kv_mirrors_attach()` (copies only `[0, active_cells)`), and `~llama_io_read_{host,file,device}()` slot-restore refresh
- `ggml_layer_prefill.h` / `ggml_layer_prefill.cpp` — `P3` layer-major MoE prefill with phase-shared VRAM arena (`qwen35moe`, `gemma4`), compatible with `--embeddings --pooling last` and `ARGUS_P3_COALESCE=1`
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
# 1. Python runtime, VoC router, bare WebUI & hygiene suite
.venv/bin/python -m pytest -q --ignore=tests/test_native_libargus.py

# 2. Native llama.cpp-next C++/CUDA kernel, slot-restore & telemetry suite
ARGUS_TEST_CUDA=1 \
ARGUS_LLAMA_CPP_DIR="$PWD/scratch/llama.cpp-next" \
ARGUS_LLAMA_BUILD=build-cuda \
ARGUS_TEST_GGUF="$PWD/scratch/models/stories15M.gguf" \
ARGUS_TEST_QUANT_GGUF="$PWD/scratch/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  .venv/bin/python -m pytest -v tests/test_native_libargus.py
```

## Live Runtime Telemetry (`GET /props["argus"]`)

```json
{
  "enabled": true,
  "auto": true,
  "k1": true,
  "p3_ready": true,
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
