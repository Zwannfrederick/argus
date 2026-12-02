# `llama.cpp` Integration (`libargus` v1.0)

Pinned upstream revision: `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` (`llama.cpp` master — supports `qwen35moe`, `gemma4`, `inkling2`, `inkling2_loop`, and dense models in one unified binary).  
Patch file: [`argus.patch`](argus.patch) (single unified patch; replaces the legacy multi-patch split and removed v0.7 disk KV files).  
Core implementation: `argus_cache/csrc/`:
- `argus_config.h` — unified configuration & autonomous mode (`ARGUS_AUTO=1`)
- `argus_hetero.h` — hardware capability probe, adaptive `n_ubatch`, VRAM planner
- `argus_telemetry.h` — header-only lock-free atomic counters exported via `llama_argus_telemetry_json()` to `GET /props` (`"argus"`)
- `argus_dynamic_ram.h` / `argus_dynamic_ram.cpp` — elastic host MoE RAM watchdog with 512 MiB hysteresis, non-active GGUF page reclaim, and **Looped-MoE priority pinning** (`inkling2_loop` loop-core layers pin first, yield last)
- `ggml_decode_attention.cpp` / `ggml_decode_simd.h` — `K1` exact grouped SIMD CPU decode (`f32`/`f16`/`q8_0`/`q4_0`, bit-identical across thread counts)
- `ggml_kv_tiers.cpp` / `ggml_split_attention.cu` — `S1` split GPU+CPU decode, `C1` mixed-precision write-through (`f16`/`q8_0`/`q4_0` host + `f16` GPU mirror), `P2` GPU prefill attention, and `~llama_io_read_{host,file,device}()` mirror refresh on slot/state restore
- `ggml_layer_prefill.h` / `ggml_layer_prefill.cpp` — `P3` layer-major MoE prefill with phase-shared VRAM arena (`Qwen3.6-35B-A3B`, `Gemma-4`) and `ARGUS_P3_COALESCE=1`
- Runtime dynamic `moe_top_k` (`llama_set_argus_moe_top_k`, `llama_get_argus_moe_top_k`) — per-request `moe_top_k` (`0..64`, `0` = model default) on `/v1/chat/completions`, `/completion`, and `/embeddings` without restarting `llama-server` (graph reuse respects active `K`)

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

With no `ARGUS_*` environment variable set, the compiled binary follows the stock `llama.cpp` KV and prefill path (with passive non-active GGUF page reclaim and live `/props` `"argus"` reporting).

## Native Verification Suite

```bash
ARGUS_TEST_CUDA=1 \
ARGUS_LLAMA_CPP_DIR="$PWD/scratch/llama.cpp-next" \
ARGUS_LLAMA_BUILD=build-cuda \
ARGUS_TEST_GGUF="$PWD/scratch/models/stories15M.gguf" \
ARGUS_TEST_QUANT_GGUF="$PWD/scratch/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  .venv/bin/python -m pytest -v tests/test_native_libargus.py
```

Covers:
1. `K1` SIMD (`-march=native`) & scalar parity across 10 geometries and `{1,2,3,4,8}` threads.
2. `S1` CUDA split GPU+CPU attention + `C1` tier append parity.
3. End-to-end 22-step `Qwen2.5-0.5B` parity (`f16`, `q8_0`, `q4_0` × `k1`, `mirror`, `split`), including `seq_rm` crop, `llama_state_set_data` restore, and dirty-mirror `llama_state_seq_load_file` (`POST /slots/0?action=restore`) parity.
4. `GET /props` live `"argus"` JSON telemetry check.
5. Graceful fallback to stock `llama.cpp` KV on unsupported features (`-np 2`, MLA, ALiBi, soft-capping, sinks, fused `kv_rows`).

## Live Runtime Telemetry (`GET /props`)

`llama_argus_telemetry_json()` (declared in `include/llama.h`) populates `"argus"` inside `llama-server`'s `GET /props` response:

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
  "ram_pinned_layers": 40,
  "ram_total_layers": 40,
  "ram_pinned_mib": 18662.0,
  "ram_total_mib": 18662.0,
  "ram_reclaimed_mib": 1521.9,
  "ram_loop_prioritized": false,
  "dynamic_ram": true,
  "hetero_overlap": true
}
```

## Measured Records

- [v1.0 Unified Engine & Slot Persistence (2026-11-24)](../../docs/measurements/v100-2026-11-24/README.md)
- [v0.8 Heterogeneous Scheduler & Adaptive RAM/VRAM (2026-10-27)](../../docs/measurements/v080-libargus-2026-10-27/hetero_architecture_report.md)
- [v0.8 M1 Long-Context Tiers 32K–128K (2026-09-27)](../../docs/measurements/v080-m1-2026-09-27/README.md)
- [v0.8 P3 Layer-Major Prefill 5.3K–64K (2026-09-28)](../../docs/measurements/v080-prefill-2026-09-28/README.md)
