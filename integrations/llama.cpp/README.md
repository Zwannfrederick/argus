# `llama.cpp` Integration (`libargus` v2.4.0)

Pinned upstream revision: `1579b02545274244eb159d204218d8dfab37baf0` (`llama.cpp` v1.1.1 / `b12977` — unified cross-vendor binary supporting `qwen4exp` + MTP + PLE `--lazy-mode`, `gemma4`, `qwen35moe`, `inkling2`, `inkling2_loop`, recurrent/RWKV-7, embedding, and dense models across CPU-only, CUDA, ROCm/HIP, and Vulkan).  
Patch file: [`argus.patch`](argus.patch) (single unified patch).  
Core implementation: `argus_cache/csrc/`:
- `argus_backend.h` / `argus_gpu_runtime.h` — backend-neutral GGML HAL (`GPU|IGPU`, UMA detection, pinned host buffer discovery) and CUDA/HIP runtime + Wave32/Wave64 subgroup compatibility shim
- `argus_adaptive_mtp.h` — opt-in (`ARGUS_ADAPTIVE_MTP=1`, default OFF) lossless closed-loop Adaptive MTP draft-length controller: Phase III calibrated `n=1..2` bounds for single-layer MTP (`qwen4exp`), verification-duration + effective `tok/s` net-benefit modulation alongside acceptance EMA, default block on low-K (`moe_top_k < K_default`) + MTP (override via `ARGUS_MTP_ALLOW_LOW_K=1` or `argus_mtp_allow_low_k: true`), and exponential-backoff circuit breaker
- `argus_voc.h` — native C++ single-pass Value-of-Computation gate (`ARGUS_VOC_DIR` / `--argus-voc-dir`), validating against true `llama_model_n_embd_out` (returns explicit `unsupported_dim_mismatch` fallback without projection when model embedding width differs, e.g. 4-branch `8192`-dim `qwen4exp`)
- `ggml_layer_prefill.h` / `ggml_layer_prefill.cpp` — `P3` layer-major MoE prefill with phase-shared VRAM arena (`qwen35moe`, non-PLE `gemma4`; **`qwen4exp` is intentionally excluded** due to 4-branch HC residual width, PLE `ubatch.token!=nullptr`, and `llama_memory_hybrid_idx_context` QSA indexer cache without `argus_seek`), default-ON coalescing (`ARGUS_P3_COALESCE=1`), and per-K crossover thresholds
- `gemma4.cpp` & `qwen35moe.cpp` — `ARGUS_HETERO_OVERLAP` async GPU shared-MLP / shared-expert overlap with CPU routed MoE
- Runtime dynamic MoE & Single-Pass VoC (`llama_set_argus_moe_top_k`, `llama_set_argus_moe_top_k_layers`, `preserve_kv`) — per-request `moe_top_k` (`0..64`), per-layer `moe_top_k_layers` (up to 128 layers), and `preserve_kv: true` on `/embeddings` with `end-1` SWA checkpoint and strict `moe_top_k` KV-match guard

## Build

Preferred cross-vendor builder (`--profile portable` for AVX2 distributable binaries with `argus_build_fingerprint.json`, or `--profile native` for host-tuned builds):

```bash
# Distributable AVX2 portable build (AVX-512 explicitly OFF; multi-arch CUDA 75;80;86;89):
bash scripts/build_backend.sh cuda --profile portable

# Local machine-optimized build (-DGGML_NATIVE=ON):
bash scripts/build_backend.sh auto --profile native
```

Manual build from checkout (`1579b02545274244eb159d204218d8dfab37baf0`):

```bash
git -C /path/to/llama.cpp rev-parse HEAD
# expected: 1579b02545274244eb159d204218d8dfab37baf0

git -C /path/to/llama.cpp apply --check /path/to/ARGUS/integrations/llama.cpp/argus.patch
git -C /path/to/llama.cpp apply /path/to/ARGUS/integrations/llama.cpp/argus.patch

cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89" \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF \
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
