# ARGUS (`libargus` + Adaptive MoE Runtime)

**A hardware-aware adaptive compute & memory optimization runtime for `llama.cpp` on consumer GPUs (4 GB VRAM + 32 GB RAM), paired with a bare Ollama-style local chat UI.**

ARGUS attacks the real bottleneck of local sparse MoE inference — **DDR4 and PCIe bandwidth** — from two sides simultaneously:
1. **Memory & Bandwidth Orchestration (`libargus`, C++/CUDA):** phase-shared `P3` layer-major MoE prefill, exact `S1/K1/C1` quantized KV tiers, async GPU shared-MLP ↔ CPU routed-MoE overlap (`qwen35moe` & `gemma4`), and an elastic host-RAM watchdog that keeps the desktop smooth.
2. **Adaptive Compute (`Gemma-4-26B-A4B-QAT-KAT-v1` + Single-Pass `VoC` + Dynamic `moe_top_k`):** dynamically adjusts active MoE experts per request (`moe_top_k ∈ {2, 4, 8}`) and per layer (`moe_top_k_layers`) on one running `llama-server` using an `11 KB` self-supervised VoC gate (`voc_gate_q40.npz`) with `preserve_kv` single-pass KV reuse and multi-LoRA hot-swap.

Official adaptive-compute adapter & VoC gate: **[ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1](https://huggingface.co/ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1)**.

[![packaging](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml)

Türkçe belge: [README_TR.md](README_TR.md) · Mimari: [docs/architecture.md](docs/architecture.md)

---

## Verified Results (RTX 3050 Ti 4 GB + i5-11300H + 32 GiB DDR4)

Every figure below comes from a recorded run or regression test on the same consumer laptop (`PCIe Gen3 x4 = 3.14 GB/s`, `DDR4 = 42.2 GB/s`).

| Capability | Verified Evidence | Reference |
|---|---|---|
| **ARGUS v2.0 on Gemma 4 26B QAT (`Q4_0`) + KAT-v1** | **`2,445 / 4,096 MiB`** VRAM (`ARGUS_AUTO=1`, `30/30` RAM layers pinned, `923 MiB` reclaimed); `gemma4` `ARGUS_HETERO_OVERLAP`: **`+14.6%` at `K=8`** (`16.95→19.43 tok/s`), **`+10.8%` at `K=4`** (`26.23→29.05`), **`+11.4%` at `K=2`** (`34.82→38.78`), **100% greedy exact parity**; single-pass `preserve_kv` VoC reuses **`664/666` KV (`99.7%`)** & cuts 666-tok total wall time **`2.00×`** (`10.83s→5.42s`, `0` KV leak on escalation); hourglass `moe_top_k_layers` (`4/8/4`): **`23.20 tok/s` (`+19.4%` vs `K=8`)**; `P3` under `--embeddings` bit-exact (`cos=1.000000`) | [v2.0 measurements](docs/measurements/v200-2026-12-02/README.md) |
| **Gemma 4 26B QAT + KAT-LoRA v1 Quality & Vision** | Vision `--no-mmproj-offload` fits 4 GB (`2.7–2.8 GiB`); Hard 16-problem suite `Base 7/16 → KAT 14/16` at both `K=8` and `K=4` (`1.5×` speed, `2×` accuracy); live `11 KB` VoC `AUROC 0.9437`, `18/20 (90%)` | [HF Model Card](https://huggingface.co/ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1) |
| **Unified `Qwen3.6-35B-A3B` 64K (`-nkvo -ctk q4_0 -ctv q4_0`)** | `ARGUS_AUTO=1 + ARGUS_P3_COALESCE=1` vs stock `-nkvo`: **`2.89×` prefill** (`305.73` vs `105.78 tok/s`), **`2.45×` decode** (`20.83` vs `8.50 tok/s`), `65,536/65,536` S1 GPU mirror (`360 MiB`), needle preserved across slot restore | [v1.0 measurements](docs/measurements/v100-2026-11-24/README.md) |
| **Long-Context 64K / 128K Decode (`Qwen3.6-35B-A3B`, `-nkvo`)** | **`6.6×`** at 64K (`12.31` vs `1.86 tok/s`), **`6.0×`** at 128K (`6.18` vs `1.02 tok/s`); `P3` cuts 32K/64K prefill **`1.93× / 1.86×`** | [M1](docs/measurements/v080-m1-2026-09-27/README.md), [P3](docs/measurements/v080-prefill-2026-09-28/README.md) |
| **Exact `K1` / `S1` / `C1` Kernel & E2E Parity** | `K1` matches `float64` within `< 6e-7` across 10 geometries & `{1,2,3,4,8}` threads; `S1`/`C1` (`f16`/`q8_0`/`q4_0`) pass 22-step E2E decode, `seq_rm`, and file-backed slot restore | [`test_native_libargus.py`](tests/test_native_libargus.py) |
| **Empirically Rejected Paths (Kept Off)** | `--moe-cache-mib` on PCIe Gen3 x4: **`5.6×` slower** (`1.70` vs `9.5 tok/s`); `draft-mtp` on 128-expert DDR4 MoE: **`-9.6%..-18.9%` slower** (birthday paradox activates `~29.1` unique experts per 4-token verify batch) | [v1.0 measurements](docs/measurements/v100-2026-11-24/README.md) |

---

## Quick Start

### 1. Build `llama-server` with `libargus`

Apply [`integrations/llama.cpp/argus.patch`](integrations/llama.cpp/argus.patch) onto pinned `llama.cpp` commit `5bacb7c868a2bc98682de15f447fc1ce17c9c49c`:

```bash
git -C /path/to/llama.cpp apply /path/to/ARGUS/integrations/llama.cpp/argus.patch
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=ON -DARGUS_CORE_DIR=/path/to/ARGUS/argus_cache/csrc
cmake --build /path/to/llama.cpp/build-cuda --target llama-server -j"$(nproc)"
```

### 2. Run Gemma 4 26B QAT + KAT-LoRA v1 + Single-Pass VoC (4 GB VRAM)

```bash
ARGUS_AUTO=1 ARGUS_P3_COALESCE=1 ./llama-server \
  -m gemma-4-26B_q4_0-it.gguf \
  --lora gemma4_kat_v1.gguf \
  --mmproj mmproj-gemma-4-26B-BF16.gguf --no-mmproj-offload \
  -c 32768 -ngl 99 -ncmoe 30 -fa on -nkvo -ctk q4_0 -ctv q4_0 \
  -np 1 -t 4 -tb 6 -b 512 -ub 512 --load-mode mmap --no-warmup \
  --embeddings --pooling last --port 8080
```

### 3. Bare Ollama-Style Chat UI & CLI

```bash
# Bare chat UI on http://127.0.0.1:8090 (Auto VoC / K=2 / K=4 / K=8 / Layer Profile + LoRA toggle)
python -m argus_cache.webui.server --upstream http://127.0.0.1:8080/v1 --port 8090

# Or via service controller & terminal chat
./scripts/argus_ctl.sh start
./scripts/argus_ctl.sh status
./scripts/argus_ctl.sh chat --voc
```

---

## Runtime Configuration

| Knob | Values | Effect |
|---|---|---|
| `ARGUS_AUTO` | `1` / `0` | Autonomous mode: enables `K1`, `S1` (`auto` VRAM mirror), `P2`, `P3`, `ARGUS_HETERO_SCHED`, `ARGUS_HETERO_OVERLAP`, and `Dynamic RAM Watchdog`. |
| `ARGUS_P3_COALESCE` | `1` / `0` | Keeps only the cheap `end-4` checkpoint split during prefill (1 P3 pass per request). |
| `ARGUS_DYNAMIC_RAM` / `ARGUS_RAM_RESERVE_MIB` | `1`/`0`, MiB (`3456`) | Elastic host MoE RAM pinning with 512 MiB hysteresis (works under both `MADV_RANDOM` and `MADV_NORMAL`). |
| `ARGUS_HETERO_OVERLAP` | `1` / `0` | Overlaps GPU shared MLP / shared expert with CPU routed MoE (`qwen35moe`, `gemma4`). |
| Request `moe_top_k` | `0..64` | Runtime active MoE expert count per request (`0` = model default). |
| Request `moe_top_k_layers` | `[int, ...]` (≤128) | Per-layer active MoE expert schedule (e.g. hourglass `[4×8, 8×14, 4×8]`). |
| `/embeddings` `preserve_kv` | `true` / `false` | Keeps slot KV + `end-1` SWA checkpoint after embedding probe so matching `K` completions skip double prefill. |

---

## Verification

```bash
# Python runtime, VoC router, bare WebUI & packaging hygiene (37 tests)
.venv/bin/python -m pytest -q --ignore=tests/test_native_libargus.py

# Native C++/CUDA kernels, slot-restore, preserve_kv & /props telemetry (15 tests)
ARGUS_TEST_CUDA=1 \
ARGUS_LLAMA_CPP_DIR="$PWD/scratch/llama.cpp-next" \
ARGUS_LLAMA_BUILD=build-cuda \
ARGUS_TEST_GGUF="$PWD/scratch/models/stories15M.gguf" \
ARGUS_TEST_QUANT_GGUF="$PWD/scratch/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  .venv/bin/python -m pytest -v tests/test_native_libargus.py

# Controlled hardware A/B benchmark on Gemma 4 26B QAT + KAT-v1
.venv/bin/python benchmarks/bench_argus.py
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
