# ARGUS v2.3.0 Controlled Multi-Architecture Measurement Ledger (2026-12-03)

## Hardware & Test Envelope (`[DOĞRULANDI]`)

- **Host CPU:** Intel Core i5-11300H (Tiger Lake-H35, 4 physical P-cores / 8 logical SMT threads, L1d 48 KiB, L2 1280 KiB, L3 8192 KiB, 1 NUMA node, `avx512vnni+avx2`)
- **Host RAM:** 31.1 GiB DDR4 (measured single-stream DDR read probe: `~20.1–20.7 GB/s` cold / `8.3–18.6 GB/s` under heavy active cache pressure)
- **Discrete GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4096 MiB` GDDR6, `~3754 MiB` free after desktop compositor; PCIe endpoint Gen4 x16 clamped by motherboard root port to **Gen3 x4 = `8.0 GT/s × 4`, ~3.2 GB/s** practical unidirectional ceiling)
- **Integrated GPU:** Intel Iris Xe (`0000:00:02.0`, Vulkan/non-CUDA — honestly reported as `cuda_usable=false`, never selected for CUDA)
- **Scope Boundary:** Every number below was measured **only** on this single 4 GiB consumer laptop (`nice -n 5`, equal quality `temperature=0.0, seed=42`, same quant/ctx/kv_type per comparison). Larger GPUs (`>=8 GiB`), ROCm, Vulkan, Metal, UMA, and Multi-GPU systems are **`[TEST EDİLMEDİ]`** — no performance claims are made for them.

---

## 1. Multi-Architecture Throughput & Parity Matrix (`[DOĞRULANDI]`)

| Architecture Class | Model (Size) | Placement & Config | Decode Median | Prefill Median | TTFT / Lat | Peak VRAM | SwapΔ | Greedy Parity | Artifact |
|---|---|---|---:|---:|---:|---:|---:|:---:|---|
| **Embedding** | `nomic-embed-text-v1.5.Q8_0` (139 MiB, `nomic-bert`) | Full-GPU `ngl=13/12`, `--embeddings --pooling mean` | **133.0 req/s** | — | **7.52 ms** (`dim=768`) | 600 MiB | 0.0 MiB | N/A | [`bench_nomic_embed_gpu.json`](bench_nomic_embed_gpu.json) |
| **Embedding (CPU)** | `nomic-embed-text-v1.5.Q8_0` | CPU-only `ngl=0`, `-t 4` (`argus tune`) | 41.12 req/s | — | 24.3 ms | — | 0.0 MiB | N/A | [`tune_nomic_embed.json`](tune_nomic_embed.json) |
| **Pure-Recurrent-Dense** | `rwkv7-1.5B-world-f16-q4_k` (1.25 GiB, `rwkv7`, 24L, 0 KV, 12.38 MiB O(1) state) | Full-GPU `ngl=25/24`, `ctx=16384` | **103.05 tok/s** (IQR `0.34`) | 302.4 tok/s | 14.1 ms | 1606 MiB | 0.0 MiB | **PASS** (+cancel iso PASS) | [`bench_rwkv7_fullgpu.json`](bench_rwkv7_fullgpu.json) |
| **Small Dense** | `qwen2.5-0.5b-instruct-q4_k_m` (0.46 GiB, `qwen2`, 24L) | Full-GPU `ngl=25/24`, `ctx=16384` (`argus tune`) | **239.66 tok/s** | — | — | — | 0.0 MiB | PASS | [`tune_qwen05b_gpu.json`](tune_qwen05b_gpu.json) |
| **Small Dense (CPU)** | `qwen2.5-0.5b-instruct-q4_k_m` | CPU-only `ngl=0`, `-t 4`, `mmap` | **56.82 tok/s** (IQR `0.85`) | **1288.4 tok/s** | **152.9 ms** | 526 MiB | 0.0 MiB | **PASS** | [`bench_qwen05b_cpu_mmap.json`](bench_qwen05b_cpu_mmap.json) |
| **Attn+SWA-Dense + Vision** | `gemma-4-E4B-it-Q4_K_M` (4.64 GiB + 946 MiB `mmproj`, 42L) | ARGUS Safe `ngl=40/42`, `mmap`, `--no-vision` | 33.95 tok/s | 749.7 tok/s | 243.2 ms | 3380 MiB | 88.2 MiB* | **PASS** | [`bench_e4b_ngl40_mmap_novis.json`](bench_e4b_ngl40_mmap_novis.json) |
| **Attn+SWA-Dense + Vision** | `gemma-4-E4B-it-Q4_K_M` (+ 946 MiB `mmproj` on CPU!) | ARGUS Tuned `ngl=42/42`, `mmap`, `--no-mmproj-offload` | **39.95 tok/s** (IQR `0.39`) | **1042.6 tok/s** | **175.5 ms** | 3498 MiB | 0.1 MiB | **PASS** | [`bench_e4b_ngl42_mmap_viscpu.json`](bench_e4b_ngl42_mmap_viscpu.json) |
| **Attn+SWA-Dense (Baseline)** | `gemma-4-E4B-it-Q4_K_M` (no Vision) | Upstream `--fit on --fit-target 512`, `mmap` | 39.91 tok/s (IQR `0.17`) | 1044.5 tok/s | 176.2 ms | 3498 MiB | 0.0 MiB | **PASS** | [`bench_e4b_upstream_fit.json`](bench_e4b_upstream_fit.json) |
| **Hybrid-Recurrent-Dense + Vision** | `tencent_UI-Mate-9B-Q4_K_M` (5.50 GiB + 876 MiB `mmproj`, 32L = 24 DeltaNet + 8 Full Attn, 50.3 MiB state) | ARGUS Safe `ngl=13/32`, `mmap`, `--no-mmproj-offload`, `RS_GPU_OPT=0` | 8.23 tok/s (IQR `0.23`) | **115.4 tok/s** | 1535.9 ms | 3236 MiB | 0.4 MiB | **PASS** | [`bench_uimate_ngl13_mmap_rs0.json`](bench_uimate_ngl13_mmap_rs0.json) |
| **Hybrid-Recurrent-Dense (Baseline)** | `tencent_UI-Mate-9B-Q4_K_M` (no Vision) | Upstream `--fit on --fit-target 512`, `mmap` (`ngl=15/32`) | **8.70 tok/s** (IQR `0.24`) | **117.6 tok/s** | **1503.6 ms** | 3522 MiB | 0.0 MiB | **PASS** | [`bench_uimate_upstream_fit.json`](bench_uimate_upstream_fit.json) |
| **Attn+SWA-MoE + Vision** | `gemma-4-26B_q4_0-it` (13.45 GiB + 1.2 GiB `mmproj` on CPU!) | ARGUS `HeteroMoe`, `ncmoe=30`, `CPU_REPACK(60/90)`, `p3buf=2`, `p3=cal`, `S1`, `ctx=32768` | **20.79 / 33.46 / 45.62 tok/s** (`K=8/4/2`) | 57.4 / 113.0 / 201.1 tok/s | 3287 / 1673 / 943 ms | 2754 MiB | 0.0 MiB | **PASS** | [`bench_moe_gemma4_26b_v230.json`](bench_moe_gemma4_26b_v230.json) |
| **Hybrid-Recurrent-MoE + Vision** | `Qwen3.6-35B-A3B-uncensored-heretic.i1-Q4_K_S` (18.52 GiB + 614 MiB `mmproj` on CPU!) | ARGUS `HeteroMoe`, `ncmoe=40`, `CPU_REPACK(115/120)`, `p3buf=2`, `p3=cal`, `S1`, `ctx=32768` | **25.94 / 38.11 / 48.85 tok/s** (`K=8/4/2`) | 73.4 / 121.1 / 195.7 tok/s | 2490 / 1524 / 964 ms | 2492 MiB | 0.0 MiB | **PASS** | [`bench_moe_qwen36_35b_v230.json`](bench_moe_qwen36_35b_v230.json) |

*\*Cold first-load swap paging of idle desktop pages (`vm.swappiness=60`); subsequent warm runs showed `0.0–0.1 MiB` SwapΔ.*

---

## 2. Controlled GO / NO-GO Decisions & Negative Findings (`[RED/KANITLI]`)

### A. Dense / Hybrid `CPU_REPACK` (`--load-mode none --no-host`) vs `mmap` — **NO-GO for `Safe` Default**

| Model & Placement | `mmap` Decode | `CPU_REPACK` Decode | Δ Decode | `mmap` Prefill | `CPU_REPACK` Prefill | Δ Prefill |
|---|---:|---:|---:|---:|---:|---:|
| `qwen2.5-0.5b` (CPU `ngl=0`) | 56.82 tok/s | 58.15 tok/s | `+2.3%` | **1288.4 tok/s** | 820.3 tok/s | **`-36.3%`** |
| `gemma-4-E4B` (`ngl=40/42`) | 33.95 tok/s | 34.29 tok/s | `+1.0%` | **749.7 tok/s** | 486.1 tok/s | **`-35.2%`** |
| `gemma-4-E4B` (`ngl=42/42`) | **39.95 tok/s** | 39.86 tok/s | `-0.2%` | **1042.6 tok/s** | 843.4 tok/s | **`-19.1%`** |
| `gemma-4-E4B` (CPU `ngl=0`) | 8.14 tok/s | 8.51 tok/s | `+4.5%` | **171.5 tok/s** | 68.3 tok/s | **`-60.2%`** |
| `tencent_UI-Mate-9B` (`ngl=13/32`) | 8.28 tok/s | 8.29 tok/s | `+0.1%` | **103.8 tok/s** | 46.8 tok/s | **`-54.9%`** |
| `tencent_UI-Mate-9B` (`ngl=15/32` vs `--fit`) | **8.70 tok/s** | 8.64 tok/s | `-0.7%` | **117.6 tok/s** | 47.9 tok/s | **`-59.3%`** |

- **Root Cause:** Without `P3` DMA weight streaming (which is MoE-only), `--load-mode none --no-host` (`CPU_REPACK`) prevents `llama.cpp` from offloading batched host MatMul ops to CUDA during prompt prefill, cutting prefill throughput by **`-19%` to `-60%`** (doubling TTFT) in exchange for `<= +4.5%` decode change.
- **Decision:** Keep `allow_dense_repack_in_safe = false` (`mmap` default for all Dense / Hybrid-Dense / Pure-SSM models) AND added a `>= 0.85×` prefill regression guard in `argus tune` so calibration never trades a prefill catastrophe for a minor decode bump.

### B. Physical P-Cores (`-t 4`) vs SMT (`-t 8`) — **CONFIRMED GO**
- `qwen2.5-0.5b` (CPU): `62.79` vs `42.57 tok/s` (**`+47.5%`**)
- `rwkv7-1.5B` (CPU): `19.81` vs `2.80 tok/s` (**`7.1×`**)
- `gemma-4-E4B` (Partial-GPU): `29.79` vs `26.80 tok/s` (**`+11.2%`**)
- `tencent_UI-Mate-9B` (Partial-GPU): `8.52` vs `5.91 tok/s` (**`+44.2%`**)

### C. `ARGUS_RS_GPU_OPT=1` on Partial-GPU Hybrid-Recurrent (`UI-Mate-9B`, `ngl=13/32`) — **NEUTRAL / SLIGHT PREFILL REGRESSION**
- `RS_GPU_OPT=1`: `8.28 tok/s` decode, `103.8 tok/s` prefill (`TTFT=1716 ms`).
- `RS_GPU_OPT=0`: `8.23 tok/s` decode (`-0.6%`, noise), `115.4 tok/s` prefill (`TTFT=1536 ms`, `+11.2%` faster prefill).
- **Decision:** Keep `RS_GPU_OPT` disabled (`None`/`0`) on Partial-GPU Hybrid-Dense models where most recurrent layers execute on CPU.

---

## 3. MoE Zero-Regression, Vision Protection, Shutdown & Level-2 Profiler Gates (`[DOĞRULANDI]`)

- **MoE Zero-Regression (`v2.3.0` + `mmproj` CPU fallback vs `v2.2.1`):**
  - Gemma 4 26B `Q4_0`: `20.79 / 33.46 / 45.62 tok/s` vs `v2.2.1` `20.92 / 32.91 / 44.85 tok/s` (`-0.6% / +1.7% / +1.7%`) while loading 1.2 GiB `mmproj` on CPU with `p3buf=2` and `CPU_REPACK` intact (`2754 MiB` peak VRAM).
  - Qwen 3.6 35B `Q4_K_S`: `25.94 / 38.11 / 48.85 tok/s` vs `v2.2.1` `25.34 / 38.03 / 47.36 tok/s` (`+2.4% / +0.2% / +3.1%`) while loading 614 MiB `mmproj` on CPU with `p3buf=2` and `CPU_REPACK` intact (`2492 MiB` peak VRAM).
- **Native Shutdown Fix (`ggml_kv_tiers.cpp` + `supervisor.rs` + `KillMode=mixed`):**
  - Direct `SIGTERM` (Qwen 3.6 35B): `>25,423 ms` (hung + GDB backtrace) → **`793 ms` (`1,624 ms` with `mmproj`; `1,398 ms` Gemma 4 26B with `mmproj`)**.
  - `systemctl --user stop argusd.service`: `13,448 ms` + `systemd-coredump` → **`1,934 ms` (0 coredumps, 0 CUDA errors)**.
- **Level-2 Dense CPU MatMul Profiler (`ARGUS_DECODE_PROFILE=2` on `qwen2.5-0.5b` CPU):**
  - Verified live via `GET /props["argus"]["profile"]`: `decode_tokens=23`, `decode_wall_ms=15.457`, `cpu_split_ms=15.345`, `cpu_mm_compute_ms=13.138` (`85.0%`), `cpu_mm_calls_per_tok=169.0`.
- **Safety Gates:**
  - Non-MoE HTTP 400 (`unsupported_for_model_architecture`): verified in `openai_gateway_integration.rs` (400 on `moe_top_k`, `moe_top_k_layers`, MoE-only `argus_routing`).
  - Corrupt `calibration_store.json`: verified quarantined to `.corrupt.<ts>` + clean `Safe` fallback.
  - Unknown GGUF architecture (`exotic_future_arch_2027`): verified `DetectionConfidence::UnknownUpstream` → `UnknownUpstreamFit` (`--fit on --fit-target`).
  - Pure SSM mid-stream cancel isolation (`rwkv7-1.5B`): pre-cancel == post-cancel deterministic greedy output (`PASS`).
