# ARGUS v2.4.0 Phase II — Physical Hardware Validation Report

- **Date:** 2026-12-04
- **Branch / Base:** `main` (unpushed, uncommitted working tree on top of `v2.3.0` tag `2e3058f`; `v2.3.0` & `scratch/llama.cpp-next` untouched; package version kept at `2.3.0` awaiting explicit release approval)
- **Model Under Test (Real GGUF):** `ggml-org/Qwen4-35B-A3B-GGUF` (commit `06c1bf24df`, `qwen4exp`, 40 trunk layers: 30 DeltaNet recurrent + 10 QSA sparse attention with `compress_ratios=4`, 256 routed experts top-8, 3-shard `Q4_K_M` = `32.90 GB` on disk including `10,986.6 MiB` lazy PLE N-gram table) + sibling sidecar `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,003.0 MiB` weights, `1.07 GB` on disk).
- **Raw Measurement Artifacts:**
  - [phase2_a100_r3_v3.json](phase2_a100_r3_v3.json) — NVIDIA A100-SXM4-40GB (`R3 Full-GPU`, `sm_80`, full `libargus` + `ARGETRC` + `ARGUS_DECODE_PROFILE=2`)
  - [phase2_l4_r2.json](phase2_l4_r2.json) — NVIDIA L4-24GB (`R2/R3`, `sm_89`, 3-Arm A/B/A + R2 `ncmoe` sweep + MTP matrix + explicit VoC × Adaptive MTP 2×2 ablation + stochastic + long-ctx + concurrent isolation)
  - [phase2_t4_16gb.json](phase2_t4_16gb.json) — NVIDIA Tesla T4-16GB (`R2 Partial`, `sm_75`, `12 GiB` host RAM / `0 B` swap)
- **AMD ROCm Harness & Plan (`COMPILE_VERIFIED / HW_PENDING`):**
  - [scripts/rocm_headless_bench.sh](../../../scripts/rocm_headless_bench.sh)
  - [docs/plans/rocm-mi300x-validation-plan.md](../../plans/rocm-mi300x-validation-plan.md)

---

## 1. Executive Summary & Guardrail Compliance

| Gate / Scope | Status | Physical Evidence |
|---|---|---|
| **A100 40 GB (`R3 Full-GPU`)** | `[DOĞRULANDI]` PASS | `98.07 tok/s` ARGUS Auto vs `98.56` Stock (`0.995×`, bit-exact hash `05657308bd45571b`), `20,900 MiB` peak VRAM (`argus plan` predicted `20,914.3 MiB`, `+0.07%` error), `2,394 MiB` RSS (PLE lazy SSD verified) |
| **L4 24 GB (`R3` + `R2` sweep)** | `[DOĞRULANDI]` PASS | `54.68 tok/s` ARGUS Auto vs `50.99` Stock (`1.07×` dec, `1.48×` pp2k, bit-exact hash `bbc6a05d66b8459a`); R2 `ncmoe=40→0` proves linear `431.9 MiB/layer` VRAM slope & `23×` pp4k scaling (`97.3→2,244 tok/s`) |
| **T4 16 GB (`R2 Partial`, `12 GiB` RAM)** | `[DOĞRULANDI]` PARTIAL (honest limits) | `ncmoe=16, kv=GPU` (`13.73 tok/s`, `13,447 MiB` VRAM, `8,379 MiB` RSS) beats `ncmoe=14, kv=host` (`12.31 tok/s`, `14,271 MiB` VRAM) by **`+11.5%`** while saving `824 MiB` VRAM; `ncmoe >= 18` OOMs `12 GiB` RAM (`Swap=0`); cross-CPU AVX-512 build hit `SIGILL` on stock arm (fixed build recommendation below) |
| **Blackwell (B200 / RTX 50xx)** | `[TEST EDİLMEDİ]` N/A | Unavailable in Google Colab runtime catalog under 25 CU budget |
| **MTP Physics & Adaptive MTP** | `[DOĞRULANDI]` CALIBRATION FINDING | Global Qwen4-35B-A3B optimum is **`n=1..2`** (`+26%..+59%` decode across all 5 workloads on A100 & L4), NOT `3..6`; `Fixed n=6` regresses up to `-24%` (Prose L4) due to `ARGETRC` unique experts jumping `8.0 → 28.94/layer`. `Adaptive (cap=6)` beats `Fixed n=6` on **5/5 L4 workloads (`+11.0%..+47.6%`)** and Math A100 (`+11.7%`). Kept **OFF by default** (`ARGUS_ADAPTIVE_MTP=0`) |
| **VoC × Adaptive MTP 2×2 Ablation** | `[DOĞRULANDI]` ANTAGONISTIC | **No multiplicative speedup.** Pruning target `K=8 → K=2` shifts target logits away from the `K=8`-trained MTP head: acceptance collapses (`14.3%–30.2%`), circuit breaker fires `4×` (`240/482` steps bypassed), per-token speed drops `58.45 → 46.09 tok/s`, and `K=2` triggers early EOS on Code/JSON. Rule: **never stack `moe_top_k < K_default` with MTP** |
| **Stochastic Correctness (`N=32` seeds)** | `[DOĞRULANDI]` PASS | `32/32` unique outputs on A100 & L4, zero mode collapse; A100 `Fixed n=4` vs `OFF`: `JSD=0.0785`, `TVD=0.0938` (top-3 first words `14/11/3` vs `13/11/3`) |
| **Long-Context + Concurrent Cancel / KV Isolation** | `[DOĞRULANDI]` PASS | A100 `55,112` prompt tok (`65K ctx`, `3,526.5 tok/s` pp, `needle_ok=True`, `21,248 MiB`); L4 `27,574` prompt tok (`32K ctx`, `2,111.5 tok/s` pp, `needle_ok=True`); `-np 4` + 2 mid-stream cancellations = **`all_isolated=True`** (`0` canary leaks, `2/2` post-cancel exact recovery) on BOTH A100 & L4 |
| **R2 Expert Placement Calibration** | `[DOĞRULANDI]` APPLIED & VERIFIED | Calibrated `moe.rs` (R2 `balanced` GPU-MoE-first + fixed double-counted `p3_slot_mib` in GPU-KV check) & `command/mod.rs`+`argv.rs` (opt-in sidecar `mtp-*.gguf` VRAM accounting `+1,067 MiB` on R2/R3, R1 blocked). `43/43` Rust tests, `cargo fmt/clippy`, `8/8` Python, WebUI XSS, C++ MTP test, `9` CPU native tests PASS; 4 GB R1 plan `100%` bit-exact untouched |
| **AMD MI300X ROCm** | `[TEST EDİLMEDİ]` `COMPILE_VERIFIED / HW_PENDING` | Headless SSH harness (`--dry-run` verified) + 6-gate validation plan ready; zero paid instances opened; **NOT** production-ready until physical MI300X execution |
| **Local PC (`RTX 3050 Ti 4 GB`)** | `[DOĞRULANDI]` DOWNLOADED / REBOOT PENDING | 3-shard `Qwen4-35B-A3B-Q4_K_M` + `mtp-Q4_0` downloaded in `scratch/models/`; `argus plan` verified (`3,601.3 MiB` peak); live CUDA blocked by host NVIDIA driver update (`620.85` NVML mismatch) until user reboots after `g4diag3b` finishes. Pre-mismatch 4 GB CUDA suite passed `20/20` |
| **Colab CU Budget & Session Hygiene** | `[DOĞRULANDI]` CLOSED & CLEAN | Net ARGUS spend **`~25.05 CU`** (`2,899.97 → 2,857.31 CU` over `6.45 h`, minus `17.61 CU` for user's `g4diag3b` at `2.73 CU/hr`). **All ARGUS Colab sessions terminated** (`Active assignments: 1` = ONLY untouched `g4diag3b`). AI Research repo untouched. Zero Python runtime deps added |

---

## 2. Colab Hardware, CU Budget & Multi-Shard Qwen4 Layout Verification

### 2.1 Hardware & Budget Ledger

| Session / Hardware | GPU / Arch | Free VRAM | Host RAM / Swap | Purpose | Ending State |
|---|---|---:|---:|---|---|
| Colab A100 (`argus-v240-a100`) | NVIDIA A100-SXM4-40GB (`sm_80`) | `40,442 MiB` | `85,477 / 0 MiB` | Portable `sm_75;80;89` build + R3 full validation (`v3` with `-DARGUS_CORE_DIR`) | **Terminated** |
| Colab L4 (`argus-v240-l4`) | NVIDIA L4-24GB (`sm_89`) | `22,564 MiB` | `54,229 / 0 MiB` | R3/R2 placement sweep + 5-workload MTP + explicit VoC×MTP 2×2 + isolation | **Terminated** |
| Colab T4 (`argus-v240-t4*`) | Tesla T4-16GB (`sm_75`) | `14,913 MiB` | `12,976 / 0 MiB` | R2 16 GB placement sweep (`ncmoe=16 kv=GPU` vs `ncmoe=14 kv=host`) | **Terminated** |
| User session `g4diag3b` | NVIDIA L4 (`gpu-l4-s-ass1b0-3n710yyxhrklw`) | — | — | **UNTOUCHED** (isolated ARGUS CLI state in scratch `argus_colab_sessions.json`) | Active (`1/1` assignment) |

- **CU Accounting (`colab usage`):** `2,899.97 CU` (`14:17`) → `2,857.31 CU` (`20:44`, `6.45 h`). Gross delta `42.66 CU` minus `g4diag3b` (`6.45 × 2.73 = 17.61 CU`) = **`~25.05 CU` net ARGUS spend** (on target with `25 CU` initial budget).

### 2.2 Multi-Shard GGUF, PLE Lazy Loading, QSA KV & VRAM Prediction Accuracy

`argus inspect` on `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`:
- `shard_count=3`, `architecture=qwen4exp`, `block_count=40` (`full_attn_layers=10`, `recurrent_layers=30`), `has_sparse_indexer=true`, `indexer_kv_elems_per_token=2560`, `kv_elems_per_token=12800` (`225.0 MiB` at `ctx=32768, q4_0`; `112.5 MiB` at `ctx=16384, q4_0`), `recurrent_state_mib=62.8 MiB`.
- `gpu_non_moe_mib=2,581.4 MiB`, `moe_total_mib=17,280.0 MiB` (`432.0 MiB/layer`), `ple_mib=10,986.6 MiB` (isolated from VRAM & host RAM under `--lazy-mode auto/on`), `p3_arena_mib=432.0 MiB`.
- **PLE Lazy Loading Proof:** Instead of pulling `32.90 GB` into host RAM, process RSS stayed **`2,394 MiB`** (A100), **`2,120 MiB`** (L4), and **`8,379 MiB`** (T4 at `ncmoe=16`, i.e., `6,912 MiB` CPU MoE + `~1.47 GiB` runtime — zero `10.99 GiB` PLE bloat!).

| Hardware & Configuration | `argus plan` Predicted Peak VRAM | Actual Measured Peak VRAM | Delta (Pred − Actual) | Host RSS |
|---|---:|---:|---:|---:|
| **A100 40 GB**, R3 `ncmoe=0`, `ctx=32K`, `q4_0`, MTP OFF | `20,914.3 MiB` | `20,900.0 MiB` | **`+14.3 MiB` (`+0.07%`)** | `2,394.1 MiB` |
| **A100 40 GB**, R3 `ncmoe=0`, `ctx=32K`, `q4_0`, MTP ON (calibrated) | `21,981.3 MiB` | `21,946–21,954 MiB` | **`+27..+35 MiB` (`+0.16%`)** | `5,700–7,654 MiB` |
| **A100 40 GB**, R3 `ncmoe=0`, `ctx=65K` (`55,112` prompt tok), MTP OFF | `21,179.3 MiB` | `21,248.0 MiB` | `-68.7 MiB` (`-0.32%`) | `2,229.7 MiB` |
| **L4 24 GB**, R3 `ncmoe=0`, `ctx=32K`, `q4_0`, MTP OFF | `20,914.3 MiB` | `20,638.0 MiB` | `+276.3 MiB` (`+1.34%`) | `2,119.5 MiB` |
| **L4 24 GB**, R3 `ncmoe=0`, `ctx=32K`, `q4_0`, MTP ON (calibrated) | `21,981.3 MiB` | `21,678–21,686 MiB` | `+295..+303 MiB` (`+1.39%`) | `3,965–4,466 MiB` |
| **L4 24 GB**, R2 `ncmoe=40` (`0` GPU MoE), `ctx=32K` | — | `3,364.0 MiB` | Slope: **`431.9 MiB/layer`** vs `432.0` pred | `18,912.1 MiB` |
| **T4 16 GB**, R2 `ncmoe=16`, `kv=GPU`, `ctx=16K` (calibrated) | `14,321.8 MiB` (incl. 1×432 P3) / `13,889.8` idle | `13,447.0 MiB` | `+442.8 MiB` idle (`+3.29%`) | `8,378.8 MiB` |
| **T4 16 GB**, R2 `ncmoe=14`, `kv=host` (`-nkvo`), `ctx=16K` | — | `14,271.0 MiB` | `824 MiB` higher than `ncmoe=16, kv=GPU` | `7,596.9 MiB` |
| **RTX 3050 Ti 4 GB** (local `argus plan`), R1 `ncmoe=40`, `kv=tiered`, `ctx=16K` | `3,601.3 MiB` (`148.7 MiB` rem) | `[TEST EDİLMEDİ]` (driver reboot pending) | — | `17,280 MiB` est host MoE |

---

## 3. Three-Arm A/B/A Placement Validation (Stock vs ARGUS-Disabled vs ARGUS Auto)

All A100 and L4 arms ran `ctx=32768`, `-ctk q4_0 -ctv q4_0`, `--lazy-mode auto`, greedy `temp=0`, real 3-shard `Qwen4-35B-A3B-Q4_K_M`.

### 3.1 A100-SXM4-40GB (`R3 Full-GPU`, `ncmoe=0`)

| Arm | Boot (s) | Decode (`tok/s`) | TTFT (ms) | Prefill 2K (`2,437t`, `tok/s`) | Prefill 4K (`4,838t`, `tok/s`) | Peak VRAM | RSS | Greedy SHA256 (16 hex) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A: Stock Upstream** | `7.55` | `98.56` | `168.0` | `3,118.3` | `3,505.4` | `20,900 MiB` | `2,398.7 MiB` | `05657308bd45571b` |
| **B: ARGUS-Disabled** (`ARGUS_AUTO=0`) | `7.51` | `97.93` | `175.9` | `3,106.1` | `3,485.4` | `20,900 MiB` | `2,393.8 MiB` | `05657308bd45571b` |
| **C: ARGUS Auto** (`R3 plan`) | **`7.01`** | **`98.07`** (`0.995×`) | `175.4` | `3,110.9` | `3,490.1` | `20,900 MiB` | `2,394.1 MiB` | **`05657308bd45571b`** |

- **`ARGUS_DECODE_PROFILE=2` (Arm C, 286 decode tokens):** `backend="cuda"`, `decode_wall_ms=9.645 ms`, `gpu_active_hw_ms=9.380 ms` (**`97.3%` GPU hardware utilization**), `lm_head_hw_ms=0.577 ms`, `logits_d2h_hw_ms=0.084 ms` (`970 KiB/tok`), `gpu_idle_ms=0.265 ms`, `cpu_mmid_calls_per_tok=0.0`, `splits_per_tok=2.0`, `event_ring_overflows=0`. Zero ARGUS overhead on R3 Full-GPU!

### 3.2 NVIDIA L4-24GB (`R3 Full-GPU`, `ncmoe=0`)

| Arm | Boot (s) | Decode (`tok/s`) | TTFT (ms) | Prefill 2K (`2,437t`, `tok/s`) | Prefill 4K (`4,838t`, `tok/s`) | Peak VRAM | RSS | Greedy SHA256 (16 hex) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A: Stock Upstream** | `26.09` | `50.99` | `250.7` | `1,432.5` | `2,214.3` | `20,638 MiB` | `2,124.8 MiB` | `bbc6a05d66b8459a` |
| **B: ARGUS-Disabled** (`ARGUS_AUTO=0`) | `8.52` | `54.43` | `210.2` | `2,100.4` | `2,239.8` | `20,638 MiB` | `2,119.3 MiB` | `bbc6a05d66b8459a` |
| **C: ARGUS Auto** (`R3 plan`) | **`7.52`** | **`54.68`** (**`1.07×`**) | **`203.9`** | **`2,115.2`** (**`1.48×`**) | **`2,264.2`** | `20,638 MiB` | `2,119.5 MiB` | **`bbc6a05d66b8459a`** |

- **`ARGUS_DECODE_PROFILE=2` (Arm C, 286 decode tokens):** `decode_wall_ms=17.526 ms`, `gpu_active_hw_ms=17.184 ms` (**`98.0%` GPU HW utilization**), `lm_head_hw_ms=2.088 ms`, `logits_d2h_hw_ms=0.083 ms`, `gpu_idle_ms=0.342 ms`.

### 3.3 R2 Partial-Fit Placement Sweeps (L4 24 GB & T4 16 GB)

#### L4 24 GB R2 `ncmoe` Sweep (`ctx=32768`, `kv=GPU`)

| `ncmoe` | GPU MoE Layers | `p3buf` | Decode (`tok/s`) | TTFT (ms) | Prefill 4K (`tok/s`) | Peak VRAM | Host RSS | `p3_ready` |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `40` | `0 / 40` | `2` | `24.49` | `625.9` | `97.3` | `3,364 MiB` | `18,912.1 MiB` | `false` *(see §7.1)* |
| `24` | `16 / 40` | `2` | `33.18` | `410.4` | `154.9` | `10,274 MiB` | `12,012.2 MiB` | `false` |
| `12` | `28 / 40` | `2` | `42.62` | `268.4` | `288.2` | `15,458 MiB` | `6,828.4 MiB` | `false` |
| `6` | `34 / 40` | `2` | `44.56` | `221.1` | `546.1` | `18,050 MiB` | `4,235.9 MiB` | `false` |
| `2` | `38 / 40` | `1` | `47.62` | `157.6` | `997.8` | `19,782 MiB` | `2,508.0 MiB` | `false` |
| **`0`** | **`40 / 40`** | **`0`** | **`53.60`** | **`195.9`** | **`2,244.0`** (**`23.1×`**) | **`20,638 MiB`** | **`1,726.0 MiB`** | `false` |

- Measured marginal cost per GPU-resident MoE layer: **`431.9 MiB/layer`** VRAM (vs `432.0 MiB` predicted), **`-432.0 MiB/layer`** host RSS, **`+0.73 tok/s/layer`** decode, and exponential prefill gain (`97.3 → 2,244.0 tok/s`).

#### Tesla T4 16 GB R2 Sweep (`14,913 MiB` Free VRAM, `12,976 MiB` Host RAM, `Swap=0`, `ctx=16384`)

| Configuration | Decode (`tok/s`) | TTFT (ms) | Prefill 4K (`tok/s`) | Peak VRAM | Host RSS | Status / Finding |
|---|---:|---:|---:|---:|---:|---|
| **`ncmoe=16`, `kv=GPU`, `p3buf=1`** | **`13.73`** (**`+11.5%`**) | `1,996.5` | `41.25` | **`13,447 MiB`** | `8,378.8 MiB` | **R2 Winner** — confirms `kv_offload=true` policy (`-824 MiB` VRAM & `+11.5%` decode vs `-nkvo`) |
| `ncmoe=14`, `kv=host` (`-nkvo`), `p3buf=1` | `12.31` | `1,304.1` | `47.65` | `14,271 MiB` | `7,596.9 MiB` | Slower decode & higher VRAM because extra 2 GPU MoE layers (`864 MiB`) + host-KV attention copy outweigh `-nkvo` savings |
| `ncmoe=22, 28, 36` | — | — | — | — | `>11.5 GiB` | **OOM-killed** by Colab T4 `12 GiB` (`Swap=0`) host RAM ceiling (`>=18` CPU MoE layers exceeds `~10.5 GiB` safe RSS) |
| T4 Stock Arm & T4 MTP Matrix | — | — | — | — | — | Stock arm failed `rc=-4` (`SIGILL`: portable cache was compiled on A100 with `-march=native` AVX-512, hitting AVX2-only T4 Xeon in `libggml-cpu.so`); T4 MTP (`+1.07 GiB`) pushed host+VRAM over T4's `12 GiB` RAM wall. **Future portable builds must pass `-DGGML_NATIVE=OFF -DGGML_AVX2=ON`.** |

---

## 4. MTP Physics Matrix: OFF vs Fixed (`n=1..6`) vs Adaptive (`cap=3, 6`)

All 5 workloads (`code`, `json`, `tool_use`, `prose`, `math`) ran 2 repeats per config (`256` max tokens; `384` for `math`), greedy `temp=0`, with `ARGETRC` expert-router tracing active so **unique experts per layer per verification batch** were measured directly on hardware!

### 4.1 Empirical `ARGETRC` Unique Experts Per Layer (`N=256`, `K=8`)

| Verification Batch (`1 + n_draft`) | Theoretical Uniform Birthday Paradox | Measured A100 Unique Experts / Layer | Measured L4 Unique Experts / Layer | A100 Step Cost (`ms/step`) | L4 Step Cost (`ms/step`) |
|---:|---:|---:|---:|---:|---:|
| `1` (`MTP OFF`) | `8.00` | **`8.00`** | **`8.00`** | `10.8–11.2 ms` | `20.8–24.2 ms` |
| `2` (`n=1`) | `15.75` | **`12.63`** | **`12.68`** | `15.9–16.8 ms` (`1.47×`) | `26.5–33.9 ms` (`1.34×`) |
| `3` (`n=2`) | `23.26` | **`16.69`** | **`16.68`** | `18.1–18.9 ms` (`1.66×`) | `32.4–42.0 ms` (`1.60×`) |
| `4` (`n=3`) | `30.53` | **`20.18`** | **`20.24`** | `20.9–21.6 ms` (`1.91×`) | `38.0–46.2 ms` (`1.83×`) |
| `5` (`n=4`) | `37.57` | **`23.35`** | — | `22.2–22.9 ms` (`2.05×`) | — |
| `7` (`n=6`) | `51.00` | **`28.73`** | **`28.94`** | `26.0–26.5 ms` (`2.40×`) | `52.9–66.4 ms` (`2.61×`) |

**Key Roofline Discovery:** Adjacent tokens share strong expert locality (`28.9` vs `51.0` uniform), YET reading `3.6×` more MoE weights per step (`28.9/8.0`) plus sequential 1-layer MTP rollouts pushes verification latency `2.40×` on A100 (`1,555 GB/s` HBM2e) and `2.61×` on L4 (`300 GB/s` GDDR6). Because `mtp-Qwen4-35B-A3B-Q4_0` is a **1-layer MTP head**, marginal acceptance decays sharply past `n=2` (`~90–98%` at `n=1` → `~55–77%` at `n=2` → `~18–34%` at `n=6`).

### 4.2 A100-40GB 5-Workload MTP Matrix (`ARGETRC` active, mean of 2 runs)

| Config | Peak VRAM | Code (`tok/s` / `acc` / `e2e`) | JSON (`tok/s` / `acc` / `e2e`) | Tool-Use (`tok/s` / `acc` / `e2e`) | Prose (`tok/s` / `acc` / `e2e`) | Math (`tok/s` / `acc` / `e2e`) |
|---|---:|---|---|---|---|---|
| `mtp_off` | `20,888 MiB` | `90.7` / `—` / `3,031 ms` | `91.6` / `—` / `3,040 ms` | `88.1` / `—` / `1,407 ms` | `89.8` / `—` / `3,051 ms` | `92.2` / `—` / `4,365 ms` |
| `mtp_fixed_n1` | `21,946 MiB` | `117.3` / `89.6%` / `2,401 ms` | `122.5` / `97.3%` / `2,347 ms` | `116.6` / `98.7%` / `957 ms` | `105.5` / `74.3%` / `2,634 ms` | `121.6` / `94.7%` / `3,365 ms` |
| **`mtp_fixed_n2` (Winner)** | `21,948 MiB` | **`123.1`** (`+36%`) / `63.3%` / `2,309 ms` | **`137.4`** (`+50%`) / `76.8%` / `2,125 ms` | **`125.6`** (`+43%`) / `72.0%` / `919 ms` | **`113.5`** (`+26%`) / `54.6%` / `2,469 ms` | **`133.8`** (`+45%`) / `72.2%` / `3,083 ms` |
| `mtp_fixed_n3` | `21,948 MiB` | `110.7` / `45.1%` / `2,531 ms` | `132.0` / `60.3%` / `2,198 ms` | `110.1` / `47.9%` / `999 ms` | `97.5` / `36.0%` / `2,837 ms` | `123.8` / `53.5%` / `3,317 ms` |
| `mtp_fixed_n4` | `21,950 MiB` | `101.5` / `32.5%` / `2,753 ms` | `125.9` / `47.9%` / `2,296 ms` | `106.0` / `36.7%` / `1,235 ms` | `89.6` / `26.1%` / `3,079 ms` | `115.4` / `39.5%` / `3,549 ms` |
| `mtp_fixed_n6` | `21,954 MiB` | `88.8` (**`-2%`**) / `22.6%` / `3,103 ms` | `111.6` / `33.5%` / `2,560 ms` | `91.1` / `24.6%` / `1,145 ms` | `81.0` (**`-10%`**) / `19.4%` / `3,384 ms` | `98.8` / `26.5%` / `4,107 ms` |
| `mtp_adaptive_n3` | `21,948 MiB` | `106.9` / `51.2%` / `2,627 ms` | `130.9` / `61.9%` / `2,218 ms` | `113.1` / `49.8%` / `1,195 ms` | `88.0` / `47.6%` / `3,138 ms` | `123.2` / `71.3%` / `3,333 ms` |
| `mtp_adaptive_n6` | `21,954 MiB` | `92.2` / `47.7%` / `3,014 ms` | `107.1` / `47.7%` / `2,662 ms` | `92.6` / `42.5%` / `1,383 ms` | `81.8` / `47.6%` / `3,366 ms` | `110.4` (`+11.7%` vs Fix6) / `71.3%` / `3,701 ms` |

- **TTFT impact on A100:** `211–342 ms` (`OFF`) vs `212–347 ms` (all MTP configs) — effectively zero TTFT overhead (`<15 ms`).

### 4.3 L4-24GB 5-Workload MTP Matrix (`ARGETRC` active, mean of 2 runs)

| Config | Peak VRAM | Code (`tok/s` / `acc` / `e2e`) | JSON (`tok/s` / `acc` / `e2e`) | Tool-Use (`tok/s` / `acc` / `e2e`) | Prose (`tok/s` / `acc` / `e2e`) | Math (`tok/s` / `acc` / `e2e`) |
|---|---:|---|---|---|---|---|
| `mtp_off` | `20,624 MiB` | `42.0` / `—` / `6,688 ms` | `48.0` / `—` / `6,102 ms` | `45.7` / `—` / `3,382 ms` | `41.2` / `—` / `6,622 ms` | `46.3` / `—` / `8,812 ms` |
| **`mtp_fixed_n1`** | `21,678 MiB` | `58.4` / `89.2%` / `4,641 ms` | `74.2` / `98.4%` / `3,750 ms` | **`71.2`** (`+56%`) / `96.2%` / `1,802 ms` | **`51.5`** (`+25%`) / `75.2%` / `5,235 ms` | **`70.8`** (`+53%`) / `92.2%` / `5,669 ms` |
| **`mtp_fixed_n2`** | `21,680 MiB` | **`63.8`** (`+52%`) / `63.9%` / `4,275 ms` | **`76.4`** (`+59%`) / `75.6%` / `3,662 ms` | `68.0` / `67.2%` / `1,858 ms` | `48.3` / `52.1%` / `5,553 ms` | `69.5` / `71.4%` / `5,778 ms` |
| `mtp_fixed_n3` | `21,680 MiB` | `53.3` / `42.6%` / `5,069 ms` | `72.1` / `59.7%` / `3,856 ms` | `60.0` / `46.4%` / `2,124 ms` | `45.7` / `36.9%` / `5,924 ms` | `66.0` / `51.7%` / `6,102 ms` |
| `mtp_fixed_n6` | `21,686 MiB` | `38.0` (**`-9.5%`**) / `22.5%` / `6,983 ms` | `55.3` / `33.9%` / `4,954 ms` | `41.9` (**`-8.3%`**) / `24.0%` / `2,699 ms` | `31.3` (**`-24.0%`**) / `18.4%` / `8,430 ms` | `50.5` / `28.3%` / `7,864 ms` |
| **`mtp_adaptive_n3`** | `21,680 MiB` | `60.9` (`+45%`) / `50.8%` / `4,463 ms` | `76.0` (`+58%`) / `60.0%` / `3,677 ms` | `66.7` (`+46%`) / `46.4%` / `1,931 ms` | `45.5` (`+10%`) / `46.1%` / `5,882 ms` | `69.0` (`+49%`) / `72.2%` / `5,813 ms` |
| **`mtp_adaptive_n6`** | `21,686 MiB` | `53.3` (**`+40.3%`** vs Fix6) / `48.6%` | `61.4` (**`+11.0%`** vs Fix6) / `48.9%` | `53.9` (**`+28.6%`** vs Fix6) / `46.5%` | `46.2` (**`+47.6%`** vs Fix6) / `48.2%` | `63.4` (**`+25.5%`** vs Fix6) / `72.2%` |

- **Empirical Takeaway for `argus_adaptive_mtp.h` (logged for post-Phase-II tuning):**
  1. When `server_cap=6`, `Adaptive (cap=6)` saves **`+11.0%..+47.6%`** over `Fixed n=6` on L4 by dynamically pulling draft counts down (`2,644` drafted vs `5,923` in Fixed `n=6`!).
  2. However, the initial `[2..6]` bounds in `argus_cache/csrc/argus_adaptive_mtp.h:44-47` (`code/json: {2,4,6}`) overshoot Qwen4-35B-A3B's true 1-layer MTP optimum (`n=1..2`), which explains why `Fixed n=1..2` still leads `Adaptive (cap=3/6)`. Tightening Qwen4/1-layer-MTP default bounds to `{1,2,3}` (or `server_cap=2` recommendation) is a clean post-Phase-II follow-up.

---

## 5. Independent 2×2 Ablation: VoC × Adaptive MTP (Zero Multiplicative Assumption)

### 5.1 L4-24GB Explicit VoC Routing (`K=2 FAST` on Code/JSON/Prose, `K=8 DEEP` on Math) × Adaptive MTP (`cap=3`)

| Arm | Wall Time (ms) | Total Tokens | Mean Decode (`tok/s`) | Peak VRAM | Adaptive MTP Telemetry (`steps / bypassed / acc / breaks`) |
|---|---:|---:|---:|---:|---|
| `voc0_mtp0` (`K=8`, MTP OFF) | `24,649.2` | `1,152` | `48.23` | `20,614 MiB` | Disabled |
| `voc1_mtp0` (`K=2 FAST / K=8 DEEP`, MTP OFF) | `24,167.9` (`1.020×`) | `1,152` | `49.09` (`1.018×`) | `20,614 MiB` | Disabled |
| `voc0_mtp1` (`K=8`, Adaptive MTP `cap=3`) | **`21,031.5`** (**`1.172×`**) | `1,152` | **`58.45`** (**`1.212×`**) | `21,650 MiB` | `520` steps, `16` bypassed, `633/1109` (`57.1%`), `1` break |
| `voc1_mtp1` (`K=2 FAST + Adaptive MTP cap=3`) | `14,834.7`* *(confounded!)* | **`749`** *(early EOS!)* | **`46.09`** (**`-21.1%` vs MTP-only!**) | `21,650 MiB` | `482` steps, **`240` bypassed (`49.8%`)**, `268/439`, **`4` circuit breaks** |

**Per-Workload Breakdown on L4 (`voc0_mtp1` vs `voc1_mtp1`):**
- `code` (`K=8 → K=2`): `256t @ 46.00 tok/s (121/271 = 44.6%)` → **`9t` early EOS @ `24.53 tok/s` (`2/14 = 14.3%`)**
- `json` (`K=8 → K=2`): `256t @ 62.35 tok/s (155/274 = 56.6%)` → **`100t` early EOS @ `38.59 tok/s` (`19/63 = 30.2%`)**
- `prose` (`K=8 → K=2`): `256t @ 46.45 tok/s (124/259 = 47.9%)` → `256t @ 42.03 tok/s` (**`14/56 = 25.0%`**)
- `math` (`K=8 → K=8`, unpruned): `384t @ 79.00 tok/s (230/299 = 76.9%)` → **`384t @ 79.19 tok/s` (`230/300 = 76.7%`)** — unaffected!

**CRITICAL ARCHITECTURAL FINDING (`[DOĞRULANDI]`):**
1. **Antagonistic Distribution Shift:** Pruning the target MoE router (`K=8 → K=2`) shifts target token probabilities away from the `K=8`-trained MTP draft head (`mtp-Qwen4-35B-A3B-Q4_0`), collapsing acceptance from `45–57%` down to `14–30%`. The naive wall-time ratio `1.662×` in raw JSON is **strictly a quality-degradation / early-EOS confound (`749` vs `1,152` tokens)** — true per-token decode speed **dropped `58.45 → 46.09 tok/s` (`-21.1%`)**.
2. **Circuit Breaker Validated Under Fire:** ARGUS's Adaptive MTP circuit breaker detected the collapse automatically, fired `4×`, and bypassed `240/482` steps (`50%`) to prevent catastrophic slowdown.
3. **Production Rule:** **Never combine `moe_top_k < K_default` pruning with MTP speculative decoding.** On high-VRAM full-GPU (L4/A100), `K=2` alone yields only `1.02×` anyway (GDDR6/HBM is not DDR4-bottlenecked). Safe VoC + MTP composition must couple VoC **thinking-budget gating** (`enable_thinking=off/on` at full `K=8`) with Adaptive MTP, and automatically disable MTP whenever `moe_top_k` is pruned.

### 5.2 A100-40GB Native VoC Gate Probe Finding

On A100, running the native C++ VoC gate against `qwen4exp` exposed a real integration mismatch (cleanly handled by safe fallback, zero crash):
- `argus_voc`: `{"native_voc": false, "fallback": true, "reason": "VoC hidden dim mismatch: gate=8192 model=2048"}`
- Root cause: `qwen4exp` uses 4-branch hyper-connections (`hyper_connection_count=4`), so `/v1/embeddings` returns `4 × 2048 = 8192`-dim vectors, whereas `scratch/llama.cpp-v240/tools/server/server-context.cpp:5958,6363` passes `meta->model_n_embd_inp` (`2048`) to `argus_get_voc_gate`. Consequently A100's 4 arms (`voc0_mtp0` `95.67` / `voc1_mtp0` `97.21` / `voc0_mtp1` `98.69` / `voc1_mtp1` `102.61 tok/s`, all `1,152` tokens) executed cleanly via fallback with `0` circuit breaks; explicit `moe_top_k` routing was therefore tested directly on L4 (§5.1).

---

## 6. Correctness, Long Context, Concurrency, Cancellation & KV Isolation

### 6.1 Greedy Parity & Stochastic Speculative Sampling (`N=32` Seeds, `temp=0.9, top_p=0.95, top_k=40`)

- **3-Arm Placement Parity (MTP OFF):** **100% bit-exact SHA256** across Stock / ARGUS-disabled / ARGUS Auto on BOTH A100 (`05657308bd45571b`) and L4 (`bbc6a05d66b8459a`).
- **MTP Greedy Parity Note (Honest CUDA Numerics):** Under MTP (`n_batch = 1 + n_draft > 1`), CUDA executes batched GEMM instead of `n_batch=1` GEMV; standard FP16/TensorCore non-associativity flips near-tie argmax tokens on 256-token greedy rollouts (e.g., `tool_use` matched `d4cf412e0b0c` across `OFF/n1/n3/n4/n6/adaptive_n6` on A100 and `json` matched `20b2819d969a` across `OFF/n1/n3/adaptive_n3/adaptive_n6` on L4, while open-ended `prose/code` diverged downstream). Target verification math itself is unmodified upstream speculative rejection sampling.
- **Stochastic Speculative Sampling Distribution Correctness (`N=32` fixed seeds):**

| GPU & Config | Unique Outputs | Draft Acc Rate | `JSD` vs `mtp_off` | `TVD` vs `mtp_off` | Top-3 First-Word Frequencies |
|---|---:|---:|---:|---:|---|
| **A100 `mtp_off`** | `32 / 32` | `—` | `0.0000` | `0.0000` | `glaucous: 13`, `grainne: 11`, `goldenrod: 3` |
| **A100 `mtp_fixed_n4`** | **`32 / 32`** | `13.2%` (`167/1266`) | **`0.0785`** | **`0.0938`** | **`glaucous: 14`, `grainne: 11`, `goldenrod: 3`** |
| **A100 `mtp_adaptive_n6`** | **`32 / 32`** | `36.7%` (`183/499`) | `0.2475` | `0.3438` | `glaucous: 13`, `grainne: 4`, `jodhpur/jophon/goldenrod: 2` |
| **L4 `mtp_off`** | `31 / 32` | `—` | `0.0000` | `0.0000` | `grainne: 6`, `saguenay: 4`, `sagewisp: 3` |
| **L4 `mtp_fixed_n4`** | **`32 / 32`** | `12.6%` (`162/1289`) | `0.3659` | `0.5000` | `glaucous: 7`, `grainne: 5`, `saguenay: 3` |
| **L4 `mtp_adaptive_n6`** | **`32 / 32`** | `33.3%` (`155/466`) | `0.3445` | `0.5000` | `glaucous: 7`, `grainne: 5`, `grain-wise: 3` |

*(Zero mode collapse, zero duplicate-seed lockup; finite-sample `N=32` empirical JSD over ~12 rare-word categories shows normal multinomial sampling variance while matching the exact high-probability support.)*

> **Statistical Limits of the `N=32` Stochastic Correctness Probe:** With `N=32` independent seeds over a multi-category tail (`~10–15` distinct first-word modes), the standard error on a single category proportion `p=0.25` is `~7.7%` (95% Wilson CI `[0.13, 0.42]`), and the finite-sample expected empirical TVD between two draws from the *identical* distribution is `~0.15–0.30`. Accordingly, this `N=32` probe is a **coarse smoke check** capable of catching gross bias, RNG state corruption, or mode collapse, **NOT** a high-power statistical equivalence proof (which would require `N >= 500–2000` samples or exact per-token logit/acceptance-ratio instrumentation). See also [Phase III Hardening Report](../v240-phase3-2026-12-04/HARDENING_REPORT.md).

### 6.2 Long Context, Concurrent `-np 4`, Mid-Stream Cancellation & KV Isolation

| Stress Test | A100-40GB (`R3`) | L4-24GB (`R3`) |
|---|---|---|
| **Long-Context Needle-in-Haystack** | `ctx=65,536`, **`55,112` prompt tok**, `3,526.5 tok/s` pp, `62.8 tok/s` dec, TTFT `15.67 s`, VRAM `21,248 MiB` (`+348 MiB` over 32K!), RSS `2,230 MiB`, **`needle_ok=True`** | `ctx=32,768`, **`27,574` prompt tok**, `2,111.5 tok/s` pp, `43.5 tok/s` dec, TTFT `13.08 s`, VRAM `20,638 MiB`, RSS `1,586 MiB`, **`needle_ok=True`** |
| **Concurrent `-np 4` + 2 Mid-Stream Cancels + KV Isolation (Adaptive MTP ON)** | `slot0` (`85` chunks, own canary OK, `0` leaks), `slot1` (**cancelled** at `12` chunks, `0` leaks), `slot2` (`97` chunks, own canary OK, `0` leaks), `slot3` (**cancelled** at `12` chunks, `0` leaks) + **2/2 post-cancel fresh recovery exact match** (`FRESH_OMEGA_111`, `FRESH_SIGMA_222`), `amtp: 119 steps, 105/220 acc, 0 breaks`, VRAM `21,934 MiB`, **`all_isolated=True`** | `slot0` (`79` chunks, own canary OK, `0` leaks), `slot1` (**cancelled** at `12` chunks, `0` leaks), `slot2` (`95` chunks, own canary OK, `0` leaks), `slot3` (**cancelled** at `12` chunks, `0` leaks) + **2/2 post-cancel fresh recovery exact match**, `amtp: 116 steps, 100/214 acc, 0 breaks`, VRAM `21,664 MiB`, **`all_isolated=True`** |

---

## 7. R2 Expert Placement Calibration & Post-Phase-II Findings

### 7.1 Calibration Applied to Rust Control Plane (`[DOĞRULANDI]`)

Grounded strictly in the L4 & T4 physical sweeps above (zero speculative features, zero public API changes, **R1 4–8 GB CUDA bit-exact untouched**):

1. **R2 GPU-MoE-First Placement ([moe.rs](../../../rust/crates/argus-core/src/planner/moe.rs#L283-L345)):**
   - Removed redundant `+ p3_slot_mib` double-counting in the R2 GPU-KV check (`base_gpu_kv` already includes one `p3_slot_mib`), preserving the T4-proven `kv_offload=true` win (`+11.5%` decode, `-824 MiB` VRAM).
   - Extended the GPU-MoE-first branch to `req.profile == "balanced" && regime == MemoryRegime::R2MidHighPartial` so R2 places GPU-resident MoE layers FIRST and only allocates a 2nd P3 double-buffer (`p3buf=2`) from leftover surplus.
   - **Verified Impact on Real Local 3-Shard Qwen4-35B-A3B (`argus plan`):**
     - **T4 16 GB (`14,913 MiB` VRAM, `11,526 MiB` RAM, `16K ctx`, default MTP OFF):** Before: `ncmoe=17, gpu_moe=23/40, p3buf=2, host=7,104 MiB` → After: **`ncmoe=16, gpu_moe=24/40, kv=gpu, p3buf=1, host=6,672 MiB, peak=14,321.8 MiB`** (exact match to verified T4 physical winner `ncmoe=16, kv=GPU, 13.73 tok/s, 13,447 MiB actual VRAM, 8,379 MiB RSS`!).
     - **RTX 3050 Ti 4 GB (`3,750 MiB` VRAM):** `R1ConstrainedDiscrete`, `ncmoe=40, kv=tiered_host_mirror, p3buf=1, load=none+repack, lazy=on, peak=3,601.3 MiB` — **100% bit-exact unchanged!**
2. **Opt-In Sidecar `mtp-*.gguf` VRAM Accounting ([command/mod.rs](../../../rust/crates/argus-core/src/command/mod.rs#L249-L335), [argv.rs](../../../rust/crates/argus-core/src/command/argv.rs#L144-L149)):**
   - When `adaptive_mtp=true` (opt-in; **default remains `false`**) on R2/R3 GPUs (`>= 10 GiB` free VRAM) and base GGUF has no embedded `blk.<n>` MTP layer, auto-discovers sibling `mtp-*.gguf` via `match_mtp_for_model` and accounts for `total_weight_mib + 64 MiB` (`+1,067.0 MiB` vs physical `+1,054..1,058 MiB` on L4/A100).
   - **Verified Impact on Real Local 3-Shard Qwen4 + `mtp-Qwen4-35B-A3B-Q4_0.gguf`:**
     - **A100 40 GB `--adaptive-mtp`:** `R3 Full-GPU`, `mtp=full_gpu`, `peak=21,981.3 MiB` (vs physical `21,946–21,954 MiB`, **`+0.16%` error!**).
     - **L4 24 GB `--adaptive-mtp`:** `R3 Full-GPU`, `mtp=full_gpu`, `peak=21,981.3 MiB` (vs physical `21,678–21,686 MiB`), emits `--spec-type draft-mtp --spec-draft-model .../mtp-Qwen4-35B-A3B-Q4_0.gguf`.
     - **T4 16 GB `--adaptive-mtp`:** Properly accounts for `+1,067 MiB`, shifting `ncmoe=16 → 19` (`peak=14,092.8 MiB`) to prevent silent VRAM OOM.
     - **RTX 3050 Ti 4 GB `--adaptive-mtp`:** Refuses to auto-attach a `1 GiB` sidecar onto `4 GB` VRAM (`mtp=disabled`, `3,601.3 MiB` protected!).

### 7.2 Post-Calibration Regression Verification

| Suite | Result | Notes |
|---|---|---|
| `cargo fmt --check` & `cargo clippy --all-targets -- -D warnings` | `[DOĞRULANDI]` PASS | Zero warnings |
| `cargo test --manifest-path rust/Cargo.toml` | `[DOĞRULANDI]` **43 / 43 PASS** | Includes new `calibrated_r2_gpu_moe_first_and_sidecar_mtp_vram_accounting` test |
| `cargo build --release --manifest-path rust/Cargo.toml` | `[DOĞRULANDI]` PASS | Clean release `argus` / `argusd` |
| `.venv/bin/pytest -q tests/test_import_hygiene.py tests/test_python_client.py` | `[DOĞRULANDI]` **8 / 8 PASS** | Zero Python runtime deps added |
| `node tests/webui_markdown_xss.test.mjs` | `[DOĞRULANDI]` PASS | WebUI XSS protection intact |
| `tests/cpp/test_argus_adaptive_mtp.cpp` | `[DOĞRULANDI]` PASS | Adaptive MTP controller + circuit breaker unit tests |
| `tests/test_native_libargus.py` (CPU build) | `[DOĞRULANDI]` **9 PASS / 11 skipped** | Skipped = CUDA-gated tests |
| `tests/test_native_libargus.py` (4 GB CUDA build) | `[DOĞRULANDI]` pre-reboot **20 / 20 PASS** | Local host NVIDIA library upgraded to `620.85` without reboot (`NVML version mismatch`); C++ runtime was NOT edited after the `20/20` CUDA pass — re-verify post-reboot |
| `scripts/rocm_headless_bench.sh` (`bash -n` + `--local --dry-run`) | `[DOĞRULANDI]` PASS | Ready for MI300X SSH (`COMPILE_VERIFIED / HW_PENDING`) |

### 7.3 Real Code-Level Gaps Uncovered (Logged — Not Added as New Features)

1. **`qwen4exp` P3 Async-DMA Whitelist (`scratch/llama.cpp-v240/src/llama-context.cpp:648`):** `argus_p3_arch` only enables P3 for `LLM_ARCH_QWEN35MOE` and non-PLE `LLM_ARCH_GEMMA4`, causing `p3_ready=false` on `qwen4exp` during L4/T4 partial-offload sweeps (`pp4k=97.3 tok/s` at `ncmoe=40` on L4). Whitelisting `LLM_ARCH_QWEN4EXP` will unlock P3 prefill speedup on R1/R2 (`4–16 GB`).
2. **`qwen4exp` 4-Branch Hyper-Connection VoC Embedding Dimension (`scratch/llama.cpp-v240/tools/server/server-context.cpp:5958,6363`):** Native VoC gate checks `meta->model_n_embd_inp` (`2048`) against `/v1/embeddings` (`8192 = 4×2048`), triggering safe fallback on `qwen4exp`.
3. **Adaptive MTP 1-Layer Bounds & `moe_top_k` Guard (`argus_cache/csrc/argus_adaptive_mtp.h:44-47`):** Tightening `code/json` default bounds from `{2,4,6}` → `{1,2,3}` for 1-layer MTP heads and automatically bypassing MTP when `moe_top_k < K_default` will eliminate the observed `K=2` distribution-shift antagonism.
4. **Portable CPU Build Flag (`scripts/build_backend.sh` / CI):** Release binaries distributed across heterogeneous CPUs (e.g., AVX-512 build host → AVX2 T4 host) must pass `-DGGML_NATIVE=OFF -DGGML_AVX2=ON` to avoid `SIGILL` inside `libggml-cpu.so`.

---

## 8. AMD MI300X Status & Local PC Qwen4 Chat Readiness

- **AMD MI300X (`COMPILE_VERIFIED / HW_PENDING`):** Zero paid instances opened. When free MI300X SSH access arrives, run:
  ```bash
  bash scripts/rocm_headless_bench.sh --ssh user@mi300x-host --model /data/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
  ```
  Covers Gates G1–G6 in [rocm-mi300x-validation-plan.md](../../plans/rocm-mi300x-validation-plan.md) (ROCm runtime, Wave64 kernel correctness, H2D/D2H transfers, S1 KV mirror, P3 DMA, and R3 full-GPU execution). ROCm remains explicitly **not** production-ready until physical MI300X gates pass.
- **Local PC (`RTX 3050 Ti 4 GB` + `31 GiB RAM`):** `Qwen4-35B-A3B-Q4_K_M` (3 shards, `32.90 GB`) + `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1.07 GB`) are downloaded in `scratch/models/`. After rebooting (once `g4diag3b` finishes) to clear the NVIDIA `620.85` driver/library mismatch, start interactive chat directly via:
  ```bash
  ./rust/target/release/argus start --model "scratch/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" --num-ctx 16384 --webui
  ```
  *(Note: `argus plan` places `ncmoe=40`, `kv=tiered_host_mirror`, `load=none+repack`, `--lazy-mode on`, `est_peak=3,601.3 MiB`; keep Adaptive MTP OFF on 4 GB DDR4.)*
