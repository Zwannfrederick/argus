<div align="center">

# ARGUS

**A hardware-adaptive inference runtime for Dense, MoE, and Hybrid models, optimized for heterogeneous and memory-constrained systems.**

Built with a **native Rust control plane**, **C++/CUDA `libargus` kernels** for `llama.cpp`, a **quality-preserving hardware auto-tuner**, an **embedded Ollama-style WebUI**, native **systemd/Waybar** integration, and a **zero-dependency Python SDK**.

[![Rust Control Plane CI](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml)
[![Packaging & Patch Build](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/Zwannfrederick/argus/blob/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/argus-cache.svg)](https://pypi.org/project/argus-cache/)

[Türkçe](https://github.com/Zwannfrederick/argus/blob/main/README_TR.md) · [Architecture](https://github.com/Zwannfrederick/argus/blob/main/docs/architecture.md) · [v2.6.0 HEA Ledger](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v260-2026-12-06/SUMMARY.md) · [Auto Memory Config](https://github.com/Zwannfrederick/argus/blob/main/docs/auto-memory-config-experiment.md) · [Local Document Chat](https://github.com/Zwannfrederick/argus/blob/main/docs/LOCAL_DOCUMENT_CHAT.md) · [KV Evidence](https://github.com/Zwannfrederick/argus/blob/main/docs/kv-tier-evidence.md) · [OpenAI Compatibility](https://github.com/Zwannfrederick/argus/blob/main/docs/openai-compatibility.md) · [v2.5.0 Validation](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v250-2026-12-06/SUMMARY.md) · [Changelog](https://github.com/Zwannfrederick/argus/blob/main/CHANGELOG.md)

</div>

---

**Installing from PyPI?** `pip install argus-cache` installs the optional Python
client for an already-running ARGUS server. It does not install the `argus` or
`argusd` binaries, the WebUI, or the patched llama-server backend. To run models
locally, follow the [native runtime quick start](https://github.com/Zwannfrederick/argus#quick-start).
To try the model-fit planner without a GPU or running a backend, start with the
[small CPU planner example](https://github.com/Zwannfrederick/argus/blob/main/docs/auto-memory-config-experiment.md#reproduce-without-a-gpu).


## What is ARGUS?

**ARGUS** is a pure, model-agnostic, hardware-adaptive inference runtime layered over `llama.cpp`. Rather than assuming a single model family or hardware class, ARGUS inspects both the GGUF model's **composable tensor topology** and the host's **real hardware topology** to automatically compute safe, quality-preserving placement and execution policies.

MoE optimizations (`P3` async DMA prefill, `CPU_REPACK`, tiered `K1`/`S1` KV mirror, dynamic `moe_top_k`, Native VoC) remain first-class architecture-specific modules inside a general-purpose runtime covering:

- **Supported Architecture Classes:** Dense Transformers, Sparse MoE Transformers, Hybrid Attention + MoE, Hybrid Attention + SSM/DeltaNet, Pure SSM/Recurrent (e.g. RWKV-7, Mamba), Multimodal Vision (`mmproj`), Dedicated Embedding (`nomic-bert`, `bert`), and **safe `--fit` fallback** for unknown future GGUF architectures.
- **Zero Python Required at Runtime:** The daemon (`argusd`, ~12 MiB RSS, OS `flock` singleton), CLI (`argus` with 17 native commands including `tune`, `bench`, `doctor`, `profile`, `replay`, `status --waybar`), hardware discovery, universal planner, capability-gated OpenAI `/v1/*` gateway (scoped to [`docs/openai-compatibility.md`](https://github.com/Zwannfrederick/argus/blob/main/docs/openai-compatibility.md)), and embedded bare WebUI all ship as native Rust binaries (verified in a sanitized zero-Python `PATH` smoke test; not yet validated on a fresh OS image lacking a system Python install).
- **Universal Hardware Discovery & Auto-Tuning (`argus tune`):** Probes physical vs logical cores, hybrid P/E topology, L1/L2/L3 caches, NUMA nodes, SIMD ISA, multi-vendor PCIe link ceilings (clamped against parent PCIe root port wiring), NVML VRAM/temperature, RAM/swap, Linux PSI, and single-stream DDR bandwidth — strictly protecting D3cold GPUs from idle wakeups. Calibration entries are stored atomically in `calibration_store.json` with a 10-field invalidation key, `.corrupt.<ts>` quarantine recovery, and swap/thermal/noise/prefill-regression safety gates.
- **Production Guardrails & Auto Memory Config (`v2.5.0`):** Opt-in `--num-ctx auto` and `--kv-cache-type auto` (never silently downgrades KV to lossy quant or alters explicit settings) paired with pre-launch `memory_fit_preflight` refusal rejecting over-budget models before spawning `llama-server`; VRAM-aware `mmproj` CPU fallback (`--no-mmproj-offload`); explicit HTTP `400` (`unsupported_for_model_architecture`) rejecting MoE knobs on non-MoE models; ephemeral `0600` `backend.key` blocking direct `llama-server` bypass (`401`); GGUF-verified Multi-LoRA hot-swap with KV invalidation; and clean `<2s` shutdown with zero coredumps.
- **Embedded WebUI — Local Bounded Documents & Native OpenAI Web Tools (`v2.5.0`):** Memory-only local **PDF / XLSX / DOCX** attachment preview (1 MiB cap, piped Poppler `pdftotext` with no OCR, stored XLSX values only, real DOCX paragraph indices, zero `localStorage`/export persistence, automatic web-tool isolation) alongside native OpenAI function-calling **`web_search` + SSRF-hardened `web_fetch`** tool turns on ordinary chats.

---

## Backend Compatibility & Verified Hardware Scope (`v2.6.0`)

| Backend / Hardware | Regimes | Status | Evidence Ledger |
|---|---|---|---|
| **NVIDIA CUDA (RTX 3050 Ti 4 GB, T4 16 GB, L4 24 GB, A100 40 GB)** | `R1` / `R2` / `R3` | **VERIFIED** | [v2.6.0 HEA RTX 3050 Ti Ledger](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v260-2026-12-06/SUMMARY.md) · [v2.5.0 Ledger](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v250-2026-12-06/SUMMARY.md) · [v2.4.0 Phase II (T4/L4/A100)](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v240-phase2-2026-12-04/REPORT.md) |
| **CPU-Only (`x86_64` AVX2 portable / AVX-512 native)** | `R0` | **VERIFIED** | [Phase I CPU A/B](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v240-2026-12-04/SUMMARY.md) · [Phase III P0](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v240-phase3-2026-12-04/HARDENING_REPORT.md) |
| **Intel Vulkan UMA (`Iris Xe`, Mesa ANV)** | `R4` | **VERIFIED** | [Phase I Vulkan `/dev/dri`](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v240-2026-12-04/SUMMARY.md) |
| **AMD ROCm / HIP (`gfx942` MI300X Wave64, `gfx1100` Wave32)** | `R3` / `R2` | **`COMPILE_VERIFIED / HW_PENDING`** | [ROCm MI300X Plan](https://github.com/Zwannfrederick/argus/blob/main/docs/plans/rocm-mi300x-validation-plan.md) · `scripts/rocm_headless_bench.sh` *(NOT production-ready until physical MI300X validation)* |
| **NVIDIA Blackwell (`B200` / `RTX 50xx`) & Apple Metal** | — | **`UNTESTED`** | Not yet tested on physical silicon |

---

## Measured Performance (`v2.6.0` HEA Validation, `v2.5.0`, & `v2.4.0` Multi-GPU)

### What's New & Verified in `v2.6.0` ([full RTX 3050 Ti HEA ledger](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v260-2026-12-06/SUMMARY.md))

- **P0 — Qwen4 QSA Indexer (`mem_idx`) GPU Offload Fix (`llama-memory-hybrid-idx.cpp`):**
  - Under `-nkvo`, Qwen4's DeltaNet state (`mem_recr`, `63.1 MiB`) was already on `CUDA0`, but `mem_idx` (`80–160 MiB`) dropped to CPU RAM and forced `164.2 MiB/tok` (`16K`) / `320.3 MiB/tok` (`32K`) H2D copies across PCIe Gen3 ×4. Budget-gated GPU `mem_idx` placement (`ARGUS_IDX_GPU_OPT=0` preserves bit-exact CPU fallback) slashes H2D to **`337.5 KiB/tok`** (`486×–972×` less) and lifts `Qwen4-35B-A3B` (`f16` KV, `-nkvo`, `ncmoe=40`) to **`23.42 tok/s` at `16K`** (**`2.37×`** vs `v2.5.0` `9.90 tok/s`, **`+8.9%`** vs Stock GPU KV `21.50 tok/s`) and **`22.94 tok/s` at `32K`** (**`3.87×`** vs `v2.5.0` `5.93 tok/s`, where Stock GPU KV OOMs on 4 GB VRAM).
- **P1 — Parallel Heterogeneous Exact Attention (HEA) + GPU LSE Merge:**
  - Replaces serial GPU→CPU `prior` stalls with concurrent GPU S1 + CPU K1 partials scheduled via `hetero_overlap` and merged directly in VRAM via numerically stable FP32 log-sum-exp (`merge_two_partials`, `4.89e-8`–`4.66e-7` vs `float64` reference; `0.13–0.18 ms/tok` merge cost).
  - **Clean Dense overflow (`qwen2.5-0.5b`, `16K`, `12,074` prompt tok, `24/24` layers overlapped):** **`+10.4%` to `+24.1%`** faster than serial S1/K1 across `f16`/`q8_0`/`q4_0` (peaking `107.37 → 133.26 tok/s` at the `87.5%` bandwidth-balanced equilibrium; `100%` GPU-only remains `164.43 tok/s` with zero unnecessary spill).
  - **Real 4 GB MoE overflow (`gemma-4-26B`, `131K f16`, `75,160` prompt tok, `mirror=45,312/131,072`, `s1_split=55`, `CPU_REPACK`):** `5/5` global layers 100% GPU-overlapped (`hea_gpu=8.996 ms`, `d2h_sync` `16.32 → 6.68 ms = -9.63 ms/tok`, splits `82 → 72/tok`, `11.17 → 11.66 tok/s` median / `11.83` peak, bit-exact `3942c596df757931`).
- **P2 — Adaptive HEA Cost Model (`argus_hea_planner.h`) & Dense VRAM Opportunity-Cost Planner (`dense.rs`):**
  - Automatically chooses between `gpu_only` (zero spill when KV fits), `parallel_hea`, `serial_s1`, and `cpu_k1` using effective GPU/CPU bandwidths refined online via EMA (never hardcoding `82/18` and never discarding resident GPU mirror cells).
  - On Partial-GPU Dense models (`tencent_UI-Mate-9B`, `32K f16`, 4 GB VRAM), trading full allocated KV VRAM for **+4 GPU layers** + compact S1 hot mirror + Parallel HEA improves decode by **`+20.6%` at `512` tok** (`8.26 → 9.96 tok/s`) and **`+54.5%` (`1.54×`) at `7,904` tok** (`6.81 → 10.52 tok/s`, `s1_split=30`, `-14.4%` TTFT).
  - **Phase-Sharing Preserved:** `gemma-4-26B` `131K q4_0` (`15,389` prompt tok) retains `131,072/131,072` mirror, `19.29 tok/s`, `23.8–28.5 s` TTFT (`10.4×` vs Stock `-nkvo` `295.7 s`), bit-exact vs `v2.5.0`; `262,144` (`256K`) `q4_0` boots and decodes at `21.29 tok/s` on 4 GB VRAM.
- **P3 — Custom Cell-Level Mixed-Precision KV (`NO-GO`):**
  - 8-policy full-vocabulary KL/logit/needle/math-code-reasoning evaluation on `Qwen2.5-0.5B`, `Gemma 4 E4B`, and `Gemma 4 26B` proved native `q8_0` (`53.1%` KV, `7/7 ExactGen`, `KL=0.0005` on `Gemma 4 E4B`) and native `-ctk q8_0 -ctv q4_0` strictly Pareto-dominate custom `sink`/`recent`/`layer-sensitive` mixed-precision schemes. Not integrated into production runtime.
- **WebUI Stream Navigation, Offline KAT VoC Evaluator & Community Hardware Benchmark:**
  - Integrated live SSE background stream preservation across chat switches (`app.js`), offline paired Clopper-Pearson KAT VoC risk evaluator (`scripts/eval_kat_paired_risk.py`), one-command anonymized shareable hardware benchmark (`argus bench --share` → `argus.hardware_report.v1` JSON + GitHub Discussions Markdown card), and repository consolidation (all obsolete branches removed; experimental history preserved via `archive/*` annotated tags).

### What's New & Verified in `v2.5.0` ([full RTX 3050 Ti ledger](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v250-2026-12-06/SUMMARY.md))

- **Auto Memory Config & Pre-Launch Refusal (`--num-ctx auto`, `--kv-cache-type auto`):**
  - On `Qwen4-35B-A3B` (4 GB RTX 3050 Ti, MTP OFF, `lazy_mode="on"`), `--num-ctx auto` with explicit `--kv-cache-type q4_0` resolved `32,768` allocated context (`70` / `3,923` measured prompt tok) at **`20.50 tok/s`** and `3,318 MiB` VRAM with **bit-exact parity** against the explicit baseline (`22.21` pre / `19.48` post warm `tok/s`, `a45af7ddc9b10a3b`). Note: `--kv-cache-type auto` selects unquantized `f16` (no silent lossy downgrade), which spills via `-nkvo` on 4 GB Qwen4 (`5.93–8.29 tok/s`); 4 GB Qwen4 users should pair `--num-ctx auto` with explicit `--kv-cache-type q4_0`.
  - Launched cleanly across varied GGUF geometries (`stories15M` `head_dim=48` at `128`, `qwen2.5-0.5b` at `32,768`, `gemma-4-E4B` at `32,768`), matching stock `llama.cpp --fit on` outputs bit-for-bit on `stories15M` and `qwen2.5-0.5b`, while rejecting synthetic `1.2 TB` / `60 GiB` over-budget metadata and incompatible explicit codecs with **zero backend process spawn**.
- **KV Placement Evidence (`scripts/compare_kv_tiers.py`) — New Hot/Cold Policy `NO-GO`:**
  - Across **60 fresh-server RTX 3050 Ti trials** on `gemma-4-26B_q4_0-it` (`K=8`, `q4_0` KV), `native` remained faster at equal `8K` capacity (`5,876.7 ms` vs `6,046.9 ms` `s1-same` / `6,055.4 ms` `s1-f16`, 9/9 bit-exact `99678da13eb9` on `4,171`-tok needle), while on fixed-budget `64K–131K` frontier (`15,388`-tok prompt), existing `s1-same` kept `100%` mirror coverage (`131,072/131,072`, `720 MiB`, **`23.71 s` TTFT = `3.96×` faster than `native` `93.81 s`**) whereas forced FP16 `s1-f16` starved P3 at `64K` (`-15.5%` prefill) and shrank `131K` mirror coverage to `36.9%` (`+224 MiB` VRAM). **No new hot/cold KV policy is enabled**; only the offline verifier tool ships.
- **Local Bounded PDF/XLSX/DOCX Chat & Native OpenAI Web Tools:**
  - Verified live in Chrome (CDP) on `gemma-4-E4B`: accurate page/sheet-cell/paragraph references on real PDF, XLSX, and DOCX files; 5/5 corrupt/empty-OCR/oversized/macro rejections; zero leakage to `localStorage`, new chats, exports, or non-local network requests (`15/15` loopback); clean stream cancellation + recovery; and live OpenAI `web_search` tool execution on normal chats.

### Highlight: Real 3-Shard `Qwen4-35B-A3B` (`32.90 GB`) Live on 4 GB VRAM

On a consumer **NVIDIA RTX 3050 Ti Laptop GPU (4 GiB VRAM, PCIe Gen3 ×4)** + **Intel i5-11300H (4P/8T)** + **32 GiB DDR4**, ARGUS `v2.4.0` runs the real 3-shard `Qwen4-35B-A3B-Q4_K_M` (`32.90 GB` on disk, `10.99 GiB` PLE N-gram table) at **`20.39–20.83 tok/s`** decode with **`16,384` allocated context capacity** (`37–56` tok measured multi-turn prompts), **`3,064 MiB` peak VRAM (`730 MiB` free)**, **`10.99 GiB` PLE kept lazy on SSD** (`20.0 GiB` initial SSD read, `+40.8 MiB` paged during chat), clean cancellation recovery, and **`0.465 s` shutdown** (`0` coredumps).

### `v2.4.0` Cross-Hardware `Qwen4-35B-A3B` & Regression Matrix ([Phase II](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v240-phase2-2026-12-04/REPORT.md) · [Phase III](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v240-phase3-2026-12-04/HARDENING_REPORT.md))

> **Context Transparency:** Every row separates **Allocated Context Capacity (`-c`)** from **Measured Prompt Context Length** actually evaluated during the run.

| Hardware (Regime) | Model & Placement | Allocated Ctx (`-c`) | Measured Prompt Ctx | Decode (`tok/s`) | Prefill (`tok/s`) | Peak VRAM / Host RSS | Parity & Reliability |
|---|---|---:|---:|---:|---:|---:|---|
| **RTX 3050 Ti 4 GB (`R1 CUDA`)** | **`Qwen4-35B-A3B`** (3-shard `32.9 GB`), `ncmoe=40`, `kv=gpu`, PLE lazy | `16,384` | `37–56 tok` (3-turn) | **`20.39–20.83`** | `984–1,285 ms` TTFT | **`3,064 MiB`** (`730` free) / `19.3 GiB` | Cancel OK (`"15"`), `0.465 s` stop, PLE lazy SSD (`+40.8 MiB`) |
| **RTX 3050 Ti 4 GB (`R1 CUDA`)** | **`Qwen4-35B-A3B`** (3-shard `32.9 GB`), `ncmoe=40`, `kv=gpu`, PLE lazy | `4,096` | `37–56 tok` (3-turn) | **`16.97–17.30`** | `1,517–1,992 ms` TTFT | **`2,980 MiB`** / `19.2 GiB` | `0.815 s` stop, `20/20` CUDA native PASS |
| **Tesla T4 16 GB (`R2 CUDA`, `12 GiB` RAM)** | **`Qwen4-35B-A3B`**, `ncmoe=16`, `kv=gpu` *(vs `ncmoe=14, -nkvo`: `12.31`)* | `16,384` | `4,838 tok` (pp4k) | **`13.73`** (`+11.5%`) | `41.25` | **`13,447 MiB`** (`-824` vs `-nkvo`) / `8.2 GiB` | Calibrated Joint RAM+VRAM Admission Guard |
| **NVIDIA L4 24 GB (`R3` / `R2 CUDA`)** | **`Qwen4-35B-A3B`**, `ncmoe=0`, `kv=gpu` *(opt-in MTP `n=1..2`: `51.5–76.4`)* | `32,768` | `2,437` / `4,838` / **`27,574 tok`** | **`54.68`** (`1.07×` stock) | **`2,115`** (`1.48×`) / `2,112` (27.6K) | **`20,638 MiB`** / `2.1 GiB` | Bit-exact parity, 27.6K `needle_ok`, `-np 4` cancel iso |
| **A100-SXM4 40 GB (`R3 CUDA`)** | **`Qwen4-35B-A3B`**, `ncmoe=0`, `kv=gpu` *(opt-in MTP `n=2`: `113.5–137.4`)* | `32,768` / `65,536` | `2,437` / `4,838` / **`55,112 tok`** | **`98.07`** (`0.995×` stock) | **`3,490`** (4K) / **`3,527`** (55.1K) | **`20,900`** / **`21,248 MiB`** (`+0.07%` pred) / `2.3 GiB` | Bit-exact parity, 55.1K `needle_ok`, `-np 4` cancel iso |
| **RTX 3050 Ti 4 GB (`R1` Regression)** | `gemma-4-26B_q4_0-it` (`ncmoe=30, p3=cal`) | `32,768` | short decode (`K=8/4/2`) | **`22.75 / 36.25 / 50.81`** | (`+8.3%..+11.4%` vs `v2.3.0`) | `2,412 MiB` / `13.6 GiB` | Zero regression, `0.314 s` stop |
| **RTX 3050 Ti 4 GB (`R1` Regression)** | `Qwen3.6-35B-A3B-Q4_K_S` (`ncmoe=40, p3=cal`) | `32,768` | short decode (`K=8/4/2`) | **`29.71 / 41.27 / 54.65`** | (`+8.3%..+14.5%` vs `v2.3.0`) | `2,098 MiB` / `18.5 GiB` | Zero regression, `1.016 s` stop |
| **Intel Iris Xe Vulkan (`R4 UMA`) / CPU (`R0`)** | `qwen2.5-0.5b-instruct-q4_k_m` (`/dev/dri` Mesa ANV 25.2.8 / CPU) | `4,096` | short decode | **`56.61` (Vk) / `56.21` (CPU)** | — | UMA (`p3=false, kv_mirror=0`) | Bit-exact parity |

### Known Limitations & Explicit Guardrails (`v2.4.0`)
- **Adaptive MTP (`ARGUS_ADAPTIVE_MTP=0`) is OFF by default:** Phase II physical A100/L4 ablations showed `Qwen4-35B-A3B` single-layer MTP peaks at `n=1..2` (`+25%..+59%`), while stacking low `moe_top_k` with MTP causes logit distribution shift (`14.3%–30.2%` acceptance collapse). Low-K + MTP is blocked by default (`ARGUS_MTP_ALLOW_LOW_K=1` experimental override only); Phase III calibrated the `n=1..2` verification-duration + effective `tok/s` controller (`test_argus_adaptive_mtp` verified).
- **Qwen4 P3 Layer-Major Prefill is Intentionally Disabled:** Code-level audit of `qwen4exp.cpp` and `llama-context.cpp` proved 4 structural incompatibilities (no `argus_pass` layer slicing, `4×` HC residual width vs `1×` buffer, PLE `ubatch.token==nullptr` hash corruption on `il>0`, missing `llama_memory_hybrid_idx_context::argus_seek()`). Disabled honestly in both C++ and Rust (`planner/moe.rs`).
- **Qwen4 Native VoC Gate:** Explicit `unsupported_dim_mismatch` fallback (`projection_applied: false`) for `8192`-dim `qwen4exp` output embeddings until a dedicated gate is trained (never applies ad-hoc/random projections).
- **AMD ROCm (`COMPILE_VERIFIED / HW_PENDING`) & Untested Silicon:** ROCm 6.3.3 `hipcc` compilation (`gfx942`/`gfx1100`) is verified, but physical MI300X runtime validation is pending; **NVIDIA Blackwell (`B200`/`RTX 50xx`)** and **Apple Metal** remain **`UNTESTED`**.
- **Stochastic MTP `N=32`-Seed Probe:** Verifies non-collapse (`32/32` unique) only; small-sample `N=32` Wilson CI (`~7.7%` SE) is not a high-power distribution equivalence proof.

### `v2.3.0` 7-Model Multi-Architecture Reference Baseline ([full raw JSON ledger](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v230-2026-12-03/SUMMARY.md))

Verified on **RTX 3050 Ti 4 GiB (PCIe Gen3 ×4 ~3.2 GB/s)** + **Intel Core i5-11300H (4P/8T, AVX-512 VNNI)** + **32 GiB DDR4** (equal-quality greedy `temperature=0, seed=42`):

| Architecture Class | Model (Size) | Placement & Key Flags | Decode / Throughput | Prefill | Peak VRAM | Greedy Parity |
|---|---|---|---:|---:|---:|:---:|
| **Embedding** | `nomic-embed-text-v1.5.Q8_0` (139 MiB, `nomic-bert`) | Full-GPU `ngl=13/12`, auto `--embeddings --pooling mean` | **133.0 req/s** (`7.52 ms`, CPU `41.12 req/s`) | — (`dim=768`) | 600 MiB | N/A |
| **Pure-Recurrent** | `rwkv7-1.5B-world-f16-q4_k` (1.25 GiB, `rwkv7`, 0 KV, `12.38 MiB` O(1) state) | Full-GPU `ngl=25/24`, `ctx=16384` | **103.05 tok/s** (IQR `0.34`) | 302.4 tok/s | 1,606 MiB | **PASS** (+cancel iso) |
| **Small Dense** | `qwen2.5-0.5b-instruct-q4_k_m` (0.46 GiB, `qwen2`, 24L) | Full-GPU `ngl=25/24` / CPU-only `ngl=0` `mmap` | **239.66** / **56.82 tok/s** | 1,288.4 tok/s (CPU) | 526 MiB (CPU) | **PASS** |
| **Attn+SWA-Dense + Vision** | `gemma-4-E4B-it-Q4_K_M` (4.64 GiB + 946 MiB `mmproj` CPU) | Tuned `ngl=42/42`, `mmap`, `--no-mmproj-offload` | **39.95 tok/s** (`--fit`: `39.91`) | **1,042.6 tok/s** | 3,498 MiB | **PASS** |
| **Hybrid-Recurrent-Dense + Vision** | `tencent_UI-Mate-9B-Q4_K_M` (5.50 GiB + 876 MiB `mmproj` CPU) | Safe `ngl=13/32` (`50.3 MiB` state) / `--fit` (`15/32`) | **8.23–8.70 tok/s** | **115.4–117.6 tok/s** | 3,236–3,522 MiB | **PASS** |
| **Attn+SWA-MoE + Vision** | `gemma-4-26B_q4_0-it` (13.45 GiB + 1.2 GiB `mmproj` CPU) | `HeteroMoe`, `ncmoe=30`, `CPU_REPACK`, `p3buf=2`, `p3=cal`, `S1`, 32K | **20.79 / 33.46 / 45.62 tok/s** (`K=8/4/2`) | 57.4 / 113.0 / 201.1 tok/s | 2,754 MiB | **PASS** (0 regression) |
| **Hybrid-Recurrent-MoE + Vision** | `Qwen3.6-35B-A3B-Q4_K_S` (18.52 GiB + 614 MiB `mmproj` CPU) | `HeteroMoe`, `ncmoe=40`, `CPU_REPACK`, `p3buf=2`, `p3=cal`, `S1`, 32K | **25.94 / 38.11 / 48.85 tok/s** (`K=8/4/2`) | 73.4 / 121.1 / 195.7 tok/s | 2,492 MiB | **PASS** (`+0.2%..+3.1%`) |

### Key Empirical Engineering Findings (Positive & Negative)
- **Dense/Hybrid `CPU_REPACK` (`--load-mode none --no-host`) — `NO-GO` for `Safe` Default:** Without MoE `P3` DMA streaming, disabling host `mmap` blocks CUDA batched prefill offload and caused a **`-19.1%` to `-60.2%` prefill regression** across `qwen2.5-0.5b` CPU (`1,288 → 820 tok/s`), `gemma-4-E4B` (`ngl=40` `750 → 486`, `ngl=42` `1,043 → 843`, CPU `171.5 → 68.3 tok/s`), and `UI-Mate-9B` (`103.8 → 46.8 tok/s`) for at most `+0.1%..+4.5%` decode change. Dense/Hybrid/Pure-SSM `Safe` mode remains on `mmap`, and `argus tune` enforces a `>= 0.85×` prefill guard.
- **Physical P-Cores (`-t 4`) vs SMT (`-t 8`) — Confirmed `GO`:** Defaulting decode threads to physical cores beat SMT across every non-MoE model (`gemma-4-E4B` `+11.2%`, `UI-Mate-9B` `+44.2%`, `qwen2.5-0.5b` `+47.5%`, `rwkv7-1.5B` CPU **`7.1×`**).
- **Partial-GPU `ARGUS_RS_GPU_OPT=1` (`UI-Mate-9B` `ngl=13/32`):** Neutral on decode (`8.28` vs `8.23 tok/s`) and `-10%` slower on prefill (`103.8` vs `115.4 tok/s`); kept disabled on Partial-GPU Hybrid-Dense models.
- **Native Shutdown Reliability:** Explicit `argus_kv_shutdown()` / `argus_expert_cache_shutdown()` + single-`SIGTERM` process-group signaling + `KillMode=mixed` cut shutdown from `>25.4 s` / `13.45 s + coredump` to **`0.79–1.93 s` (`0` coredumps)**.
- **MoE P3 Prefill & Noise Disclosure ([v2.2.1 ledger](https://github.com/Zwannfrederick/argus/blob/main/docs/measurements/v221-2026-12-03/README.md)):** Uncalibrated clean installs retain single-pass coalesced P3 gains (`~1.7×–1.9×` at `>=512` tokens via safe fallback); local fingerprint calibration (`p3_profiles.json`) achieved `1.01×–2.10×` (Gemma 4 26B) and `1.06×–3.44×` (Qwen 3.6 35B) across 24/24 measured points (`430–3,661` tokens). Closed-mode `<1.5%` instrumentation perturbation remains `NOISE_LIMITED_CANNOT_PROVE_1_5PCT` under live-desktop thermal drift (`80–81.4°C`).

---

## Architecture

```mermaid
flowchart LR
    UI["Embedded Bare WebUI<br/>(HTML/JS, capability-gated)"] --> D
    CLI["argus CLI (17 commands)<br/>tune · bench · doctor · plan · waybar"] --> D
    OAI["OpenAI Clients<br/>(/v1/* scoped + arch-gated)"] --> D
    SDK["Python SDK<br/>(argus_cache.ArgusClient, stdlib)"] --> D

    subgraph Rust["Rust Control Plane (~12 MiB RSS, Zero Python)"]
        D["argusd (Axum HTTP/SSE + flock singleton)<br/>backend.key Isolation · Cache · Queue · Rollback"]
        C["argus-core<br/>ModelCapabilities · hw_discovery · Universal PlacementPlan<br/>CalibrationStore · Multi-LoRA"]
        D --- C
    end

    D <-->|"HTTP / SSE (Zero-FFI boundary)"| S

    subgraph Cpp["C++ / CUDA / Vulkan / HIP Data Plane (llama-server + libargus)"]
        S["llama-server (1579b02 + argus.patch)<br/>qwen4exp · PLE Lazy · Explicit Shutdown · Native VoC · Opt-In MTP · Multi-LoRA"]
        K["libargus Kernels (Backend HAL)<br/>P3 Async DMA (MoE) · K1/S1 Tiered KV · Dense+MoE Dynamic RAM<br/>Hetero Overlap · Level-1/2 Dense+MoE Profiler"]
        S --- K
    end
```

---

## Quick Start

### 1. Build & Install Native Rust Binaries (Optional systemd + Waybar)

```bash
git clone https://github.com/Zwannfrederick/argus.git
cd argus
./scripts/install_argus.sh
# Optional user systemd service (single argusd.service, KillMode=mixed):
ARGUS_INSTALL_SYSTEMD=1 ./scripts/install_argus.sh
```

### 2. Build `llama-server` with `libargus`

Use [`scripts/build_backend.sh`](https://github.com/Zwannfrederick/argus/blob/main/scripts/build_backend.sh) with `--profile portable` (AVX2 baseline, AVX-512 OFF, multi-arch CUDA `75;80;86;89`, emits `argus_build_fingerprint.json`) or `--profile native` (local machine optimized), targeting pinned `llama.cpp` revision `1579b02545274244eb159d204218d8dfab37baf0`:

```bash
# Distributable AVX2 portable release build:
bash scripts/build_backend.sh cuda --profile portable

# Local hardware-optimized build (-DGGML_NATIVE=ON):
bash scripts/build_backend.sh auto --profile native
```

### 3. Diagnose, Plan, Auto-Tune, Start, and Benchmark

```bash
argus doctor                                  # CPU topology, root-port PCIe ceiling, GPUs, PSI, model & calibration
argus inspect model.gguf                      # Composable ModelCapabilities (Dense/MoE/Hybrid/SSM/Embedding/Vision)
argus plan --model model.gguf --num-ctx auto --kv-cache-type auto  # Safe auto context/KV + pre-launch memory refusal
argus tune --model model.gguf --mode fast     # Quality-preserving DDR/PCIe + candidate calibration -> calibration_store.json
argus start --model model.gguf --num-ctx auto --wait               # Start argusd + supervised llama-server with rollback on failure
argus bench --check-parity                    # Architecture-aware chat/embeddings/MoE benchmark + greedy parity
argus bench --share --model model.gguf        # One-command hardware benchmark + anonymous JSON/Markdown report
argus status --waybar                         # Pure-Rust Waybar JSON status (D3cold-safe, zero Python/jq)
argus chat                                    # Interactive terminal chat
argus web                                     # Open embedded bare WebUI (http://127.0.0.1:8090)
```

### Share Real-World Hardware Benchmarks (Community Data)

Run a single command on your machine to measure CPU/DDR/GPU/PCIe topology and inference throughput, then paste the anonymized report into [GitHub Discussions](https://github.com/Zwannfrederick/argus/discussions):

```bash
# Standalone one-command run (auto-plans & launches an isolated temporary llama-server, then cleans up):
argus bench --share --model /path/to/model.gguf

# Against an already-running argusd daemon:
argus bench --share

# Raw JSON only (stdout, ideal for piping) or hardware + DDR probe without a model:
argus bench --share --model /path/to/model.gguf --json > report.json
argus bench --share --hardware-only --markdown
```

> **Privacy (local-only, zero telemetry upload):** Nothing is sent over the network. The `argus.hardware_report.v1` allow-list strips file paths (basename only), usernames, hostnames, IPs, PCI bus IDs, host fingerprints, API tokens, and prompt/output text.

### Thin Python SDK (Optional, Zero Dependencies)

```bash
pip install argus-cache
```

```python
from argus_cache import ArgusClient

client = ArgusClient("http://127.0.0.1:8090")
st = client.status()
print(st["model_capabilities"]["architecture_class"], st["vram"])

for event in client.chat_stream(
    [{"role": "user", "content": "Summarize how PCIe Gen3 x4 limits hybrid LLM prefill."}],
    routing="auto",
):
    if event.event == "token":
        print(event.data["text"], end="", flush=True)
```

---

## Core Features

| Area | Capabilities |
|---|---|
| **Model Capability Detection** | Composable GGUF inspection (`AttentionTopology`, O(1) `RecurrentTopology`, `ExpertTopology`, `EmbeddingCapability`, `VisionCapability`, `QuantInventory`, `DetectionConfidence`) with zero hardcoded family lists and automatic `--fit` fallback on unknown architectures. |
| **Universal Placement & Auto Memory** | Unified `FullGpu`, `PartialGpu` (`-ngl k`), `CpuOnly`, `HeteroMoe`, and `UnknownUpstreamFit` policies; opt-in `--num-ctx auto` / `--kv-cache-type auto` (no silent lossy downgrade) + pre-launch `memory_fit_preflight` refusal; 4 VRAM profiles (`balanced`, `decode`, `prefill`, `coexist`); `mmproj` CPU fallback (`--no-mmproj-offload`); `--no-vision`; `--device auto|gpu|cpu`; auto `--embeddings --pooling`. |
| **Hardware Auto-Tuner & Cache** | `argus tune` (`safe`, `fast`, `comprehensive`; quality-preserving `exact` default) with 64 MiB DDR bandwidth probe, parent PCIe root-port link clamping, RAII ephemeral server teardown, swap/thermal/noise/prefill-regression gates, and 10-field composite-key `calibration_store.json` (`.corrupt.<ts>` recovery). |
| **MoE Acceleration Modules** | Double-buffered async `P3` DMA prefill (`ARGUS_P3_COALESCE=1`, 2-thread `Q4_0_8x8` / `Q4_K_8x8` un-repack), `K1`/`S1` tiered KV mirror, offline KV evidence verifier (`scripts/compare_kv_tiers.py`), per-request `moe_top_k` / `moe_top_k_layers`, and Native C++ VoC (`ARGUS_VOC_DIR`) — strictly gated off on non-MoE models (`HTTP 400`). |
| **WebUI, OpenAI Gateway & Ops** | Scoped `/v1/*` API (`docs/openai-compatibility.md`), ephemeral `0600` `backend.key` isolation (`401` on bypass), memory-only local PDF/XLSX/DOCX bounded chat (`docs/LOCAL_DOCUMENT_CHAT.md`), native OpenAI function-calling `web_search` + SSRF-hardened `web_fetch` (isolated from document turns), GGUF-verified Multi-LoRA hot-swap with KV invalidation, OS `flock` singleton, clean `<2s` shutdown (`KillMode=mixed`), and native Waybar JSON. |

---

## Key Runtime Knobs

| Knob | Default | Purpose |
|---|---|---|
| `ARGUS_AUTO` | `1` (MoE) / `0` (Dense/SSM) | Enables `K1`/`S1` tiered KV, `P3` prefill, hetero overlap, and elastic RAM watchdog on heterogeneous MoE plans. |
| `ARGUS_P3_COALESCE` | `1` (ON) | Coalesces multi-ubatch P3 DMA passes into single-pass layer-major prefill (`0` disables). |
| `ARGUS_P3_BUFFERS` | `auto` | `1` (sync) or `2` (double-buffered async DMA with on-demand `slot[1]`). |
| `ARGUS_P3_UNREPACK_THREADS` | `2` (4+ cores) | Parallel CPU strip un-repack threads (`1` or `2`) inside the P3 DMA worker. |
| `ARGUS_RS_GPU_OPT` | unset | Opt-in GPU recurrent-state placement toggle for hybrid SSM/DeltaNet models (`1` / `0`). |
| `ARGUS_IDX_GPU_OPT` | `1` (ON) | Budget-gated GPU offload for Qwen4 QSA Indexer (`mem_idx`) under `-nkvo` (`0` preserves bit-exact CPU fallback). |
| `ARGUS_HEA_PARALLEL` | `1` (ON) | Enables Parallel Heterogeneous Exact Attention (concurrent GPU S1 + CPU K1 + GPU FP32 LSE merge) during KV overflow (`0` forces serial S1/K1). |
| `ARGUS_VOC_DIR` / `--argus-voc-dir` | unset | Trusted startup directory containing VoC calibration files for Native C++ MoE routing. |
| `ARGUS_ADAPTIVE_MTP` | `0` (OFF) | Opt-in calibrated Adaptive MTP (`n=1..2` for single-layer heads, verification-time + effective `tok/s` net-benefit controller); R2/R3 (`>=10 GiB` VRAM) only. |
| `ARGUS_MTP_ALLOW_LOW_K` | `0` (OFF) | Experimental override allowing MTP when `moe_top_k < K_default` (blocked by default due to logit distribution shift). |
| `ARGUS_CUDA_GRAPH_EXT` | `0` (OFF) | Opt-in CUDA Graph capture for `libargus` S1 & `tier_append` ops (default OFF on 4 GiB hetero decode). |
| `ARGUS_DECODE_PROFILE` | `0` (OFF) | `1`: decode host + async CUDA event breakdown (`argus profile`); `2`: adds Dense `GGML_OP_MUL_MAT` (`cpu_mm_compute_ms`) & MoE `MUL_MAT_ID` + `lm_head`/`logits_d2h`/`sample_ms`. |
| `ARGUS_EXPERT_STATS` / `ARGUS_EXPERT_TRACE` | `0` / unset | Opt-in router-level MoE expert counters (`GET /argus/expert-stats`) and binary `ARGETRC` v1 trace for `argus replay`. |

---

## Verification

```bash
# Rust control plane: formatting, strict clippy, unit/golden/daemon/OpenAI integration tests
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml

# WebUI Markdown XSS suite, KV evidence comparator self-test & Python SDK / packaging hygiene tests
node tests/webui_markdown_xss.test.mjs
python3 scripts/compare_kv_tiers.py --self-test
pytest -q --ignore=tests/test_native_libargus.py

# Native CUDA kernels, K1/S1/C1, Q4_0/Q4_K un-repack & Native VoC tests
ARGUS_TEST_CUDA=1 ARGUS_LLAMA_CPP_DIR=/path/to/llama.cpp ARGUS_LLAMA_BUILD=build-cuda \
  ARGUS_TEST_GGUF=/path/to/stories15M.gguf ARGUS_TEST_QUANT_GGUF=/path/to/qwen2.5-0.5b.gguf \
  pytest -v tests/test_native_libargus.py
```

## Support & Community

ARGUS is an independent, experimental open-source project maintained in my spare time. Bug reports, reproducible benchmarks, and contributions are welcome. Support is provided on a best-effort basis, with no guaranteed response times. Please use [GitHub Issues](https://github.com/Zwannfrederick/argus/issues) or [Discussions](https://github.com/Zwannfrederick/argus/discussions) rather than private messages.

## License

Apache 2.0 — see [LICENSE](https://github.com/Zwannfrederick/argus/blob/main/LICENSE).
