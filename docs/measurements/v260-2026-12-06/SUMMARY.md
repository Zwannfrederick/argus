# ARGUS v2.6.0 Hardware Validation & HEA Measurement Ledger (2026-12-06)

**Test System:** Intel Core i5-11300H (4P/8T, AVX-512 VNNI) · NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GiB GDDR6, PCIe Gen3 ×4) · 32 GiB DDR4 · Arch Linux · Upstream `llama.cpp` pinned at `1579b02545274244eb159d204218d8dfab37baf0`.

**Scope:** Controlled physical RTX 3050 Ti validation of **P0** (Qwen4 QSA Indexer `mem_idx` GPU offload fix), **P1** (Parallel Heterogeneous Exact Attention + GPU LSE merge), **P2** (Adaptive HEA Cost Model + Dense VRAM opportunity-cost planner), **P3** (8-policy Mixed-Precision KV research — verdict **`NO-GO`**), and **Repository Consolidation** (archive tags preserved; zero non-`main` branches).

> **Discipline & Reporting Rules:** Every run separates **Allocated Context (`-c`)** from **Measured Prompt Tokens**, separates **Cold** from **Warm Median ± Stdev** repeats, reports `s1_split_calls` explicitly (never claiming split wins when `s1_split_calls == 0`), and records honest NO-GO findings.

---

## 1. P0 — Qwen4 Hybrid QSA Indexer (`mem_idx`) GPU Offload Fix (`GO`)

### Root Cause
Profiling `Qwen4-35B-A3B` under `-nkvo` with `ARGUS_DECODE_PROFILE=2` and `-lv 4` showed that DeltaNet recurrent state (`mem_recr`, `63.09 MiB`) was **already GPU-resident** (`CUDA0`). The actual `v2.5.0` regression (`22.21 → 5.93–9.90 tok/s`) came from `llama-memory-hybrid-idx.cpp:69` passing raw `offload=false` to `mem_idx` (the QSA sparse indexer KV cache: `80 MiB` @ 16K `f16`, `160 MiB` @ 32K `f16`), placing `mem_idx` in CPU RAM and forcing `ggml_backend_sched` to copy **`164,172.5 KiB/tok` (16K)** and **`328,012.5 KiB/tok` (32K)** H2D over PCIe Gen3 ×4 per decode token (`122` graph splits/tok).

### Fix (`4105e1c`)
- `llama-memory-hybrid-idx.cpp`: budget-gated GPU `offload_idx` when `argus_kv_managed()` and `ARGUS_IDX_GPU_OPT != "0"` (UMA-safe, preserves `cfg.vram_margin + 384 MiB` cushion, automatic CPU fallback if VRAM is insufficient). DeltaNet `mem_recr` left untouched.
- `llama-kv-cache.cpp`: suppressed spurious `"ARGUS KV disabled (MLA is unsupported)"` warning when `offload == true`.

### Verified RTX 3050 Ti Measurements (`Qwen4-35B-A3B`, `ncmoe=40`, `lazy_mode=on`, MTP OFF, `f16` KV)

| Arm | Allocated `-c` | Prompt / Pred | Cold (`tok/s`) | Warm Median (`tok/s`) | TTFT (`ms`) | H2D (`KiB/tok`) | Graph Splits/tok | Peak VRAM | Parity / Notes |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Stock GPU KV (`ARGUS_AUTO=0`) | `16,384` | `54 / 48` | `18.18` | `21.50` | `1,181.6` | `2,577.5` (`1.90 ms`) | `82` | `3,408 MiB` | `f3f220e2e06c4c0e` |
| Frozen `v2.5.0` (`-nkvo`) | `16,384` | `54 / 48` | `6.56` | `9.90` | `1,064.0` | `164,172.5` (`57.10 ms`) | `122` | `3,330 MiB` | `de41da98341f5f41` |
| **New ARGUS P0 (`-nkvo`)** | `16,384` | `54 / 48` | `17.85` | **`23.42`** (**`2.37×`** vs v2.5.0) | **`729.4`** (`-38%`) | **`337.5`** (**`486×` less**) | **`82`** | `3,398 MiB` | `CUDA0 KV=80 MiB`, `mirror=16,384/16,384` |
| P0 Fallback (`ARGUS_IDX_GPU_OPT=0`) | `16,384` | `54 / 48` | `8.16` | `10.07` | `1,068.2` | `164,172.5` | `122` | `3,330 MiB` | Bit-exact match `de41da98341f5f41` |
| Stock GPU KV (`ARGUS_AUTO=0`) | `32,768` | `38 / 48` | — | **OOM (load fail)** | — | — | — | `2,718 MiB` | Cannot load on 4 GB VRAM |
| Frozen `v2.5.0` (`-nkvo`) | `32,768` | `38–70 / 48` | `0.87` | `5.93` (warm v2.5.0) | — | `328,012.5` (`320.3 MiB/tok`) | `122` | `3,584–3,620 MiB` | PCIe H2D bottleneck |
| **New ARGUS P0 (`-nkvo`)** | `32,768` | `54 / 48` | `17.58` | **`22.94`** (**`3.87×`** vs v2.5.0) | **`728.5`** | **`337.5`** (**`972×` less**) | **`82`** | `3,596 MiB` | `CUDA0 KV=160 MiB`, `mirror=20,992/32,768` |

- **State Integrity Verified:** `-np 2` concurrent sequence isolation (`ALPHA-7139` / `OMEGA-4826`, zero cross-leakage, deterministic reset), `--context-shift` graceful refusal + truncation recovery (`'42'`), and `21/21` `test_native_libargus.py` CUDA tests PASS.

---

## 2. P1 — Parallel Heterogeneous Exact Attention & GPU LSE Merge (`GO`)

### Design (`3a2f7db`)
- Eliminates the serial GPU→CPU `prior` dependency in `ggml_kv_tiers.cpp`: when `mirror_cells < n_kv` (real overflow), CPU K1 computes unnormalized partials (`argus_ggml_decode_partials_cpu`) **concurrently** with GPU `decode_partials + reduce_partials` pre-launched asynchronously by `ggml_backend_sched`'s existing `hetero_overlap` (extended to pre-copy ready `GGML_TENSOR_FLAG_INPUT` tensors like `kq_mask` on the first split layer so 100% of split layers overlap).
- New CUDA kernel `merge_two_partials` (`argus_kind_merge_partials`, `ggml_split_attention.cu`) performs numerically stable FP32 log-sum-exp reduction directly in VRAM (including optional attention sinks), eliminating the `out` H2D copy.
- Dedicated async CUDA event profiler buckets (`hea_gpu_pre_hw_ms`, `hea_cpu_paired_ms`, `hea_overlap_upper_bound_ms`, `hea_overlap_launches_per_tok`, `hea_merge_hw_ms`) isolate attention overlap from MoE shared-expert overlap.
- **Exactness (`test_ggml_split_attention.cpp`):** All 6 parallel HEA test shapes (F16, Q8_0, Q4_0, multi-token batches, masked host tail, single-chunk host block, attention sinks) match `float64` reference within **`4.89e-8` to `4.66e-7`** (`max_vs_serial = 1.19e-7`). End-to-end `test_kv_tiers_match_stock_through_decode_crop_and_restore[f16/q8_0/q4_0-split]` PASS.

### Real Overflow Proof (`s1_split_calls > 0` on RTX 3050 Ti)

#### A. Clean Dense Control (`qwen2.5-0.5b-instruct-q4_k_m`, `-c 16384`, `12,074` prompt tok, `s1_split=120–168`, `24.0/24` layers overlapped)

| KV Type & GPU Mirror | Serial S1/K1 (`tok/s`) | **Parallel HEA (`tok/s`)** | Gain vs Serial | `hea_gpu` (`ms`) | `hea_cpu` (`ms`) | `hea_ov` (`ms`) | `merge` (`ms`) | Greedy Hash |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `f16` `0%` (`0`, K1-only) | `58.72 ± 3.64` | — | baseline | — | — | — | — | `191dafaf40f2cd91` |
| `f16` `27%` (`3,328/12,288`) | `60.66 ± 1.99` | **`66.94 ± 1.44`** | **`+10.4%`** | `1.269` | `8.792` | `1.269` (100% GPU) | `0.183` | `191dafaf40f2cd91` |
| `f16` `52%` (`6,400/12,288`) | `76.37 ± 1.06` | **`86.84 ± 3.96`** | **`+13.7%`** | `1.336` | `5.409` | `1.336` (100% GPU) | `0.146` | `191dafaf40f2cd91` |
| `f16` `77%` (`9,472/12,288`) | `99.80 ± 3.17` | **`111.32 ± 1.85`** | **`+11.5%`** | `1.471` | `2.924` | `1.471` (100% GPU) | `0.137` | `191dafaf40f2cd91` |
| **`f16` `87.5%` (`10,752/12,288`)** | `107.37 ± 3.94` | **`133.26 ± 5.95`** | **`+24.1%`** | **`1.710`** | **`1.641`** | **`1.535`** (balanced) | `0.148` | `191dafaf40f2cd91` |
| `f16` `91.7%` (`11,264/12,288`) | `115.37 ± 2.29` | **`135.41 ± 0.91`** | **`+17.4%`** | `1.707` | `1.115` | `1.108` (99.4% CPU) | `0.180` | `191dafaf40f2cd91` |
| `f16` `97.9%` (`12,032/12,288`) | `124.98 ± 0.56` | **`134.56 ± 1.08`** | **`+7.7%`** | `1.735` | `0.404` | `0.404` (100% CPU) | `0.180` | `191dafaf40f2cd91` |
| **`f16` `100%` (`16,384`, GPU-only)** | — | **`164.43 ± 0.14`** | **GPU-only wins** | `0` | `0` | `0` (zero split) | `0` | `191dafaf40f2cd91` |
| `q8_0` `50%` (`6,656/12,288`) | `71.31 ± 1.86` | **`81.03 ± 1.52`** | **`+13.6%`** | `2.211` | `5.634` | `2.211` (100% GPU) | `0.143` | bit-exact |
| `q8_0` `85%` (`11,008/12,288`) | `101.30 ± 3.45` | **`118.76 ± 1.88`** | **`+17.2%`** | `2.501` | `1.401` | `1.400` (99.9% CPU) | `0.184` | bit-exact |
| `q4_0` `50%` (`7,424/12,288`) | `73.50 ± 0.12` | **`88.38 ± 1.94`** | **`+20.2%`** | `2.347` | `4.959` | `2.347` (100% GPU) | `0.136` | bit-exact |
| `q4_0` `85%` (`11,776/12,288`) | `104.62 ± 0.50` | **`115.34 ± 0.22`** | **`+10.2%`** | `2.653` | `0.923` | `0.923` (100% CPU) | `0.176` | bit-exact |

#### B. Natural 4 GB VRAM Overflow on MoE (`gemma-4-26B_q4_0-it`, `-c 131072 -ctk f16 -ctv f16`, `CPU_REPACK`, `75,160` prompt tok, `mirror=45,312/131,072`, `s1_split=55`)

| Arm | Warm Median (`tok/s`) | Peak Unthrottled | `d2h_sync` (`ms/tok`) | `hea_gpu` / `hea_ov` (`ms`) | `merge` (`ms`) | Splits/tok | D2H (`KiB/tok`) | Peak VRAM / Temp | Hash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Serial S1/K1 (`ARGUS_HEA_PARALLEL=0`) | `11.17 ± 0.28` | `11.44` | `16.316` | `0.000 / 0.000` | `0.000` | `82.0` | `652.5` | `3,594 MiB` / `83°C` | `3942c596df757931` |
| **Parallel HEA (`ARGUS_HEA_PARALLEL=1`)** | **`11.66 ± 0.94`** (`+4.4%`) | **`11.83`** (`+5.9%`) | **`6.683`** (**`-9.63 ms`**) | **`8.996 / 8.996`** (**5/5 layers, 100%**) | **`0.141`** | **`72.0`** (`-10`) | **`491.9`** (`-161`) | `3,590 MiB` / `85°C` | `3942c596df757931` |

*Honest Hardware Finding:* On a thermally constrained laptop (85°C shared CPU+GPU heatpipe/TDP), running GPU S1 simultaneously with 41 ms CPU K1 can induce a ~5 ms CPU frequency dip, moderating the `-9.63 ms` overlap savings into `+4.4%–5.9%` net end-to-end gain on 30-layer MoE; on cooler/attention-dominated workloads (`58–63°C`), full **`+10.4%` to `+24.1%`** end-to-end speedups materialize.

---

## 3. P2 — Adaptive Bandwidth-Balanced HEA Cost Model & VRAM Opportunity-Cost Planner (`GO`)

### Empirical Findings (`8873141`)
1. **Measured Effective Attention Bandwidths (RTX 3050 Ti + i5-11300H):** `B_gpu_eff ≈ 219 GB/s` (F16, `~45 µs/layer` launch floor), `B_cpu_eff ≈ 12.2 GB/s` (`~18×` ratio); quantized GPU dequantization scales effective GPU throughput (`Q8_0 ≈ 0.62×`, `Q4_0 ≈ 0.55×`), shifting equilibrium $G^*$ from `~87.5%` (F16) to `~72–75%` (Q4_0/Q8_0).
2. **Asymmetric Bandwidth Cliff (Verified Empirically):** Intentionally trimming `gpu_cells` below already-resident `mirror_cells` (`12,032 → 10,240` F16; `11,776 → 8,704` Q4_0) **regressed decode by `-9.5%` (F16) and `-6.4%` (Q4_0)** because undershooting $G^*$ incurs an `18×` steeper CPU penalty than overshooting on GPU. Therefore `argus_hea_planner.h` **always utilizes 100% of resident `mirror_cells`** in overflow (and **NEVER spills GPU-fitting KV** — `164.43 tok/s` GPU-only beats every split by `+21.4%`), dynamically choosing between `gpu_only`, `parallel_hea`, `serial_s1`, and `cpu_k1` via cost comparison + online EMA bandwidth observation while exposing `hea_equilibrium_cells` as telemetry.
3. **Dense Partial-GPU VRAM Opportunity Cost (`rust/crates/argus-core/src/planner/dense.rs`):** On `tencent_UI-Mate-9B-Q4_K_M` (`32K f16`, 4 GB VRAM), trading full allocated KV VRAM (`-ngl 14`, GPU KV) for **+4 dense GPU layers** (`-ngl 18`, TieredHostMirror + S1 hot cushion + Parallel HEA) yielded:
   - Short prompt (`512` tok): `8.26 → 9.96 tok/s` (**`+20.6%`**), TTFT `1,785 → 1,518 ms` (**`-15.0%`**), `mirror=3,072/32,768`, `3,590 MiB` VRAM.
   - Long prompt (`7,904` tok, real overflow `s1_split=30`): `6.81 → 10.52 tok/s` (**`+54.5%` / `1.54×`** vs GPU KV; `10.45 tok/s` frozen v2.5.0 serial), TTFT `22.94 → 19.65 s` (**`-14.4%`**), `hea_ov = 0.725 ms` (94.4% GPU hidden), `3,582 MiB` VRAM, bit-exact hash `edb69315b677724a`.
4. **Phase-Sharing Preservation (`gemma-4-26B` `131K q4_0`, `15,389` prompt tok, `CPU_REPACK`):**
   - Stock `llama.cpp` (`ARGUS_AUTO=0`, `-nkvo`): `8.71 tok/s`, TTFT `295.74 s`, `177,964.5 KiB/tok` H2D.
   - Frozen `v2.5.0`: `19.54 ± 1.25 tok/s`, TTFT `26.45 s`, `131,072/131,072` mirror, `3,366 MiB` VRAM, hash `b72b9cf6c4586411`.
   - **New ARGUS `v2.6.0`:** **`19.29 ± 1.41 tok/s`** (`2.21×` vs Stock), TTFT **`23.80–28.48 s`** (`10.4×` vs Stock `-nkvo`), **`131,072/131,072` mirror**, `3,366 MiB` VRAM, **bit-exact hash `b72b9cf6c4586411`**.
   - **256K (`262,144`) `q4_0` Capacity Check:** Boots and runs on 4 GB RTX 3050 Ti (`mirror=29,440/262,144`, `21.29 ± 0.16 tok/s` warm decode, `3,588 MiB` VRAM; prefill falls back cleanly to CPU `289.9 s` once the 256K mask leaves `<408 MiB` for P3).

---

## 4. P3 — Mixed-Precision KV Research (`NO-GO` — Not Integrated)

Evaluated all 8 policies via exact GGML block round-trip on live F16 KV states (`Qwen2.5-0.5B` and `Gemma 4 E4B` across 3-depth needle retrieval `10%/50%/90%` at `~5.3K` tok + long-context-prefixed math/code/reasoning) plus live RTX 3050 Ti speed/VRAM checks on `Gemma 4 26B 64K`.

### Full-Vocabulary Logit, KL Divergence & Accuracy (`Gemma 4 E4B`, 7 tasks)

| Policy | Rel KV Size | Mean $L_\infty$ | Mean $L_2$ | Mean KL (`F16 \|\| Pol`) | Top-1 | Needle (10/50/90%) | M/C/R | ExactGen vs F16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `f16` (reference) | `100.0%` | `0.0000` | `0.00000` | `0.000000` | `7/7` | `3/3` | `3/4` | `7/7` |
| **`q8_0` (native)** | **`53.1%`** | **`0.6665`** | **`0.16947`** | **`0.000502`** | **`7/7`** | **`3/3`** | **`3/4`** | **`7/7`** |
| `q4_0` (native) | `28.1%` | `2.3984` | `0.60622` | `0.013550` | `7/7` | `3/3` | `3/4` | `5/7` |
| `f16_sink64_q4` | `29.8%` | `2.1222` | `0.58728` | `0.005934` | `7/7` | **`2/3`** | `3/4` | **`4/7`** |
| `q4_f16_recent256` | `63.5%` | `0.9835` | `0.29822` | `0.000165` | `7/7` | `3/3` | `3/4` | `6/7` |
| `f16_sink64_q4_recent256` | `65.2%` | `0.7987` | `0.21900` | `0.002133` | **`6/7`** | `3/3` | `3/4` | `6/7` |
| `layer_sensitive_edges` | `73.7%` | `1.1249` | `0.33194` | `0.000368` | `7/7` | `3/3` | `3/4` | `7/7` |
| `asym_q8k_q4v` (native) | `40.6%` | `2.1609` | `0.61673` | `0.002682` | `7/7` | `2/3` | `3/4` | `5/7` |

*(On `Qwen2.5-0.5B` without Hadamard rotation: `q4_0` collapsed to `KL=3.055, M/C/R=0/4`, `f16_sink64_q4` still degraded to `KL=0.802, M/C/R=1/4`, whereas native `q8_0` (`53.1%`, `KL=0.0033, 4/4 M/C/R`) and native `asym_q8k_q4v` (`40.6%`, `KL=0.0043, 4/4 M/C/R, 5/7 ExactGen`) dominated all custom mixed-cell policies.)*

### Live RTX 3050 Ti Speed & VRAM (`Gemma 4 26B 64K`, `15.4K` prompt, `CPU_REPACK`)

| Codec | KV Mirror (`65,536/65,536`) | `p3_bufs` | TTFT (`s`) | Warm Decode (`tok/s`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `f16` | `1,280.0 MiB` | `1` | `33.31` | `21.22 ± 0.38` | `3,664 MiB` |
| **`q8_0` (native)** | **`680.0 MiB`** | **`2`** | **`22.77`** (`-31.6%`) | **`20.09 ± 0.04`** | **`3,462 MiB`** |
| `q8_0 K / q4_0 V` (native) | `520.0 MiB` | `2` | `21.36` | `19.39 ± 0.30` | `3,232 MiB` |
| `q4_0` (native) | `360.0 MiB` | `2` | `21.11` | `19.39 ± 1.46` | `3,052 MiB` |

**Decision (`NO-GO`):** Cell-level mixed precision (`sink`/`recent`/`layer-sensitive`) is strictly Pareto-dominated by native `q8_0` (and native `-ctk q8_0 -ctv q4_0` on non-shared-KV architectures) while adding inner-loop branch divergence, ring-buffer re-quantization complexity, and `ggml_flash_attn_ext` incompatibility. Zero speculative P3 code was added to the runtime.

---

## 5. Repository Consolidation & Archive Tags

All non-`main` local and remote branches were audited, verified, integrated or archived, and removed:
- **Merged to `main`:** `docs/pypi-onboarding` (`4ad81d6`), `experiment/kat-voc-paired-risk` (`9d848ce` / `122b45f`), `experiment/webui-stream-navigation` (`a094582` / `c0a68a9`).
- **Archived via annotated tags (pushed & verified remotely before branch deletion):**
  - `archive/experiment-qwen4-mtp-upstream` → `7b7a194711588c4f281fdd94bbd20eaa01128c91` (recover with `git checkout -b restore-mtp archive/experiment-qwen4-mtp-upstream`)
  - `archive/plan-local-documents` → `865a114a21fe4066bf065c79849623e2fced0376` (recover with `git checkout -b restore-plan archive/plan-local-documents`)
- **Superseded & deleted:** `experiment/auto-memory-config`, `experiment/auto-memory-fit`, `experiment/kv-tier-evidence`, `experiment/local-documents` (already merged/evaluated in `v2.5.0`).
