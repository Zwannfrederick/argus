# ARGUS v2.4.0 Phase III — Release Hardening & Compatibility Matrix

- **Date:** 2026-12-04
- **Branch / Base:** `main` (unpushed, uncommitted working tree over `v2.3.0` tag `2e3058f`; `v2.3.0` & `scratch/llama.cpp-next` untouched; package versions remain `2.3.0` pending explicit release approval)
- **Pinned Upstream `llama.cpp`:** `1579b02545274244eb159d204218d8dfab37baf0` (`v1.1.1` / `b12977`)
- **Colab Spend in Phase III:** **`0.00 CU`** (zero new Colab sessions launched; user's `g4diag3b` & AI Research repo untouched)
- **Linked Raw Ledgers:**
  - Phase I (RTX 3050 Ti 4 GB + CPU + Intel Vulkan + ROCm `hipcc` compile): [docs/measurements/v240-2026-12-04/SUMMARY.md](../v240-2026-12-04/SUMMARY.md)
  - Phase II (A100 40 GB + L4 24 GB + T4 16 GB real 3-shard Qwen4-35B-A3B): [docs/measurements/v240-phase2-2026-12-04/REPORT.md](../v240-phase2-2026-12-04/REPORT.md)
  - AMD MI300X Plan & Harness: [docs/plans/rocm-mi300x-validation-plan.md](../../plans/rocm-mi300x-validation-plan.md) · [scripts/rocm_headless_bench.sh](../../../scripts/rocm_headless_bench.sh)
  - Post-Reboot Local P3 Runner: [scripts/p3_local_qwen4_verify.py](../../../scripts/p3_local_qwen4_verify.py)

---

## 1. Backend Compatibility & Verification Matrix (P4)

| Backend / Target | Regimes | Compilation | Automated Tests | Real Physical Hardware Evidence | Release Status Label |
|---|---|---|---|---|---|
| **NVIDIA CUDA — R1 (4 GB Discrete)** | `R1` | `[DOĞRULANDI]` `nvcc` SM86 | **`20/20` CUDA native PASS** (`81.15s`, driver `620.85.02`, CUDA `13.5`) | RTX 3050 Ti 4 GB: **Real 3-shard Qwen4-35B-A3B** `4K` (`16.97–17.30 tok/s`, `2,980 MiB` VRAM) & `16K` (`20.39–20.83 tok/s`, `3,064 MiB` VRAM, `730 MiB` free, PLE SSD lazy verified, cancel OK, `0.465s` shutdown); Gemma 4 26B (`22.75/36.25/50.81 tok/s`, `+8.3%..+11.4%` vs v2.3.0); Qwen 3.6 35B (`29.71/41.27/54.65 tok/s`, `+8.3%..+14.5%` vs v2.3.0) | **VERIFIED (R1 CUDA)** |
| **NVIDIA CUDA — R2 (16 GB Partial)** | `R2` | `[DOĞRULANDI]` SM75/89 | `44/44` Rust + T4 admission guard tests | Tesla T4 16 GB (`12 GiB` RAM, `Swap=0`): real 3-shard Qwen4 `ncmoe=16, kv=GPU` (`13.73 tok/s`, `+11.5%` & `-824 MiB` vs `-nkvo`); L4 24 GB R2 `ncmoe=40→0` sweep (`23.1×` pp4k) | **VERIFIED (R2 CUDA)** |
| **NVIDIA CUDA — R3 (24–40 GB Full-GPU)** | `R3` | `[DOĞRULANDI]` SM80/89 | `44/44` Rust + C++ MTP unit tests | A100 40 GB (`98.07 tok/s`, `0.995×` stock, `+0.07%` VRAM err, `55K` ctx, `-np 4` cancel iso) & L4 24 GB (`54.68 tok/s`, `1.07×` dec, `1.48×` pp2k, `27.6K` ctx, `-np 4` cancel iso) | **VERIFIED (R3 CUDA)** |
| **NVIDIA Blackwell (`B200` / `RTX 50xx`)** | `R2/R3` | `[TEST EDİLMEDİ]` | — | Not available on local host or Colab 25 CU pool | **`[TEST EDİLMEDİ]` (UNTESTED)** |
| **CPU-Only (`x86_64` AVX2 / AVX-512)** | `R0` | `[DOĞRULANDI]` portable AVX2 + native | `9/9` CPU native (`test_native_libargus.py`) + C++ K1 & MTP unit tests | Core i5-11300H 4P/8T (`qwen2.5-0.5b` `56.21 tok/s`, bit-exact parity) | **VERIFIED (CPU R0)** |
| **Intel Vulkan UMA (`Iris Xe`, Mesa ANV)** | `R4` | `[DOĞRULANDI]` `glslc` + `spirv-headers` | Live `/props` + greedy parity | Intel Iris Xe TGL GT2 (Mesa ANV 25.2.8 via `/dev/dri`): `56.61/55.53 tok/s`, `p3_ready=false`, `kv_mirror=0`, bit-exact parity | **VERIFIED (Vulkan R4 UMA)** |
| **AMD ROCm / HIP (`gfx942` / `gfx1100`)** | `R3/R2` | `[DOĞRULANDI]` ROCm 6.3.3 `hipcc` Wave64 + Wave32 | Rust MI300X sysfs & planner tests + `rocm_headless_bench.sh --dry-run` | **None** — physical MI300X access pending (zero paid instances opened) | **`COMPILE_VERIFIED / HW_PENDING`** *(NOT production-ready)* |

---

## 2. Phase III Hardening Changes Delivered

### P0 — Portability & Reliability (`[DOĞRULANDI]`)

1. **Separated Portable AVX2 vs Native Optimized Build Profiles ([scripts/build_backend.sh](../../../scripts/build_backend.sh), [.github/workflows/packaging.yml](../../../.github/workflows/packaging.yml)):**
   - `--profile portable` (`build-<backend>-portable`): forces `-DGGML_NATIVE=OFF`, explicit `x86_64` AVX2 baseline (`-DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF`), and portable CUDA architectures (`75;80;86;89`), eliminating the T4 AVX2 `SIGILL` (`rc=-4`) observed when an A100 AVX-512 binary was copied across hosts.
   - `--profile native` (`build-<backend>`): uses `-DGGML_NATIVE=ON` for host-specific optimization.
2. **5-Axis Binary Cache Fingerprint & CPU ISA Compatibility Guard ([binary.rs](../../../rust/crates/argus-core/src/command/binary.rs), [calibration.rs](../../../rust/crates/argus-core/src/calibration.rs)):**
   - `scripts/build_backend.sh` emits `bin/argus_build_fingerprint.json` recording `profile`, `cpu_isa`, `gpu_arch`, `backend`, `compiler_version`, `runtime_version`, `upstream_commit` (`1579b02545274244eb159d204218d8dfab37baf0`), and deterministic SHA256 `fingerprint`.
   - `compute_runtime_fingerprint()` hashes all axes into `CalibrationKey`, invalidating cached calibration automatically on any CPU ISA, GPU arch, backend, compiler/runtime, or upstream commit change.
   - `binary_build_fingerprint_matches_host()` rejects AVX-512 native binaries before launch on AVX2-only CPUs.
3. **Joint Host RAM + VRAM Hard Admission Guard ([planner/mod.rs](../../../rust/crates/argus-core/src/planner/mod.rs), [command/mod.rs](../../../rust/crates/argus-core/src/command/mod.rs)):**
   - Calibrated directly to Colab T4 `12 GiB / Swap=0` physical measurements (`ncmoe=16` `8,379 MiB` RSS PASS vs `ncmoe >= 18` OOM-kill): enforces `estimate_required_host_ram_mib()` (`resident + min(256 + 0.15*resident, 1536) runtime overhead + 1024 MiB OS margin`), discrete VRAM ceiling (`estimated_peak_prefill_vram_mib <= free_vram_mib`), R4 UMA joint pool ceiling, and explicit `--n-cpu-moe` overrides BEFORE spawning `llama-server`.
   - Verified in `p0_hard_memory_admission_and_binary_cache_fingerprint_guards`: T4 `11,526 MiB` RAM admits auto `ncmoe=15/16` and hard-rejects explicit `-ncmoe 22` (`Host RAM OOM guard`).
4. **Qwen4 Native VoC Embedding Mismatch — Explicit Unsupported / Fallback ([server-context.cpp](../../../scratch/llama.cpp-v240/tools/server/server-context.cpp), [argus.patch](../../../integrations/llama.cpp/argus.patch)):**
   - `server_meta` now captures true `model_n_embd_out = llama_model_n_embd_out(model_tgt)` (`8192` for 4-branch `qwen4exp`) and validates `argus_get_voc_gate(meta.model_n_embd_out)` without ANY dimension projection or random transformation.
   - `/props["argus"]` exposes explicit `voc_status: "unsupported_dim_mismatch"`, `voc_reason`, `voc_model_embd_out`, `voc_gate_dim`; `/v1/chat/completions` returns structured `argus_voc: {"native_voc": false, "status": "unsupported_dim_mismatch", "fallback": true, "projection_applied": false, ...}`.

### P1 — Adaptive MTP Calibration & Stochastic Limitations (`[DOĞRULANDI]`)

1. **Qwen4 Single-Layer MTP Policy (`n=1..2`) ([argus_adaptive_mtp.h](../../../argus_cache/csrc/argus_adaptive_mtp.h)):**
   - Detects `n_mtp_layers` from `llama_model_n_layer_nextn(model_dft/model_tgt)`; for `n_mtp_layers <= 1`, bounds all classes to `n=1..2` (`CODE/JSON: {1,2,2}`, `CHAT/MATH: {1,1,2}`), eliminating the Phase II `{2,4,6}` overshoot. Multi-layer heads (`>=2`) retain wider ceilings.
2. **Verification Duration + Effective `tok/s` Net-Benefit Controller ([argus_adaptive_mtp.h](../../../argus_cache/csrc/argus_adaptive_mtp.h), [server-context.cpp](../../../scratch/llama.cpp-v240/tools/server/server-context.cpp), [argus_telemetry.h](../../../argus_cache/csrc/argus_telemetry.h)):**
   - Tracks per-`n` smoothed `ema_verify_ms_by_n`, `ema_eff_tok_s_by_n`, and `ema_acc_tok_s_by_n` alongside `ema_accept_rate` (exposing `ema_verify_ms` and `ema_eff_tok_s` in `/props["argus"]["adaptive_mtp"]`).
   - Steps down `n → n-1` whenever higher `n` delivers `< 97%` of `n-1`'s effective `tok/s` (even if acceptance rate looks moderate, e.g., L4 Prose `52%` at `42.0 ms/step`), and blocks re-growing into a measured slower `n+1` (`< 98%` guard).
3. **Default Block on Low-K + MTP ([argus_adaptive_mtp.h](../../../argus_cache/csrc/argus_adaptive_mtp.h), [server-context.cpp](../../../scratch/llama.cpp-v240/tools/server/server-context.cpp), [server-schema.cpp](../../../scratch/llama.cpp-v240/tools/server/server-schema.cpp)):**
   - Queries `llama_model_n_expert_used(model_tgt)`: when `moe_top_k > 0 && moe_top_k < K_default`, MTP (both Fixed and Adaptive) is **bypassed by default** (`mtp_low_k_blocked++`), preventing the L4-proven distribution-shift acceptance collapse (`14.3%–30.2%`) and early EOS.
   - Explicit experimental override only: env `ARGUS_MTP_ALLOW_LOW_K=1` or per-request `"argus_mtp_allow_low_k": true`.
   - **Adaptive MTP remains OFF by default (`ARGUS_ADAPTIVE_MTP=0`).**
4. **Measured MTP Comparison Summary (Phase II Physical A100 40 GB & L4 24 GB — Real Qwen4-35B-A3B):**

| Workload | A100 OFF | A100 Fix `n=1` | A100 Fix `n=2` | A100 Adaptive (`cap=3`, pre-P1) | L4 OFF | L4 Fix `n=1` | L4 Fix `n=2` | L4 Adaptive (`cap=3`, pre-P1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Code** | `90.7` | `117.3` | **`123.1`** (`+36%`) | `106.9` | `42.0` | `58.4` | **`63.8`** (`+52%`) | `60.9` |
| **JSON** | `91.6` | `122.5` | **`137.4`** (`+50%`) | `130.9` | `48.0` | `74.2` | **`76.4`** (`+59%`) | `76.0` |
| **Tool-Use** | `88.1` | `116.6` | **`125.6`** (`+43%`) | `113.1` | `45.7` | **`71.2`** (`+56%`) | `68.0` | `66.7` |
| **Prose** | `89.8` | `105.5` | **`113.5`** (`+26%`) | `88.0` | `41.2` | **`51.5`** (`+25%`) | `48.3` | `45.5` |
| **Math** | `92.2` | `121.6` | **`133.8`** (`+45%`) | `123.2` | `46.3` | **`70.8`** (`+53%`) | `69.5` | `69.0` |

   *(Note: Phase III P1 calibrated `n=1..2` + net-benefit controller is unit-verified via `test_argus_adaptive_mtp.cpp` against the exact L4 Prose `33.9 ms` vs `42.0 ms` numbers; live A100/L4 re-benchmarking was intentionally skipped to maintain `0.00 CU` spend without new Colab approval.)*
5. **Stochastic Correctness `N=32`-Seed Probe Statistical Limits:**
   - At `N=32` seeds across `~10–15` first-word categories, binomial standard error at `p=0.25` is `~7.7%` (95% Wilson CI `[0.13, 0.42]`) and null-hypothesis TVD noise is `~0.15–0.30`. The `N=32` test detects gross RNG failure or mode collapse (`32/32` unique passed on A100 & L4), **NOT** small distribution-shift equivalence (which requires `N >= 500–2000` or exact rejection-ratio logging).

### P2 — Qwen4 P3 Architectural Audit (`[DOĞRULANDI]` — Intentionally Disabled)

Code-level audit of `scratch/llama.cpp-v240/src/models/qwen4exp.cpp` and `src/llama-context.cpp` proved **4 structural incompatibilities** (allowing `LLM_ARCH_QWEN4EXP` into `argus_p3_arch` would crash or silently corrupt outputs):
1. **No `argus_pass` layer-slicing (`qwen4exp.cpp:513`):** Monolithic `for (int il = 0; il < n_layer; ++il)` loop lacks `[argus_layer_begin, argus_layer_end)` support.
2. **4-Branch Hyper-Connection Wide Residual (`qwen4exp.cpp:506-573`):** Inter-layer state `res_hc` has width `hc × n_embd = 4 × 2048 = 8192`, whereas `argus_prefill_layers` (`llama-context.cpp:2422,2471`) buffers `hidden[u]` as `1 × n_embd_inp` (`2048`).
3. **PLE N-Gram Token Pointer Corruption (`qwen4exp.cpp:1351`, `llama-context.cpp:2480`):** `argus_prefill_layers` sets `ubatch.token = nullptr` for `il > 0`; `llm_graph_input_qwen4exp_ple::set_input` then hashes every token as `img_tok`/EOS, silently corrupting PLE embeddings without crashing.
4. **Missing QSA Sparse Indexer `argus_seek()` (`qwen4exp.cpp:476-482`):** `llama_memory_hybrid_idx_context` does not override `argus_seek()` for `ctx_idx`, violating `GGML_ASSERT(mctx_idx->get_n_kv() == mctx_attn->get_n_kv())`.

**Action Taken:** P3 remains **disabled** for `qwen4exp` in `llama-context.cpp:646-654` AND Rust planner `planner/moe.rs:253` now aligns honestly (`arch_supports_p3 = layout.architecture != "qwen4exp" && !caps.structure.has_per_layer_embd`), freeing the phantom `432 MiB` P3 slot on T4/RTX 3050 Ti while preserving S1 tiered host-mirror KV (`-nkvo`) fallback on 4 GB R1.

### P3 — Local RTX 3050 Ti 4 GB Post-Reboot Physical Verification (`[DOĞRULANDI]` — [p3_local_rtx3050ti.json](p3_local_rtx3050ti.json))

- **Host & Driver Health:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4096 MiB` total, `3784 MiB` free, `10 MiB` used idle), Driver **`620.85.02`**, CUDA UMD **`13.5`**, `27.1 GiB` available RAM (`0 MiB` swap).
- **4 GB CUDA Native Suite (`tests/test_native_libargus.py`, rebuilt Phase III `build-cuda`):** **`20 / 20 PASS` (`81.15 s`)**.
- **Real 3-Shard `Qwen4-35B-A3B-Q4_K_M` (`32.90 GB` on disk) on RTX 3050 Ti 4 GB:**

| Run / Context | KV Placement | Boot (s) | Decode (`tok/s`, Turn 1/2/3) | TTFT (ms) | Peak VRAM | Host RSS / HWM | SSD `read_bytes` (idle → peak) | Cancel / Recovery | Shutdown |
|---|---|---:|---|---:|---:|---:|---|---|---:|
| **`4K` (`ctx=4096`)** | `gpu` (`ARGUS_AUTO=0`) | `68.2` | **`16.97 / 17.30 / 16.87`** | `1,517–1,992` | **`2,980 MiB`** | `18,513 → 19,699 MiB` | `20,582 → 20,689 MiB` (`+107 MiB`) | Cancel clean (8 chunks)* | `0.815 s` (`rc=0`) |
| `16K` (pre-cal `-nkvo`) | `tiered_host_mirror` (`K1=100, S1=10`) | `68.2` | `6.70 / 8.75 / 11.98` | `870–1,409` | `3,042 MiB` | `18,615 → 19,500 MiB` | `20,398 → 20,484 MiB` (`+86 MiB`) | Cancel clean (8 chunks)* | `0.715 s` (`rc=0`) |
| **`16K` (calibrated `kv=gpu`)** | **`gpu`** (`ARGUS_AUTO=0`) | **`65.2`** | **`20.39 / 20.83 / 19.75`** (**`1.65×–3.04×`**) | **`984–1,285`** | **`3,064 MiB`** (`730 MiB` free) | `18,525 → 19,745 MiB` | **`20,521 → 20,562 MiB`** (`+40.8 MiB`) | **`OK`** (`"15"`, 8 chunks) | **`0.465 s`** (`rc=0`) |

  - **PLE Lazy Loading Proof:** Out of `32.90 GB` (`31.38 GiB`) on disk, initial SSD read was **`20.0–20.1 GiB`** (`10.99 GiB` PLE N-gram table stayed lazy on SSD), with only **`+40.8..107 MiB`** paged on demand across 3-turn chat + cancellation.
  - **Real Bug Caught & Calibrated by P3 (`moe.rs:140-147`):** At `16K` ctx, the `525 MiB` P3/S2 runtime overhead estimate exceeded `3,784 MiB` free VRAM by `9.7 MiB`, forcing `-nkvo` where QSA fell back to `K1` CPU (`100` calls, `6.7–12.0 tok/s`). Measuring true non-P3 QSA overhead (`307.5 MiB` across both `4K` `2,980 MiB` and `16K` `3,064 MiB`) calibrated `s2_and_cuda + compute = 350 MiB` (`+43 MiB` cushion), unlocking **`20.4–20.8 tok/s`** at `16K` ctx (`3,064 MiB` peak, `730 MiB` free VRAM) on a 4 GB laptop GPU!
  - *(\*Note: Initial canary prompt `"Reply with exactly: CANCEL_RECOVERY_OK"` triggered Qwen4 safety refusal on non-calibrated runs; factual probe `"What is 7 + 8?"` confirmed exact slot recovery `"15"` on the calibrated `16K` run.)*

- **Gemma 4 26B & Qwen 3.6 35B Regressions (RTX 3050 Ti 4 GB, `p3_ready=true, p3buf=2, p3=cal`):**
  - **Gemma 4 26B (`gemma-4-26B_q4_0-it.gguf`):** `K=8/4/2` = **`22.75 / 36.25 / 50.81 tok/s`** (vs v2.3.0 `20.79 / 33.46 / 45.62` = **`+9.4% / +8.3% / +11.4%`**), peak VRAM `2,412 MiB`, RSS `13,901 MiB`, shutdown **`0.314 s`**.
  - **Qwen 3.6 35B (`Qwen3.6-35B-A3B-Q4_K_S`):** `K=8/4/2` = **`29.71 / 41.27 / 54.65 tok/s`** (vs v2.3.0 `25.94 / 38.11 / 48.85` = **`+14.5% / +8.3% / +11.9%`**), peak VRAM `2,098 MiB`, RSS `18,923 MiB`, shutdown **`1.016 s`**.

---

## 3. Known Limitations & Post-v2.4.0 Backlog

1. **AMD ROCm (`COMPILE_VERIFIED / HW_PENDING`):** Requires separate physical MI300X execution via `scripts/rocm_headless_bench.sh` once free credits/SSH access arrive.
2. **NVIDIA Blackwell (`[TEST EDİLMEDİ]`):** Untested on physical B200/RTX 50xx silicon.
3. **Qwen4 P3 Layer-Major Prefill:** Intentionally disabled pending full `argus_pass` + `hc`-wide hidden buffer + PLE token persistence + `llama_memory_hybrid_idx_context::argus_seek` implementation.
4. **Qwen4 Native VoC Gate:** No trained `8192`-dim Qwen4 VoC gate exists yet; native VoC explicitly falls back with `unsupported_dim_mismatch` (zero projection).
5. **Adaptive MTP:** Opt-in (`ARGUS_ADAPTIVE_MTP=0` default); live A100/L4 re-benchmark of the Phase III calibrated `n=1..2` + net-benefit controller requires future GPU access (`0 CU` spent in Phase III).
