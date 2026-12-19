# External Research Audit — Project Zero CPU Inference (`shifulegend/project-zero`)

> **Research-Only Notice:** This document records a source-level comparative audit against `https://github.com/shifulegend/project-zero` (`ebb87b1`). No code, dependency, or runtime change from Project Zero is implemented in `v0.1.0-alpha.3`. GGML (`libggml-cpu`) remains Zwaan's single CPU computational foundation.

- **Upstream Repository:** `https://github.com/shifulegend/project-zero` (`ebb87b1`, MIT License)
- **License & Provenance Audit (`LICENSE`, `NOTICE`):**
  - Root `LICENSE` is MIT (`Copyright (c) 2026 Project Zero Contributors`).
  - `NOTICE` explicitly documents that an earlier uncalled GPL-3.0 -> LGPL-3.0-or-later LUT kernel (`src/math/ternary_matmul_lut_avx512bw.c` from `tommyyliu/lut_mm`) was deleted from the tree; current `master` contains only MIT-licensed sources. Any future downstream/upstream adoption must still verify individual source-file headers and avoid git-history LUT artifacts.
- **Baselines Audited Against:** Zwaan `0.1.0-alpha.3` (`3fd1972e`, `libzwaan_native_engine.so.1` over isolated GGML `1579b02` portable `AVX2` wheel) and upstream `ggml-cpu` (`1579b02`).
- **Attribution:** Shifu (`shifulegend/project-zero`), following technical feedback on Zwaan's DEV Community article.

---

## 1. Exploratory Local `i5-11300H` Probe Results (Not Superiority Claims)

Observed on the developer workstation (`11th Gen Intel(R) Core(TM) i5-11300H @ 3.10GHz`, 4 physical / 8 logical cores, `L1d: 192 KiB`, `L2: 5 MiB`, `L3: 8 MiB` shared, ISAs `avx2`, `avx512f`, `avx512bw`, `avx512vl`, `avx512_vnni`, `avx512vbmi`) using `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`469 MiB`):

- **Bandwidth probe discrepancy (requires `Z5` investigation):**
  - Zwaan `measure_ddr_bandwidth_gbs()` (`rust/crates/zwaan-cli/src/tuner/candidates.rs:72`, single-threaded `64 MiB` sweep): **`19.9 GB/s`**.
  - Project Zero `bw_probe.c` (`4` threads, `max(512 MiB, 4 * L3)` buffer, parallel first-touch, 8x `uint64_t` chains): **`38.1–38.7 GB/s`**.
- **Preliminary exploratory `Q4_K_M` decode (`64` tokens, greedy, `4` threads):**
  - Zwaan `0.1.0a3` portable `AVX2` wheel (`GGML_AVX512=OFF`, `F16` KV): **`60.16` / `61.93 tok/s`** (`T=6`: `62.11 tok/s`, `rss 456.6 MiB`). Note that streaming `469 MiB` at `62.1 tok/s` implies `~29.1 GB/s`, exceeding Zwaan's single-thread `19.9 GB/s` figure and showing why single-stream bandwidth under-predicts multi-core CPU inference ceilings.
  - Project Zero (`-march=native` `AVX-512 VNNI`, `F32` KV): **`26.90–29.19 tok/s`** (`--classifier auto-fast`: `27.41 tok/s`, skipped INT4 materialization because the raw quantized LM head is already non-BF16 per `src/runtime/weights.c:474`).

> **Scope Caveat:** These local probes are preliminary exploratory checks (differing KV precisions `F16` vs `F32` and no matched perplexity run). Per Nootxlm's reproducible comparison standard, full publishable comparisons require paired ABBA trials, reboot-cold vs warm separation, matched settings, and strict perplexity gates. Also note Project Zero's own controlled Nov 2026 sweep (`benchmark_results/h2h_20261118-053147Z_published-sweep/summary.md`) measures `pz` (`20.55 tok/s`) vs patched `bitnetcpp-fix` (`19.42 tok/s`) and `ik_llama.cpp` (`20.59 tok/s`) on BitNet-2B, whereas `smollm2-1.7b-q4km` at `4` threads placed `ik_llama.cpp` (`21.87 tok/s`) ahead of `pz` (`18.54`) and `llama.cpp` (`17.13`).

---

## 2. Source-Level Comparative Audit (11 Areas)

| # | Research Area | Project Zero Source / Symbol (`ebb87b1`) | Zwaan / GGML Equivalent & Delta | Classification | Target |
| --- | --- | --- | --- | --- | --- |
| 1 | Native ternary & `I2_S` / `TQ2_0` | `src/core/gguf_i2s.c` (`tn_i2s_repack`, 128-elem block + FP32 tail scale), `src/math/matmul_q2_0_vnni.c` (PrismML 128-elem `Q2_0`, not mainline GGML 64-elem `Q2_0`) | GGML `ggml-cpu/arch/x86/quants.c:1458-1654` implements `TQ1_0`/`TQ2_0` via `AVX2` (`_mm256_maddubs_epi16`), lacks `I2_S`; Zwaan native covers `Qwen2` dense only | `UPSTREAM_CANDIDATE` / `RESEARCH_ONLY` | `Z8` |
| 2 | `AVX2` / `AVX-512` / `VNNI` / `VBMI` dispatch | `include/math/bitunpack2_vnni.h` (`vpermb` + `vpmultishiftqb` + `_mm512_dpbusds_epi32`; note `docs/KERNEL_INTERNALS.md` erroneously cites `vpermi2b`/`vpternlogd`), `ternary_matmul_packed_vnni_vbmi.c`, `ternary_matmul_packed_vnni256.c` (EVEX-256 anti-throttle) | Zwaan builds portable `GGML_AVX512=OFF`; GGML supports `GGML_CPU_ALL_VARIANTS` runtime plugins but lacks per-TU `VBMI` 2-bit unpack | `UPSTREAM_CANDIDATE` / `ADAPT_CANDIDATE` | `Z6` |
| 3 | Shared activation quant & rounding RCA | `src/math/parallel_matmul.c:104-189` (`tn_preq_prepare`), `src/math/quantize_i8_avx512.c:62` (`_mm512_cvtps_epi32` round-to-nearest-even after `+9.7%` PPL truncation bug in `docs/rca/2026-11-18-ternary-output-correctness.md`) | GGML `ggml-cpu.c:1475-1515` already quantizes `src1` across threads into shared `params->wdata` before `ggml_barrier` with round-to-nearest | `ALREADY_SUPPORTED` (quantizer sharing) / `ADOPT_CANDIDATE` (rounding invariant check) | `Z6` |
| 4 | Execution-verified ISA probe (`SIGILL` trap) | `src/core/cpu_features.c:81-100` (`verify_avx512vbmi_executable` via `sigsetjmp`/`SIGILL` for Firecracker hypervisors advertising `CPUID` bits they fault on) | GGML `arch/x86/cpu-feats.cpp:264` (`// FIXME: this does not check for OS support`); Zwaan `hw_discovery/mod.rs:214` checks `is_x86_feature_detected!` + `/proc/cpuinfo` | `ADOPT_CANDIDATE` (Zwaan startup) / `UPSTREAM_CANDIDATE` (GGML) | `Z6` |
| 5 | Physical-core cap & HT spin/block switch | `src/threading/cpu_probe.c:68-125` (`physical` cap when `avx512f`, documents `i5-11300H` `T=8` HT cliff `2.61 -> 21.53 tok/s`), `src/threading/thread_pool.c:206-208` (`use_blocking_wait = (n >= phys*2)`), caller participates | Zwaan already captures physical/P/E/SMT topology (`hw_discovery`) and `--cpu-mask`; GGML threadpool already uses caller participation (`ith == 0`) | `ADAPT_CANDIDATE` (policy/scheduling curves, never hardcoded thread counts) | `Z6` |
| 6 | Multi-thread, L3-scaled DDR BW & ceiling | `src/runtime/bw_probe.c:73-89`, `src/runtime/hw_projection.c:39-80` (`max(512 MiB, 4*L3)`, parallel first-touch, 8x `u64` chains; `38.1-38.7 GB/s` on `i5-11300H`) | Zwaan `candidates.rs:72` single-stream `64 MiB` sweep (`19.9 GB/s` on `i5-11300H`) under-estimates multi-core DRAM saturation and risks fitting inside server L3 (`>64 MiB`) | `ADAPT_CANDIDATE` (conservative multi-stream ceiling + uncertainty bounds) | `Z5` |
| 7 | Runtime lossy `--classifier int4/int8` | `src/runtime/weights.c:420-482`, `src/math/cls_kernels_avx512.c:55-100` (runtime BF16 -> INT4/INT8 head copy) | PZ's own sweep (`summary.md`) measures `+4.42%` to `+17.07%` PPL degradation and Mamba-130M failure (`PPL 84.8` `INVALID`); GGUF quantizes `output.weight` natively when intended | `REJECTED` (no implicit or automatic lossy LM-head requantization) | `—` |
| 8 | GGUF parsing, pretok & chat macros | `src/core/gguf_reader.c:28` (`have()` wrap-safe bounds), `src/tokenizer/pretokenize.c`, `chat_template_parse.cpp` (`{% macro %}`), `template_guard.c` | Bounds checking `ALREADY_SUPPORTED` in `zwaan_gguf_loader`; macro support and malformed-template guards apply when native support expands beyond `Qwen2` | `ALREADY_SUPPORTED` (`have()`) / `ADAPT_CANDIDATE` (chat macros & guard) | `Z8` / `Z4` |
| 9 | PGO + `-flto=auto` build strategy | `Makefile:512-554` (`-fprofile-generate` -> representative prompts -> `-fprofile-use -fprofile-correction -flto=auto`) | Zwaan wheel builds omit PGO/LTO; PZ headline `36.25 tok/s` mixes PGO+LTO with VBMI+INT4, leaving isolated PGO gain unmeasured | `ADAPT_CANDIDATE` (isolated A/B before wheel adoption) | `Z6` |
| 10 | Sparse MoE fused dispatch & repack | `src/transformer/moe_experts.c` (2-dispatch gate+up / down), `docs/architecture/MOE_EXPERT_REPACK_DESIGN.md:5-14` (rejected `.pzrepack` after `libggml` test showed `16.9` vs `16.0 GB/s`) | Confirms GGML `mul_mat_id` bottleneck on sparse MoE is scattered DRAM stream count (`8-10` HW prefetchers vs active experts), matching Zwaan P3 findings | `ALREADY_SUPPORTED` (GGML) / `RESEARCH_ONLY` | `Z4` / `Z8` |
| 11 | Correctness-before-timing bench gate | `tools/bench/gate.py` (`smoke` + `llama-perplexity` delta `<= tolerance_pct`), Firecracker host RCA `RCA_QWEN_TOKS_DROP_2026-07.md` | Complements Zwaan `tools/validation/run.py` logit/logprob gates with multi-chunk perplexity regression checks for `Z8` quant work | `ADOPT_CANDIDATE` | `Z8` |

---

## 3. Architectural Guardrails & Local `i5-11300H` Verification Plan

- **Constraints:** Preserve `libggml-cpu` as Zwaan's sole CPU compute engine, upstream generic `x86` improvements where cleanly accepted, never hardcode CPU models / ISA flags / thread counts, never ship implicit lossy LM-head quantization, and verify file-level licensing before any code reuse.
- **Reproducible `i5-11300H` Validation Design (`Z5` / `Z6` / `Z8`, Nootxlm-aligned):**
  1. Identical model SHA256 (`qwen2.5-0.5b-instruct-q4_k_m.gguf` & `f16.gguf`) and prompt files with SHA256 recorded.
  2. Alternating ABBA execution order under locked CPU governor, recording idle RSS/PSS baseline and thermals, reporting reboot-cold vs warm strictly separately.
  3. Gate every performance variant (`GGML_CPU_ALL_VARIANTS=ON`, thread scaling curves `1..8`, multi-thread `max(4*L3)` BW probe, isolated PGO+LTO) with token-level divergence + multi-chunk perplexity tolerance (`<= 0.1%`).
