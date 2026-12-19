# Z2 Engineering Report — Heterogeneous Paged KV Cache, Ownership, Reuse & Validation

- **Status:** Complete Z2 implementation & validation on branch `sprint/z2-paged-kv` (**awaiting maintainer review**; NOT merged into `main`, NOT published as `alpha.4`, Z3 NOT started).
- **Base commit (`main`):** `2597cb2a49a3257c6a65770ab651441c5bb7e53a` (PR #23 merged, post-merge CI run `50478209078` 9/9 green; alpha.3 release `3fd1972e12c112d726f27192a06d33ffd1b2f474`).
- **Z2.0–Z2.3 commit:** `daedddb` (`feat(native): implement Z2.0-Z2.3 heterogeneous paged KV allocator, sharing, COW, and migration`).
- **Worktree:** `scratch/wt-zwaan-z2` on branch `sprint/z2-paged-kv`.
- **Model artifact (identical across CPU, SM86, SM75):** `qwen2.5-0.5b-instruct-q4_0.gguf`, SHA256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed` (plus `qwen2.5-0.5b-instruct-q4_k_m.gguf` for Z1 regression).
- **Native linkage:** Zero `libllama`, zero `ARGUS_*` additions. `readelf -d` on `libzwaan_native_{core,runtime,engine}.so` lists only `libzwaan_native_*`, `libggml.so.1`, `libggml-base.so.1`, and standard system libraries. `nm -D` exports **46** canonical `zwaan_*` symbols (`41` existing + `5` additive ABI v1 symbols).

## 1. Capability Classification Matrix

| Capability / Substage | Classification | Evidence Summary |
| --- | --- | --- |
| **Z2.0** Architecture, ownership & invariants (`docs/architecture/z2-paged-kv-design.md`) | **`VERIFIED`** | Separates logical pos, `block_size`, physical slab slot, attention tile/padding (`256`), and empirical reuse boundary. |
| **Z2.1** Native paged block allocator, `BlockHandle` generation safety, `exec_pins`, overflow checks, reclaim | **`VERIFIED`** | `test_zwaan_paged_kv`: `358/358` Release (SM86 + SM75), `358/358` TSan (SM86), `256/256` ASan+UBSan+LSan (CPU), `0` errors `compute-sanitizer --tool memcheck`. |
| **Z2.2** Prefix sharing, exact `PrefixIdentity`, default isolation domains, full & partial-block COW | **`VERIFIED`** | Hash-collision, checksum-corruption, tenant isolation, failed-COW rollback, owner-destroy-order, and batched diverging COW all pass. |
| **Z2.3** Heterogeneous `Gpu <-> Host` residency, async events, pressure demotion, rollback | **`VERIFIED`** | Sync & async round-trips, `skip_transfer_completion`, `fail_copy_on_call`, `force_gpu_exhaustion`, active-pin eviction protection, and auto-promote before decode all pass on SM86 + SM75. |
| **Z2.4** Empirical reuse-boundary sweep (Benny Labs protocol; never hardcodes `784`) | **`VERIFIED`** (drift = **`KNOWN_LIMITATION`**) | `99` rows each on SM86+CPU and SM75+Xeon (`186` real rows + `12` negative controls): `kv_byte_violations=0`, `12/12` faults detected, `186/186` greedy top-1 match. |
| **Z2.5** Opt-in `Qwen2Runner` direct paged execution (`ggml_set_rows` + block-interval `KQ_mask`, zero contiguous reconstruction) & additive C ABI v1 / SDK | **`VERIFIED`** | `test_zwaan_z2_integration`: `995/995` bit-exact (`0.000e+00`) across all 10 CPU + GPU configs on both SM86 and SM75. Contiguous remains default oracle (`paged_kv=false`). |
| **Q4_0** KV cache quantization | **`EXPERIMENTAL`** | Matches contiguous oracle (`0.000e+00` matched-shape), but cross-shape drift reaches `3.49` (SM86) / `3.54` (SM75) with `min_top5=3`. Not promoted. |
| **Z2.6** L4 (SM89), A100 (SM80), Blackwell, ROCm, Metal | **`NOT_TESTED`** | No physical accelerator available in this sprint. |
| **Z3** Continuous batching, **Z4** native Gemma4/Qwen4 hybrid recurrent-state reuse, **Z5–Z9** | **`UNSUPPORTED`** / Out of scope | Deferred per sprint boundary; no hybrid native graphs exist yet. |

## 2. Files & Public Interfaces Changed

- **Design:** `docs/architecture/z2-paged-kv-design.md`
- **Native headers & sources (all strictly `< 1000` lines):**
  - `engine/include_internal/zwaan_paged_kv.h`
  - `engine/src/zwaan_paged_kv_alloc.cpp` (`655` lines)
  - `engine/src/zwaan_paged_kv_seq.cpp` (`607` lines)
  - `engine/src/zwaan_paged_kv_share.cpp` (`577` lines)
  - `engine/src/zwaan_paged_kv_migrate.cpp` (`647` lines)
  - `engine/include_internal/zwaan_qwen2_runner.h`, `engine/src/zwaan_qwen2_graph.cpp` (`283` lines), `engine/src/zwaan_qwen2_runner.cpp` (`926` lines), `engine/src/zwaan_qwen2_lifecycle_seq.cpp` (`470` lines)
  - `engine/CMakeLists.txt` (added the 4 paged KV `.cpp` units to `zwaan_native_runtime_objs`)
- **Transactional bug fix (both contiguous & paged):** `Qwen2Runner::eval_ubatch` previously returned early without calling `abort_batch_write` on `build_graph`, `ggml_backend_sched_alloc_graph`, and `dequant_tokens_to_host` failures. All three paths now roll back cleanly and release `exec_pins`.
- **256-row FlashAttention alignment fix:** Auto-sized paged slab capacity is padded to a multiple of `256` rows so CUDA FlashAttention stays on its aligned fast tile path (fixed a `2.0x` decode slowdown measured at `p=8000` with `n_ctx=8032`: `133.5 -> 263.7 tok/s` SM86, matching contiguous `266.0 tok/s`).
- **Additive Public C ABI v1 (`include/zwaan_engine.h`, `ZWAAN_ENGINE_ABI_VERSION = 1u`, SONAME `1.0.0`, zero backend type leakage, existing `41` symbols & struct layouts untouched):**
  - `zwaan_paged_kv_params_t`, `zwaan_paged_kv_stats_t`
  - `zwaan_paged_kv_default_params()`
  - `zwaan_context_create_paged(model, params, paged_params, out_ctx)`
  - `zwaan_seq_fork_prefix(ctx, src_seq_id, dst_seq_id, prefix_len, out_reused_tokens)`
  - `zwaan_kv_get_paged_stats(ctx, out_stats)`
  - `zwaan_kv_migrate_seq(ctx, seq_id, target_tier)` (`0 = host`, `1 = gpu`)
- **Python SDK (`zwaan/native.py`, `989` lines):** `PagedKvParams`, `create_context(..., paged_kv=...)`, `seq_fork_prefix`, `kv_migrate_seq`, `paged_kv_stats`.
- **Tooling:** `tools/validation/colab.py` updated to capture remote unbuffered logs and retrieve the last 4 KiB on transport failure.
- **Tests & benchmarks:** `tests/cpp/test_zwaan_paged_kv.cpp`, `tests/cpp/test_zwaan_z2_integration.cpp`, `tests/cpp/test_zwaan_z2_boundary.cpp`, `tests/cpp/bench_zwaan_z2.cpp`, `tests/cpp/test_zwaan_c99_abi.c`, `tests/test_native_z2.py`.

## 3. Test, Sanitizer & Fault-Injection Summary

| Suite | Environment | Result | Skips / Notes |
| --- | --- | --- | --- |
| Strict C99 header compile (`-Werror -pedantic`) | GCC `16.2.1` | **PASS** | Zero backend types |
| `test_zwaan_c99_abi` (`dlopen` + ABI mismatch + 46 symbols) | SM86 & T4 SM75 | **PASS** | T4 printed `devices=0` only because standalone C99 test did not set `ZWAAN_BACKEND_DIR` |
| `test_zwaan_paged_kv` (Release) | SM86 & T4 SM75 | **358 passed, 0 failed** | Covers overflow, ABA/stale handle, double-free, pin guard, tenant isolation, hash collision, checksum corrupt, failed COW/copy, async incomplete migration, forced OOM, 5k randomized ops, 4-thread stress |
| `test_zwaan_paged_kv` (ASan + UBSan + `detect_leaks=1`) | CPU | **256 passed, 0 failed** | GPU subtest skipped cleanly (ASan VA shadow caused expected `ggml_cuda_init` OOM) |
| `test_zwaan_paged_kv` (TSan, `halt_on_error=1`) | SM86 + CPU | **358 passed, 0 failed** | Zero data races / deadlocks |
| `compute-sanitizer --tool memcheck` | SM86 RTX 3050 Ti | **0 errors** (`358/358`) | Bounded GPU alloc/COW/migration/demotion workload |
| `test_zwaan_z2_integration` | SM86 + CPU & SM75 + Xeon | **995 passed, 0 failed** | `0.000e+00` bit-exact across all 10 configs (`F16 B=16/32/64`, `Q8_0 B=16`, exp. `Q4_0 B=16`), `fork`+partial COW+`eval_batch`+owner destroy+Host↔GPU migration+greedy zero-D2H+seeded determinism |
| `test_zwaan_z2_boundary` (Z2.4) | SM86+CPU & SM75+Xeon | **PASS** (`neg=6/6` each, `kv_viol=0`, `99` rows each) | All 6 injected faults (`wrong_prefix_token`, `corrupt_kv_block`, `wrong_position` × CPU/CUDA) detected on both hosts |
| `test_zwaan_sampling` | Local | **257 passed, 0 failed** | Zero regression |
| `test_zwaan_native_z1` (`q4_k_m`) | SM86 | **332 passed, 0 failed** | `Serial B=1x4: 259.6 tok/s`, `Batched B=4: 758.6 tok/s` (baseline: `265.7` / `766.0`) |
| `pytest tests/test_native_z2.py` | SM86 | **2 passed, 0 failed** | Opt-in paged parity, fork/COW, migration, cache reclaim on `reset()`, rejection on contiguous ctx |
| `pytest tests/ -k "not live"` | Local | **108 passed, 21 skipped, 0 failed** | 2 live tests deselected |
| `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test --workspace` | Local | **63 passed, 0 failed, 3 ignored** | `daemon_integration` (`3/3`) required running outside sandbox loopback block; 3 live Rust tests explicitly ignored |

## 4. Z2.4 Empirical Reuse-Boundary Sweep (Benny Labs Protocol)

Sweeps `prefix_len` one token at a time around `block_B16` (`14..18`), `ubatch_64` (`62..66`), `attn_pad_256` (`254..258`), plus partial-block `Host<->Gpu` migration round-trip (`p=19`) on a `280`-token prompt (`n_ubatch=64`, `block_size=16`). Zero hardcoded `784` interval.

| Host / Backend | KV Type | `n` | Exact `0.0` Count | Greedy Match | Max Abs Error | Min Top-5 | Retained KV Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| i5-11300H CPU | `f16` | 15 | 4 (`p=64,256..258`) | 15/15 | `0.4679` | 5 | 15/15 |
| i5-11300H CPU | `q8_0` | 15 | 15 | 15/15 | `0.0000` | 5 | 15/15 |
| i5-11300H CPU | `q4_0` *(exp)* | 15 | 15 | 15/15 | `0.0000` | 5 | 15/15 |
| RTX 3050 Ti SM86 | `f16` | 16 | 2 (`p=64,256`) | 16/16 | `0.4137` | 5 | 16/16 |
| RTX 3050 Ti SM86 | `q8_0` | 16 | 2 (`p=64,256`) | 16/16 | `0.4879` | 5 | 16/16 |
| RTX 3050 Ti SM86 | `q4_0` *(exp)* | 16 | 2 (`p=64,256`) | 16/16 | `3.4919` | 3 | 16/16 |
| Xeon CPU (Colab) | `f16` | 15 | 4 (`p=64,256..258`) | 15/15 | `0.4299` | 5 | 15/15 |
| Xeon CPU (Colab) | `q8_0` | 15 | 15 | 15/15 | `0.0000` | 5 | 15/15 |
| Xeon CPU (Colab) | `q4_0` *(exp)* | 15 | 15 | 15/15 | `0.0000` | 5 | 15/15 |
| Tesla T4 SM75 | `f16` | 16 | 2 (`p=64,256`) | 16/16 | `0.4940` | 5 | 16/16 |
| Tesla T4 SM75 | `q8_0` | 16 | 2 (`p=64,256`) | 16/16 | `0.5254` | 5 | 16/16 |
| Tesla T4 SM75 | `q4_0` *(exp)* | 16 | 2 (`p=64,256`) | 16/16 | `3.5404` | 3 | 16/16 |

**Key empirical conclusion:** On dense Qwen2, exact `0.0` reuse parity aligns with **`n_ubatch` shape boundaries (`64`, `256`)**, NOT logical `block_size` (`16`). Non-zero differences at `p=16` reflect the pre-existing Z0.2 cross-shape numerical drift (`KNOWN_LIMITATION`), while retained prefix KV bytes remained `100%` bit-exact (`0` violations across `186` real rows).

## 5. Z2.6 Benchmarks — Contiguous Oracle vs Paged KV (Nootxlm-Aligned)

Alternating baseline/candidate execution order, identical model SHA256, identical prompt bytes, idle-relative VRAM/RSS deltas, process-cold model load once per host (NOT reboot-cold; static multi-sequence `eval_batch`, NOT continuous batching). `F16` KV, `p=200/2000/8000`, `decode=32` (`16` at `p=8000`).

### RTX 3050 Ti Laptop (SM 8.6, 3792 MiB visible, `thermal_start=46C`, after 256-row alignment fix)

| Workload | Contiguous TTFT | Paged TTFT | Contiguous Agg Decode | Paged Agg Decode | Physical KV (Cont / Paged) | Hits / COW | Hash Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `p200_s1` (`B=16`) | 51.55 ms* | 16.42 ms | 309.6 tok/s | 329.4 tok/s | 6.00 / 2.81 MiB | 0 / 0 | YES (`19df1f20319f148b`) |
| `p200_s1` (`B=32`) | 15.89 ms | 15.92 ms | 332.7 tok/s | 332.6 tok/s | 6.00 / 3.00 MiB | 0 / 0 | YES |
| `p200_s1` (`B=64`) | 15.90 ms | 18.41 ms | 330.9 tok/s | 332.9 tok/s | 6.00 / 3.00 MiB | 0 / 0 | YES |
| `p2000_s1` (`B=16`) | 148.78 ms | 149.05 ms | 308.7 tok/s | 304.1 tok/s | 24.00 / 23.81 MiB | 0 / 0 | YES (`2e3873b7b42e0e78`) |
| `p8000_s1` (`B=16`) | 746.64 ms | 781.93 ms | 266.0 tok/s | 263.7 tok/s | 96.00 / 93.94 MiB | 0 / 0 | YES (`a17cc518c84440ca`) |
| `p200_s2_div` (`B=16`) | 31.19 ms | 31.61 ms | 477.1 tok/s | 460.5 tok/s | 6.00 / 5.62 MiB | 0 / 0 | NO** (near-tie `0.054`) |
| `p200_s4_div` (`B=16`) | 64.99 ms | 65.60 ms | 695.3 tok/s | 711.8 tok/s | 12.00 / 11.25 MiB | 0 / 0 | NO** (near-tie `0.054`) |
| `p200_s4_shared` (`B=16`) | 65.70 ms | **15.68 ms** (`4.2x`) | 711.5 tok/s | **719.4 tok/s** | 12.00 / **4.69 MiB** (`2.6x`) | 39 / 4 | YES (`d75285d37427eb8d`) |
| `p200_s8_shared` (`B=16`) | 137.56 ms | **15.86 ms** (`8.7x`) | 914.8 tok/s | **944.0 tok/s** | 24.00 / **6.94 MiB** (`3.5x`) | 91 / 8 | YES (`cd2f94dc503132f5`) |

### Tesla T4 (SM 7.5, 14912 MiB visible, driver `580.82.07`, Xeon 8 vCPU, 52 GiB RAM)

| Workload | Contiguous TTFT | Paged TTFT | Contiguous Agg Decode | Paged Agg Decode | Physical KV (Cont / Paged) | Hits / COW | Hash Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `p200_s1` (`B=16`) | 171.55 ms* | 16.23 ms | 230.3 tok/s | 332.3 tok/s | 6.00 / 2.81 MiB | 0 / 0 | YES |
| `p200_s1` (`B=32`) | 16.12 ms | 16.16 ms | 330.1 tok/s | 331.4 tok/s | 6.00 / 3.00 MiB | 0 / 0 | YES |
| `p200_s1` (`B=64`) | 16.31 ms | 16.16 ms | 330.9 tok/s | 332.5 tok/s | 6.00 / 3.00 MiB | 0 / 0 | YES |
| `p2000_s1` (`B=16`) | 148.75 ms | 152.10 ms | 310.3 tok/s | 307.6 tok/s | 24.00 / 23.81 MiB | 0 / 0 | YES |
| `p8000_s1` (`B=16`) | 766.85 ms | 813.19 ms | 270.6 tok/s | 265.4 tok/s | 96.00 / 93.94 MiB | 0 / 0 | YES |
| `p200_s2_div` (`B=16`) | 32.62 ms | 33.11 ms | 463.9 tok/s | 401.0 tok/s | 6.00 / 5.62 MiB | 0 / 0 | NO** (near-tie `0.054`) |
| `p200_s4_div` (`B=16`) | 68.44 ms | 68.50 ms | 716.7 tok/s | 696.9 tok/s | 12.00 / 11.25 MiB | 0 / 0 | YES (`e04798900e3b1367`) |
| `p200_s4_shared` (`B=16`) | 69.41 ms | **16.63 ms** (`4.2x`) | 718.5 tok/s | **720.9 tok/s** | 12.00 / **4.69 MiB** (`2.6x`) | 39 / 4 | YES (`d75285d37427eb8d`) |
| `p200_s8_shared` (`B=16`) | 145.23 ms | **16.63 ms** (`8.7x`) | 1015.3 tok/s | **1038.9 tok/s** | 24.00 / **6.94 MiB** (`3.5x`) | 91 / 8 | YES (`cd2f94dc503132f5`) |

### Intel i5-11300H CPU-only (`thermal_start=45C`)

| Workload | Contiguous TTFT | Paged TTFT | Contiguous Agg Decode | Paged Agg Decode | Physical KV (Cont / Paged) | Hash Match |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `p200_s1` (`B=16`) | 752.38 ms | 790.98 ms | 68.6 tok/s | 66.9 tok/s | 6.00 / 2.81 MiB | YES |
| `p2000_s1` (`B=16`) | 9767.69 ms | 9448.66 ms | 50.3 tok/s | 48.8 tok/s | 24.00 / 23.81 MiB | YES |
| `p8000_s1` (`B=16`) | 54414.01 ms | 53680.78 ms | 24.3 tok/s | 27.3 tok/s | 96.00 / 93.94 MiB | YES |
| `p200_s4_shared` (`B=16`) | 3271.60 ms | **607.32 ms** (`5.4x`) | 121.2 tok/s | **131.8 tok/s** | 12.00 / **4.69 MiB** (`2.6x`) | YES |
| `p200_s8_shared` (`B=16`) | 6521.81 ms | **779.35 ms** (`8.4x`) | 133.9 tok/s | **134.2 tok/s** | 24.00 / **6.94 MiB** (`3.5x`) | YES |

*\*First row in each process carries one-time cuBLAS/VMM warmup (`~35 ms` SM86, `~155 ms` T4).*  
*\*\*Root-caused `s2_div` / `s4_div` hash difference (`probe_s2.cpp`): on `seq 1`, `solo_cont` and `solo_paged` agree bit-exact (`logit[13]=15.265`, `logit[271]=15.319`, margin `0.054`). Under `B=2` batching, known Z0.2 CUDA cross-shape drift (`~0.14`) flipped `batch_cont` to token `13` while `batch_paged` stayed on token `271` (`logit[13]=15.349`, `logit[271]=15.468`).*

## 6. Known Limitations, Infrastructure Findings & Colab Cleanup

- **`KNOWN_LIMITATION`:** Pre-existing Z0.2 cross-shape CUDA FlashAttention drift (`F16 ~0.41-0.49`, `Q8_0 ~0.49-0.53`, experimental `Q4_0 ~3.49-3.54`) remains unresolved. Z0.3 higher-precision query candidate remains rejected.
- **`EXPERIMENTAL`:** `Q4_0` KV stays experimental and off by default.
- **`INFRASTRUCTURE_ERROR` (root-caused):** Previous `colab.py --prompt-tokens 128` 900 s timeout was caused by `google-colab-cli` WebSocket drops (`RuntimeError: Connection was lost`) hanging `colab exec` instead of exiting. Running detached via `start_new_session=True` + polling `colab download` (REST API) completed all 5/5 SM75 suites reliably in `437.31 s`. `tools/validation/colab.py` now writes unbuffered remote logs and captures the last 4 KiB on transport failure.
- **Pre-existing CI defect (outside Z2 scope):** `nightly` run `50466780284` (`native-loader-sanitizers`) failed due to configuring `ggml-substrate/ggml` directly instead of `-S engine/cmake/ggml_substrate`.
- **Stale local reference tree:** `/scratch/llama.cpp-v240/build-cuda/bin` remains untouched and unused by Z2.
- **Colab cleanup:** Session `zwaan-t4` was terminated immediately after downloading `/tmp/t4-z2-summary.json`, `/tmp/t4-z24-boundary.json`, `/tmp/t4-z26-bench.json`, and `/tmp/t4-z2-run.log`; `colab ls` confirmed `No active sessions found`.
- **Raw local evidence preserved:** `/tmp/z24-boundary-sm86.json`, `/tmp/z26-bench-sm86.json`, `/tmp/z26-bench-cpu.json`, `/tmp/t4-z2-summary.json`, `/tmp/t4-z24-boundary.json`, `/tmp/t4-z26-bench.json`.

## 7. Remaining Prerequisites Before Z3 (Continuous Batching)

1. Maintainer review & merge of `sprint/z2-paged-kv` (keeping contiguous default until broader model/long-run soak confirms paged default enablement).
2. Add **multi-trial** variance stats (median/p95 across N runs) and Nootxlm's pending external protocol/run sheet once supplied.
3. Optional mask-fill optimization (single-lock slot snapshot + contiguous-run coalescing) if profiling shows CPU overhead at `>16K` context or `B=16+` concurrent sequences.
4. Separate maintainer authorization before starting **Z3** continuous batching or **alpha.4** release preparation.
