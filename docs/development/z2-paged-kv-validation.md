# Z2 Independent Audit & Validation Report — Heterogeneous Paged KV (`v0.1.0-alpha.4`)

- **Reviewed baseline:** `origin/main` = `2597cb2a49a3257c6a65770ab651441c5bb7e53a` (PR #23 merged; `v0.1.0-alpha.3` = `3fd1972e12c112d726f27192a06d33ffd1b2f474`), `sprint/z2-paged-kv` = `fe8842b384c7787ed1a848d9966979179da3686e` (`daedddb` + `fe8842b`).
- **Audit branch:** `audit/z2-alpha4` (release target: `v0.1.0-alpha.4` / PyPI `0.1.0a4`).
- **Model fixture (identical across CPU, SM86, SM75):** `qwen2.5-0.5b-instruct-q4_0.gguf`, SHA256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed` (plus `qwen2.5-0.5b-instruct-q4_k_m.gguf` SHA256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` for Z1 regression).
- **Native independence & ABI:** Zero `libllama`, zero `libargus`, zero `libgomp`, `$ORIGIN` RUNPATH, SONAMEs `libzwaan_native_{core,runtime,engine}.so.1`. Exported table verified: **`46`** canonical `zwaan_*` symbols (`41` existing from `alpha.3` + `5` additive ABI v1). `alpha.3` client binary compiled strictly against `v0.1.0-alpha.3:include/zwaan_engine.h` loads the `alpha.4` library cleanly (`abi=1`).

## 1. Architectural Truth (Verified from Source & Graph Dump)

- **Execution mechanism (NOT block-table paged attention):** Graph inspection on 24-layer `Qwen2.5-0.5B-Instruct` measured `SET_ROWS=48`, `GET_ROWS=3` (embedding + output IDs only), `FLASH_ATTN=24`, `CPY/DUP=0`, `CONT=0`. Paged mode performs **direct slab-row scatter + contiguous slab-prefix view `[0 .. align256(max_phys_row_seen))` + dense `KQ_mask`**. There is zero KV gather/copy into a contiguous buffer, but attention still scans up to `max_phys_row_seen`.
- **Migration synchronicity:** Public C ABI `zwaan_kv_migrate_seq` is **strictly synchronous** (blocks until transfer and checksum verification finish). `complete_migration` / `async_transfer` remain internal-only.
- **Prefix sharing scope:** Public C ABI exposes **explicit sequence-to-sequence prefix forking** (`zwaan_seq_fork_prefix`, `prefix_len == -1` = full source). Automatic cross-request prefix caching (`attach_cached_prefix` / `isolation_domain`) is internal-only and disabled by default.
- **256-row FlashAttention alignment root cause:** GGML CUDA `1579b02` defines `FATTN_KQ_STRIDE 256` (`ggml-cuda/fattn-common.cuh:11`), requires `n_kv % 256 == 0` in `gqa_opt_applies` / `can_use_vector_kernel` (`fattn.cu:673,789`), and `KV_max` block-skipping (`fattn-common.cuh:1483`). Live SM86 A/B: `502` blocks (`8032` rows) = `135.6 tok/s` vs `512` blocks (`8192` rows) = `259.6 tok/s` (`1.91×`). Scoped strictly to `use_gpu_kv && use_flash_attn_` (`F11`). Not a hardware-universal optimum.
- **Memory accounting distinction:** `physical_kv_bytes_used` reports **live block occupancy**, distinct from reserved tier bytes (`gpu_bytes_total + host_bytes_total`, including `rot_handles_`), compute workspace (`ws_gpu` / `ws_cpu`), host RSS delta, and device VRAM delta above idle. On `p200_s8_shared` SM86, `live` dropped `21.75 -> 6.94 MiB`, `reserved` dropped `24.00 -> 10.50 MiB` (`9.00 MiB` GPU slab + `1.50 MiB` 8-block host pool), and **actual device VRAM delta dropped `64.0 -> 50.0 MiB` (`-21.9%`)** — NOT `-71.1%` total GPU memory.

## 2. Independent Audit Findings & Fixes (`F1`–`F13`)

| ID | Sev | Location | Root Cause | Fix & Regression Test |
| --- | --- | --- | --- | --- |
| `F1` | P0 | `engine/src/zwaan_paged_kv_seq.cpp` | `release_block_locked` overwrote `BlockState::Migrating` → `SharedImmutable` at `ref_count==0`, leaking `mig_event` & duplicate slot | Preserve `Migrating` while `mig_pending`; enforce `(state == Migrating) == mig_pending` in `check_invariants()`. Verified in `test_audit_regressions`. |
| `F2` | P0 | `engine/src/zwaan_native_abi_lifecycle.cpp` | `zwaan_context_create_paged` dereferenced `*paged_params` before `validate_pod_in()` (40-byte over-read on undersized struct) | Moved `validate_pod_in` before dereference. Verified under ASan/UBSan (`ZWAAN_STATUS_ABI_MISMATCH`). |
| `F3` | P1 | `engine/src/zwaan_paged_kv_migrate.cpp`, `_seq.cpp` | `rollback_seq_range` ignored `exec_pins`/`mig_pending`, was non-atomic for `seq_id==-1`; `destroy_seq`/`reset_seq` omitted `mig_pending` | Pre-validate all targets atomically, reject `exec_pins>0`/`mig_pending`/`p0>p1`, check `mig_pending` on destroy/reset. Verified in `test_audit_regressions`. |
| `F4` | P1 | `engine/src/zwaan_paged_kv_seq.cpp` | `set_seq_isolation_domain` allowed spoofing reserved `"__private_seq_"` prefix, leaking destroyed sequences' cached prefixes | Reject `"__private_seq_"` prefix. Verified (`SPOOF reused=0`). |
| `F5` | P1 | `engine/src/zwaan_paged_kv_share.cpp` | Nested private forks (`0→1→2`) failed; `prefix_len < -1` not rejected; no `ref_count` rollback on mid-loop seal failure | Reject `prefix_len < -1`, allow nested private fork preserving original key, rollback `ref_count` on error. Verified (`NESTED 0→1→2` in integration + unit tests). |
| `F6` | P1 | `engine/src/zwaan_paged_kv_migrate.cpp` | `complete_migration_locked` committed `tier/slot/state` and freed `old_slot` before verifying destination checksum | Verify destination checksum first; on mismatch free `new_slot`, restore `mig_prev_state`, clear `mig_pending`, preserve source. Verified with real GPU byte flip. |
| `F7` | P1 | `engine/src/zwaan_qwen2_runner.cpp` | `eval_ubatch` lacked RAII rollback guard around `pplan`/`plan` on throw | Added `PlanGuard` calling `abort_active_plan()` unless settled. |
| `F8` | P1 | `tests/test_native_z2.py`, `.github/workflows/ci.yml` | Checked `("gpu","igpu")` instead of `!= "cpu"`, silently skipping GPU paths (`device_kind='discrete_gpu'`); CI omitted Z2 tests | Fixed check + wired `test_native_z2.py` and `test_zwaan_paged_kv` into `ci.yml`. Verified `2/2` on SM86 & SM75. |
| `F9` | P1 | `.github/workflows/nightly.yml` | Run `50466780284` failed configuring `-S ggml-substrate/ggml` directly | Fixed to `-S engine/cmake/ggml_substrate`, delete `examples`, add `test_zwaan_paged_kv` ASan/UBSan/LSan. Loader ASan+UBSan+LSan passed cleanly locally (`0` leaks). |
| `F10` | P2 | `engine/src/zwaan_qwen2_lifecycle_seq.cpp`, `_runner.cpp` | `prepare_batch_write` error & pre-launch overwrite cancel falsely invalidated context; `kv_migrate_seq` cleared logits before attempting migration | Only invalidate on `whole_is_overwrite && offset > 0`; roll back pre-launch overwrite cancel; run `migrate_seq` before clearing logits/bumping generation. |
| `F11` | P2 | `engine/src/zwaan_qwen2_runner.cpp`, docs, `bench_zwaan_z2.cpp` | Unconditional 256-row slab padding inflated tiny CPU/Standard contexts (`0.75→3.00 MiB` at `n_ctx=64`); misleading sync/async/auto-cache/zero-copy/memory wording | Scope 256-row padding to `use_gpu_kv && use_flash_attn_`; corrected design/validation/ABI docs; upgraded benchmark to multi-trial with separated memory & TTFT metrics. |
| `F12` | P2 | `zwaan/native.py`, `engine/src/zwaan_paged_kv_alloc.cpp` | Missing `hasattr` guards; unchecked `align_up_sz`; `rot_handles_` omitted from `total_bytes` | Added `hasattr` guards, `checked_align_up_sz`, and `rot_handles_[0].capacity` accounting. |
| `F13` | P3 | `engine/src/zwaan_paged_kv_migrate.cpp`, `_lifecycle_seq.cpp`, tests | Intra-batch promote could evict sibling block; `reset()` ignored `reset_seq` error; `migrate_seq` status mapping; test harnesses hardcode `n_threads=4` (2:1 spin thrashing on 2-vCPU Colab VM) | Fixed pin-before-promote, `reset()` propagation, and error mapping. Hardcoded `n_threads=4` in Z2 C++ test harnesses left as non-blocking P3 note. |

*Non-blocking P3 notes remaining:* `has_checksum` bool vs `checksum != 0` sentinel; `destroy_locked()` skipping event wait under test-only `fault_.skip_transfer_completion`; hardcoded `n_threads=4` in Z2 C++ harnesses (patched locally in Colab runner only).

## 3. Independent Validation Matrix

| Suite | Environment | Result | Notes / Honest Scope |
| --- | --- | --- | --- |
| Strict C99 header (`-std=c99 -Werror -pedantic`) | GCC `16.2.1` | **PASS** | Zero backend types |
| `test_zwaan_c99_abi` (`dlopen`, ABI mismatch, 46 symbols) | SM86 & SM75 | **PASS** | `impl=zwaan_native backend=cuda devices=2` |
| `alpha.3` client binary vs `alpha.4` `.so` | Local | **PASS** | `abi=1` backward compatibility verified |
| F2 undersized `paged_params` (ASan+UBSan) | Local | **PASS** | `ZWAAN_STATUS_ABI_MISMATCH`, 0 ASan/UBSan errors |
| `test_zwaan_native_loader` (ASan+UBSan+LSan) | Local | **PASS** | 0 leaks (confirms nightly `50466780284` was CMake config only) |
| `test_zwaan_paged_kv` (Release) | SM86 & SM75 | **440 passed, 0 failed** | Includes `test_audit_regressions` (F1, F3–F6, real GPU byte flip) |
| `test_zwaan_paged_kv` (ASan+UBSan+LSan) | CPU | **288 passed, 0 failed** | GPU subtest skipped (ASan VA shadow caused `ggml_cuda_init` OOM) |
| `test_zwaan_paged_kv` (TSan) | SM86 + CPU | **440 passed, 0 failed** | 0 races / deadlocks |
| `compute-sanitizer` (`memcheck`/`racecheck`/`initcheck`/`synccheck`) | SM86 RTX 3050 Ti | **0 errors / 0 hazards** | `440/440` passed under all 4 tools |
| `compute-sanitizer --tool memcheck` | SM75 Tesla T4 | **0 errors** | `440/440` passed (`memcheck` only on T4) |
| `compute-sanitizer --tool memcheck` (`probe_mig_exact`) | SM86 RTX 3050 Ti | **0 errors** | Full `Qwen2Runner` paged `f16`/`q8_0`/`q4_0` + COW + migration |
| `test_zwaan_z2_integration` | SM86+CPU & SM75+Xeon (`nt=2`) | **1043 passed, 0 failed** | All 10 configs `0.000e+00` bit-exact; includes nested fork `0→1→2`, overwrite error/cancel safety |
| `test_zwaan_z2_boundary` (real byte flip) | SM86+CPU (`99` rows) / SM75 GPU (`51` rows) | **PASS** (`6/6` / `3/3`, `kv_viol=0`) | CPU half skipped on 2-vCPU Colab (`>600s`); full CPU+CUDA ran locally |
| `probe_mig_exact` (partial block `p=19`, `Host↔Gpu` + auto-promote) | SM86 & SM75 | **`0.000000e+00`** (`f16`/`q8_0`/`q4_0`) | Matched-shape proves migration preserves KV bits exactly |
| `probe_stress_10k` (seed `0x2A4B5C6D` + 50× recreate) | SM86 & SM75 | **PASS** | `ok=5201 aborts=277 forks=35 mig=2001 cow=38 evict=20 gpu/host=0`, `rss_delta=+0KiB`, `vram_delta=+0MiB` |
| `test_zwaan_native_z1` (`q4_k_m`) | SM86 | **332 passed, 0 failed** | `Serial B=1x4: 263.3 tok/s`, `Batched B=4: 761.4 tok/s` |
| `test_zwaan_sampling` | SM86 & SM75 | **257 passed, 0 failed** | Zero regression |
| `pytest tests/test_native_z2.py` | SM86 & SM75 | **2 passed, 0 failed** | Actual GPU path executed (`discrete_gpu`) |
| `pytest tests/ -k "not live"` | Local (GPU) | **108 passed, 21 skipped, 2 deselected** | Includes `test_validation_runner`, `test_ci_workflows`, `test_pr_policy`, `test_import_hygiene`, `test_python_client` |
| `cargo fmt`, `clippy -D warnings`, `daemon_integration` | Local | **PASS** (`daemon_integration 3/3`) | Loopback HTTP tests run outside sandbox |

*Note on Colab T4 environment:* The free T4 VM provided `2` vCPUs (`driver 580.82.07`, `14912 MiB` VRAM). To avoid a `>40 min` 2-vCPU CUDA rebuild, the T4 v2/v3/v4 runner installed `zwaan-inference[cuda]==0.1.0a3` strictly for the official `1579b02` `libggml*.so` + `libggml-cuda.so` + `cu12` runtime, compiled the fresh audited `audit/z2-alpha4` engine against it (`33 s`), and executed all GPU tests and benchmarks. Session `zwaan-t4-audit2` was terminated immediately afterwards (`No active sessions found`).

## 4. Numerical Divergence Investigation (`probe_divergence`)

- **Matched physical layout (`bat_cont` vs `bat_paged(B=1)`):** **`0.000000` bit-exact** on CPU `s2`, CPU `s4`, SM86 `s2`, and SM86 `s4`. This confirms zero Z2 block-mapping, mask, position, or COW bug.
- **CPU `p200_s4_div` also diverged** (omitted from pre-audit report): `seq=3 step=2`, `9396 (14.0059)` vs `17951 (14.0016)` (**margin `0.0043`**), `max_abs=0.4478`, `rms=0.0796`, `top5=5/5`. CPU `p208` (16-aligned) was `0.000000` bit-exact.
- **SM86 `p200_s2_div`:** `seq=1 step=2`, `solo_cont` `271 (15.2631)` vs `13 (15.2086)` (**margin `0.0546`**); `bat_cont` flipped to `13 (15.2271)` vs `271 (15.1747)` while `bat_paged(B16)` stayed `271 (15.4681)` vs `13 (15.3489)`, `max_abs=0.4680`, `top5=5/5`. `solo_cont` vs `bat_cont` itself also flipped `271 -> 13` (`max_abs=0.3842`).
- **First divergent tensor (step 1):** CUDA `attn_out-0` (`4.49e-5` s2, `6.28e-5` s4); CPU `attn_out-3` (`3.07e-3` s2) / `attn_out-2` (`5.81e-4` s4).
- **Root cause:** Pre-existing cross-shape/block-offset floating-point drift amplified across 24 layers near near-tie tokens (`0.004–0.13` margins), NOT a Z2 defect. Existing tolerances (`0.2` logit / `0.05` log-prob) are preserved unchanged.

## 5. Z2.4 Empirical Reuse-Boundary Sweep (Benny Labs Protocol)

Never hardcodes the externally reported `784`-token hybrid interval. Dense Qwen2 exact `0.0` parity aligns with `n_ubatch=64` microbatch shape boundaries (`p=64`, `256`), while retained prefix KV bytes remained exact across all non-fault rows (`kv_byte_violations=0`). `corrupt_kv_block` now flips an actual byte inside the physical slab tensor (`real_byte_corruption_checksum_detected`).

| Host / Backend | KV Type | `n` | Exact `0.0` | Greedy | Max Abs | Min Top-5 | Retained KV Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| i5-11300H CPU | `f16` / `q8_0` / `q4_0`* | 15 each | 4 / 15 / 15 | 15/15 | `0.4679` / `0.0000` / `0.0000` | 5 / 5 / 5 | 15/15 each |
| RTX 3050 Ti SM86 | `f16` / `q8_0` / `q4_0`* | 16 each | 2 / 2 / 2 | 16/16 | `0.4137` / `0.4879` / `3.4919` | 5 / 5 / 3 | 16/16 each |
| Tesla T4 SM75 | `f16` / `q8_0` / `q4_0`* | 16 each | 2 / 2 / 2 | 16/16 | `0.4940` / `0.5254` / `3.5404` | 5 / 5 / 3 | 16/16 each |

*\*`Q4_0` KV stays strictly `EXPERIMENTAL` and off by default.*

## 6. Multi-Trial Benchmarks (`--trials 3`, Median `[min..max]`, Alternating Order)

Warmup pass before timing; identical model SHA256 and `prompt_hash`; idle-relative VRAM & RSS deltas. Static multi-sequence `eval_batch` (NOT continuous batching). `paged` GPU configs reserve an extra `8`-block host pool (`1.50 MiB`) included in `resv`.

### RTX 3050 Ti Laptop (SM 8.6, `thermal=48.0°C -> 64.0°C`, `trials=3`)

| Workload | Cont TTFT (ms) | Paged TTFT (ms) | Fork (ms) | Cont Dec (tok/s) | Paged Dec (tok/s) | Resv Cont / Paged (MiB) | Live Paged (MiB) | VRAM Δ Cont / Paged (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p200_s1` | `15.77` | `15.88` | `0.00` | `330.8` | `330.5` | `6.00 / 7.50` | `2.81` | `46.0 / 46.0` |
| `p2000_s1` | `149.32` | `149.52` | `0.00` | `309.2` | `308.3` | `24.00 / 25.50` | `23.81` | `66.0 / 66.0` |
| `p8000_s1` | `749.02` | `788.50` *(+5.3%)* | `0.00` | `265.0` | `261.5` *(-1.3%)* | `96.00 / 97.50` | `93.94` | `144.0 / 144.0` |
| `p200_s2_div` | `31.66` | `31.66` | `0.00` | `472.9` | `472.3` | `6.00 / 7.50` | `5.62` | `46.0 / 46.0` |
| `p200_s4_div` | `66.16` | `66.39` | `0.00` | `692.6` | `702.3` | `12.00 / 13.50` | `11.25` | `50.0 / 50.0` |
| `p200_s4_partial50` | `66.38` | **`53.44`** *(1.24×)* | `0.03` | `702.8` | `711.9` | `12.00 / 10.50` | `8.06` | `50.0 / 48.0` |
| `p200_s4_shared` | `66.40` | **`15.94`** *(4.17×)* | `0.04` | `706.6` | `712.0` | `12.00 / 7.50` | `4.69` | `50.0 / 46.0` |
| `p200_s8_shared` | `139.06` | **`15.76`** *(8.82×)* | `0.06` | `913.2` | `937.7` | `24.00 / 10.50` | `6.94` | **`64.0 / 50.0`** *(-21.9%)* |

### Tesla T4 (SM 7.5, `2` vCPU Colab, `trials=3`)

| Workload | Cont TTFT (ms) | Paged TTFT (ms) | Fork (ms) | Cont Dec (tok/s) | Paged Dec (tok/s) | Resv Cont / Paged (MiB) | Live Paged (MiB) | VRAM Δ Cont / Paged (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p200_s1` | `17.09` | `16.80` | `0.00` | `280.7` | `284.7` | `6.00 / 7.50` | `2.81` | `46.0 / 46.0` |
| `p2000_s1` | `155.27` | `159.86` *(+3.0%)* | `0.00` | `291.6` | `284.4` *(-2.5%)* | `24.00 / 25.50` | `23.81` | `66.0 / 66.0` |
| `p8000_s1` | `790.84` | `838.55` *(+6.0%)* | `0.00` | `261.2` | `255.5` *(-2.2%)* | `96.00 / 97.50` | `93.94` | `144.0 / 144.0` |
| `p200_s2_div` | `33.33` | `33.14` | `0.00` | `451.8` | `447.7` | `6.00 / 7.50` | `5.62` | `46.0 / 46.0` |
| `p200_s4_div` | `69.90` | `69.48` | `0.00` | `691.3` | `687.9` | `12.00 / 13.50` | `11.25` | `50.0 / 50.0` |
| `p200_s4_partial50` | `70.25` | **`61.23`** *(1.15×)* | `0.04` | `686.3` | `695.0` | `12.00 / 10.50` | `8.06` | `50.0 / 50.0` |
| `p200_s4_shared` | `70.18` | **`16.93`** *(4.15×)* | `0.07` | `691.1` | `570.6` *(-17.4%)* | `12.00 / 7.50` | `4.69` | `50.0 / 46.0` |
| `p200_s8_shared` | `150.65` | **`17.14`** *(8.79×)* | `0.12` | `872.3` | `858.6` *(-1.6%)* | `24.00 / 10.50` | `6.94` | **`64.0 / 50.0`** *(-21.9%)* |

### Intel i5-11300H CPU-only (`thermal=53.0°C -> 91.0°C`, `trials=3`)

| Workload | Cont TTFT (ms) | Paged TTFT (ms) | Fork (ms) | Cont Dec (tok/s) | Paged Dec (tok/s) | Resv Cont / Paged (MiB) | RSS Δ Cont / Paged (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p200_s1` | `656.02` | `747.15` *(+13.9%)* | `0.00` | `75.2` | `65.7` *(-12.6%)* | `6.00 / 6.00` | `25.2 / 25.2` |
| `p2000_s1` | `8682.47` | `8827.75` | `0.00` | `51.3` | `49.2` | `24.00 / 24.00` | `61.8 / 61.8` |
| `p8000_s1` | `53094.6` | `52221.2` | `0.00` | `26.2` | `27.1` | `96.00 / 94.12` | `135.5 / 133.6` |
| `p200_s4_partial50` | `3201.75` | **`2057.53`** *(1.56×)* | `0.03` | `134.0` | `136.6` | `12.00 / 9.00` | `20.4 / 8.2` |
| `p200_s4_shared` | `3004.00` | **`819.22`** *(3.67×)* | `0.04` | `132.4` | `127.3` | `12.00 / 6.00` | `20.4 / 19.4` |
| `p200_s8_shared` | `6336.04` | **`798.32`** *(7.94×)* | `0.07` | `148.4` | `150.3` | `24.00 / 8.44` | `29.9 / 20.1` |

*Raw local evidence:* `/tmp/z26-bench-sm86-fixed.json`, `/tmp/z26-bench-cpu-fixed.json`, `/tmp/z24-boundary-sm86-fixed.json`, `/tmp/t4-z26-bench-fixed.json`, `/tmp/t4-z24-boundary-gpu-fixed.json`, `/tmp/t4-v4-summary.json`.

## 7. Hardware Status & Remaining Z3 Prerequisites

- **`VERIFIED`:** Linux `x86_64` CPU (AVX2), RTX 3050 Ti (`SM 8.6`), Tesla T4 (`SM 7.5`).
- **`NOT_TESTED`:** L4 (`SM 8.9`), A100 (`SM 8.0`), Blackwell (`SM 10.0/12.0`), ROCm/HIP, Metal, Windows, Linux ARM64.
- **`EXPERIMENTAL`:** `Q4_0` KV cache (off by default).
- **`UNSUPPORTED`:** Continuous batching (`Z3`), native Gemma 4/Qwen4 hybrid recurrent-state reuse (`Z4`), automatic cross-request prefix caching on public C ABI, true block-table paged attention.
- **Z3 prerequisites:** Maintain separate authorization before starting Z3; evaluate mask-fill coalescing at high batch/context counts (likely contributing to T4 `p200_s4_shared` variance); keep contiguous `NativeKvCache` as differential oracle.
