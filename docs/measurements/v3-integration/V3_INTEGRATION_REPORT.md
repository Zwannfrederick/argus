# Zwaan Inference v3 — Integration Verification Report (`integration/v3-foundation`)

- **Date:** 2026-12-17
- **Integration Branch:** `integration/v3-foundation` (isolated worktree)
- **Merged Sources:** `faz0/engine-pivot` @ `5000a2e` (G3-P final) + `oss/zwaan-foundation` @ `740aeda` (`--no-ff`, `0` merge conflicts)
- **Base `main` (untouched):** `3877de5`
- **Hardware:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM, SM 8.6, 3,792 MiB usable), Intel Core i5-11300H (4 threads), 32 GiB RAM, Linux x86_64
- **Native Runtime `libllama.so` Dependency:** **0** (`VERIFIED`)

---

## 1. Native-Only Build & ABI Independence (`VERIFIED`)

Built strictly with `-DCMAKE_BUILD_TYPE=Release -DZWAAN_BUILD_REFERENCE=OFF -DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF` into a clean staged runtime directory containing only `libzwaan_native_{core,runtime,engine}.so*` and `libggml*.so*` (zero `libllama.so`, zero `libargus_*.so`):

| Artifact | `DT_RUNPATH` | `libllama` / `libargus` / `/home/` in `readelf -d` | Exported `zwaan_*` Symbols (`nm -D`) | `llama_*` Symbols |
| --- | --- | --- | ---: | ---: |
| `libzwaan_native_core.so` | `[$ORIGIN]` | **0** | internal C++ core | **0** |
| `libzwaan_native_runtime.so` | `[$ORIGIN]` | **0** | internal C++ runtime | **0** |
| `libzwaan_native_engine.so` | `[$ORIGIN]` | **0** | **35** (exact) | **0** |

- Strict C99 header compile & runtime smoke (`cc -std=c99 -Wall -Wextra -Werror`): `PASS: zwaan C99 ABI runtime check ok (impl=zwaan_native backend=cuda devices=2)`.
- Live canonical `zwaan_abi_bench` (`include/zwaan_engine.h`, `zwaan_*` symbols only): `"abi":"zwaan_v1","impl":"zwaan_native","runtime_libllama":false`.
- Live Rust RAII E2E (`g3_native_engine_end_to_end_zero_libllama` with `ZWAAN_NATIVE_ENGINE_LIB=.../libzwaan_native_engine.so`): PASS, `0` `libllama.so` entries in `/proc/self/maps`.

---

## 2. Three-Arm Performance Regression Gate (`n=5`, `VERIFIED`)

Arms: **A.** Vanilla `llama.cpp` `1579b02`, **B.** G3-P Native `5000a2e` (`libargus_native_engine.so`), **C.** Integrated Zwaan Native (`libzwaan_native_engine.so` via `zwaan_engine.h`). Raw JSON: [`v3_integration_perf_gate.json`](v3_integration_perf_gate.json).

| Workload (`Qwen2.5-0.5B-Instruct`, `n=5` median) | Vanilla `1579b02` Dec / Pf (`tok/s`) | G3-P `5000a2e` Dec (`tok/s`) | **Zwaan Native** Dec / Pf (`tok/s`) | Zwaan vs. G3-P | Zwaan vs. Vanilla | Load (Van → Zwn) | VRAM (Van → Zwn) | PSS (Van → Zwn) | Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `f16_kvf16_p256_d64` (warm) | `138.1` / `3,287.9` | `144.5` | **`144.2`** / `3,123.5` | `99.8%` | **`+4.3%`** | `553.6` → `427.0 ms` | `1,304` → **`1,034 MiB`** | `808` → **`540 MiB`** | EQ |
| `q4_0_kvf16_p256_d64` (warm) | `297.5` / `7,965.3` | `331.5` | **`331.8`** / `7,013.7` | `100.1%` | **`+11.5%`** | `309.7` → `208.5 ms` | `676` → **`408 MiB`** | `513` → **`430 MiB`** | EQ |
| `q4_k_m_kvf16_p256_d64` (warm) | `266.4` / `4,892.8` | `291.4` | **`291.9`** / `4,448.9` | `100.2%` | **`+9.5%`** | `323.2` → `222.2 ms` | `718` → **`450 MiB`** | `560` → **`463 MiB`** | EQ |
| `q4_k_m_kvq8_p256_d64` (warm, rot) | `256.7` / `4,608.1` | `280.4` | **`280.6`** / `4,258.1` | `100.1%` | **`+9.3%`** | `322.6` → `220.8 ms` | `712` → **`444 MiB`** | `561` → **`464 MiB`** | EQ |
| `q4_0_kvf16_p2048_d64` (warm) | `280.4` / `12,656.6` | `311.6` | **`311.4`** / `12,175.7` | `99.9%` | **`+11.0%`** | `312.8` → `207.8 ms` | `684` → **`414 MiB`** | `515` → **`431 MiB`** | EQ |
| `q4_k_m_kvf16_p4096_d64` (warm) | `242.6` / `10,910.0` | `264.5` | **`264.4`** / `10,507.1` | `100.0%` | **`+9.0%`** | `324.2` → `222.8 ms` | `752` → **`482 MiB`** | `566` → **`466 MiB`** | EQ |
| `q4_k_m_cold_p256_d64` (**cold**) | `254.0` / `3,307.5` | `267.2` | **`263.6`** / `1,860.3` | `98.7%` | **`+3.8%`** | `1,493.7` → `1,370.6 ms` | `718` → **`450 MiB`** | `560` → **`463 MiB`** | EQ |

### Full-Logits D2H vs. GPU Greedy Split (`ZWAAN_BENCH_FETCH_LOGITS=1` vs. `0`, `n=5`, `VERIFIED`)

| Workload (`256p/64d`, `F16` KV) | Vanilla `1579b02` | Zwaan Full Logits (`608 KiB` D2H/tok) | Zwaan GPU Greedy (`8 B` D2H/tok) | Hash |
| --- | ---: | ---: | ---: | --- |
| `F16` | `137.5 tok/s` | **`140.6 tok/s`** (`+2.2%`) | **`143.9 tok/s`** (`+4.7%`) | EQ |
| `Q4_0` | `296.4 tok/s` | **`312.4 tok/s`** (`+5.4%`) | **`330.3 tok/s`** (`+11.4%`) | EQ |
| `Q4_K_M` | `264.0 tok/s` | **`275.5 tok/s`** (`+4.3%`) | **`289.5 tok/s`** (`+9.6%`) | EQ |

Stage profile ([`zwaan_stage_profile.jsonl`](zwaan_stage_profile.jsonl)) confirms **`62/62` decode graph reuses** (`build=0.0 µs`, `alloc=0.0 µs`, `d2h=0.0 µs`, `sched_splits=1`), `Q4_0` steady decode `335.5 tok/s` (`62.7%` sustained DRAM ceiling), `Q4_K_M` `294.5 tok/s` (`62.2%`), `F16` `144.8 tok/s` (`76.7%`).

---

## 3. Allocation-Level VRAM Root Cause (`VERIFIED`)

Measured directly from vanilla `llama.cpp` verbose buffer reports and Zwaan Native's `NativeWeightModel::stats()` + `Qwen2Runner::stats()` + live `ggml_backend_dev_memory`:

| Case | Vanilla Breakdown (`W_gpu + KV + Comp + Ctx/Ovh = Total`) | Zwaan Native Breakdown (`W_gpu + KV + Comp + Ctx/Ovh = Total`) | Compute Workspace Delta | Total VRAM Saving |
| --- | --- | --- | ---: | ---: |
| `f16_ctx2048` | `942.43 + 24.00 + 305.77 + 31.80 = 1,304 MiB` | `942.43 + 24.00 + 34.01 + 33.56 = 1,034 MiB` | **`271.76 MiB`** | **`270 MiB`** |
| `q4_0_ctx2048` | `330.19 + 24.00 + 305.77 + 16.04 = 676 MiB` | `330.17 + 24.00 + 34.01 + 19.83 = 408 MiB` | **`271.76 MiB`** | **`268 MiB`** |
| `q4_k_m_ctx2048` | `373.73 + 24.00 + 305.77 + 14.50 = 718 MiB` | `373.71 + 24.00 + 34.01 + 18.29 = 450 MiB` | **`271.76 MiB`** | **`268 MiB`** |
| `q4_k_m_q8_2048` | `373.73 + 12.77 + 305.77 + 19.73 = 712 MiB` | `373.71 + 12.79 + 35.76 + 21.75 = 444 MiB` | **`270.01 MiB`** | **`268 MiB`** |
| `q4_k_m_ctx4096` | `373.73 + 51.00 + 308.02 + 19.25 = 752 MiB` | `373.71 + 51.00 + 36.26 + 21.04 = 482 MiB` | **`271.76 MiB`** | **`270 MiB`** |

**Root Cause:** Model GPU weights (`W_gpu`) and KV buffers (`KV`) are identical (`±0.02 MiB`), and CUDA context/driver overhead differs by only `+2–4 MiB`. The entire `268–270 MiB` saving comes from the **compute workspace logits reservation**: vanilla `sched_reserve` reserves `n_outputs = n_ubatch = 512` (`512 × 151,936 × 4 B = 296.75 MiB` logits tensor, overlapping `~25 MiB` of peak FFN activations inside `ggml_gallocr` → `305.77 MiB` compute buffer), whereas Zwaan Native reserves `n_outputs = 1` (`0.58 MiB` logits → `34.01 MiB` compute buffer) and expands dynamically only if a caller supplies a multi-output `logits_mask`. This difference scales with `(n_ubatch - 1) × n_vocab × 4 B` and is **not** a fixed constant across models with smaller vocabularies.

---

## 4. Correctness, CI, Packaging & Hygiene Summary (`VERIFIED`)

- **Differential & Correctness (linked against `libzwaan_native_*`, zero `libllama`):**
  - `801/801` intermediate tensors bit-exact (`0.00e+00`, [`zwaan_m4_differential.json`](zwaan_m4_differential.json))
  - `72/72` KV cache tensors bit-exact (`K_max=0, V_max=0`)
  - `384/384` free-running greedy tokens, `384/384` teacher-forced tokens, `96/96` multi-turn KV reuse tokens (`0.00e+00`)
  - `22/22` tokenizer parity cases (`100.0%`, `eog_match=True`, `streaming_utf8=True`, [`zwaan_m5_tokenizer.json`](zwaan_m5_tokenizer.json))
  - `10/10` attention/KV/rotation/FA/CPU combinations (`0.00e+00`, `cos=1.00000000`, [`zwaan_m7_matrix.json`](zwaan_m7_matrix.json)) + explicit `q4_0 + standard attention` rejection
  - `60/60` safety/cancel/reset/isolation tests (`runtime libllama: ABSENT`, cancel turnaround `40.84 ms`)
  - `85/85` weight materialization tests, `22/22` GGUF security tests, `4/4` `ArgusBufferPool`/residency tests (`vram_delta_MiB=0`)
- **CI & Packaging:**
  - `cargo fmt --all -- --check`: PASS; `cargo clippy --workspace --all-targets -- -D warnings`: PASS (0 warnings); `cargo test --workspace`: **75/75 PASS** including live `g3_native_engine_end_to_end_zero_libllama` via `libzwaan_native_engine.so`
  - `python3 -m pytest -rs tests/`: **63 passed, 21 skipped** (`test_native_libargus.py` opt-in legacy patched-llama.cpp suite)
  - `18/18` `.github` YAML files valid (`5` Discussion Forms, `8` Issue Forms); `bash -n` PASS; `actionlint` binary not installed locally (`NOT TESTED` locally — covered by `tests/test_ci_workflows.py` 21/21 checks + hosted CI)
  - Offline sdist (`312,473 B`, 91 entries) & wheel (`120,644 B`, 33 entries) built cleanly; clean venv installs from both wheel and sdist verified `zwaan` import, zero runtime deps, and `argus_cache` `DeprecationWarning` shim
- **Hygiene:** `0` secrets, `0` model weights/binaries/ELFs, `0` files `>= 1 MiB`, `0` personal absolute paths in active files, `0` broken links in active docs, `0` stale `Zwannfrederick/argus` links in active docs (`31` historical `docs/measurements/` files preserved unaltered).
