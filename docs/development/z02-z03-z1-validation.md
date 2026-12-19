# Z0.2 Cross-Hardware Validation, Z0.3 Kernel Investigation & Z1 Execution Report

**Branch:** `sprint/z02-z1`  
**Pinned Test Fixture:** `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (`qwen2.5-0.5b-instruct-q4_0.gguf`, rev `9217f5db79a29953eb74d5343926648285ec7e67`, SHA256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`, weight quant `Q4_0`) + local `qwen2.5-0.5b-instruct-q4_k_m.gguf` for `test_zwaan_native_z1` / `native_engine_live`  
**Tolerances (Unchanged):** `max_abs_logit_delta <= 0.2`, `max_abs_cold_token_logprob_delta <= 0.05`, exact greedy agreement across decode steps.

---

## 1. Hardware Inventory & Validation Scope

| Accelerator / Host | Architecture | Driver / Toolchain | Role in Matrix |
| :--- | :--- | :--- | :--- |
| Local CPU (`x86_64`) | AVX2/FMA | GGML `1579b02`, GCC | CPU Standard (`f16`), CPU FlashAttention (`q8_0`/`q4_0`), Z1.0/Z1.1 C++ & Rust CPU tests |
| NVIDIA RTX 3050 Ti Laptop GPU | Ampere (`8.6`, 3792 MiB) | Local CUDA build, GGML `1579b02` | Z0.2 27-cell source matrix + `z02_kv_probe`, Z0.3 A/B candidate, Z1.0/Z1.1 C++/Rust/Python live verification |
| NVIDIA Tesla T4 (Colab `zwaan-t4`) | Turing (`7.5`, 15360 MiB) | Driver `580.82.07`, CUDA Toolkit `13.0.88`, GCC `13.3.0`, 8 Xeon vCPUs / 50 GiB RAM | Clean-room PyPI `0.1.0a2` CUDA validation, Z0.2 27-cell SM75 source matrix + `z02_kv_probe`, Z1.0/Z1.1 C++/Python/bench verification |
| NVIDIA L4 / A100 | SM `8.9` / `8.0` | `NOT_TESTED` | Deferred (`NOT_TESTED`; no L4/A100 instance provisioned in this sprint) |

---

## 2. Distribution vs. Source Separation (`0.1.0a2` PyPI on Tesla T4)

Public PyPI validation (`zwaan-inference==0.1.0a2` + `zwaan-inference-cuda==0.1.0a2`) was executed **strictly isolated** from `/content/zwaan/out` and any source-built libraries:

1. **Initial failure preserved (`t4-pypi-010a2.json`):** `python3 -m venv` exited `1` because Colab's Python `3.13.18` image omits `ensurepip` (`python3.13-venv`). Outcome: `INFRASTRUCTURE_ERROR` (fixed in `tools/validation/run.py` by falling back cleanly to `uv venv --seed`).
2. **Second run (`t4-pypi-010a2-isolated.json`):** `cpu_install` + `plugin_install` + `plugin_uninstall` (`backend_discovery` + `cpu_inference_after_uninstall`) passed, but `backend_discovery` for CUDA returned `SKIP` (`NVIDIA-SMI couldn't find libnvidia-ml.so`) because `env.pop("LD_LIBRARY_PATH", None)` removed Colab's host driver path `/usr/lib64-nvidia`.
3. **Clean-room isolated T4 run (`t4-pypi-010a2-isolated-v2.json`):** Updated `tools/validation/run.py` preserves ONLY host NVIDIA driver directories (`p == "/usr/lib64-nvidia"` or dirs containing `libnvidia-ml.so.1` with zero `libggml*.so*` or `libzwaan*.so*`). On clean `zwaan-t4` (before uploading any source archive):
   - `cpu_install`: **PASS** (`zwaan_inference-0.1.0a2-py3-none-manylinux_2_28_x86_64.whl`)
   - `plugin_install`: **PASS** (`zwaan_inference_cuda-0.1.0a2`, `nvidia-cuda-runtime-cu12==12.9.79`, `nvidia-cublas-cu12==12.9.3.13`)
   - `backend_discovery`: **PASS** (`Tesla T4`, CC `7.5`, `zwaan_native` / `cuda`, mapped libraries strictly wheel + `/usr/lib64-nvidia` `libcuda.so.580.82.07`)
   - `plugin_uninstall`: **PASS** (clean CPU recovery, `cuda_plugin_importable=false`)
   - `cold_prefill`: **PASS**, `reset_and_reuse`: **PASS** (`0.0` bit-exact), `stale_prefix_fault`: **PASS** (`max_abs=11.094`, `greedy=0.75`)
   - Changed-shape lanes (`retained_prefix`, `incremental_prefill`, `rollback_reuse`, `failed_append_rollback`, `cancel_before_launch`): **FAIL** on `max_abs_logit_delta` (`0.426..0.498 > 0.2`, `max_cold_token_logprob_delta=0.0179..0.0220`, `greedy_agreement=1.0`).

**Conclusion:** The published PyPI `0.1.0a2` CUDA wheel is packaging- and SM75-compatible; prior failures were caused by runner environment isolation (`ensurepip` + `/usr/lib64-nvidia` stripping). Unresolved changed-shape CUDA numerical variance matches source builds on SM75/SM86.

---

## 3. Z0.2 — Cross-Hardware Numerical Validation Matrix

Matrix parameters across hardware:
- KV dtypes: `f16`, `q8_0`, experimental `q4_0`
- Prompts: `observatory_needle` (`ORBIT-7319`), `code_lookup` (`9E3779B9`), `multilingual_turkish` (`KUZEY-4821`)
- Context lengths: `128`, `512`, `2048` (`9` combinations per KV = `27` full cells on GPU)
- Microbatch shapes: `1`, `17`, `64` + matched warm prefix reuse + incremental tails (`tail=1` single-query & `tail<=17` multi-query)

| Run / Hardware | Outcome | Matched Warm Exact | KV Probe (`prefix_bytes_identical`, op) | `l0_max` (`f16 / q8_0 / q4_0`) | `mid_max` (`f16 / q8_0 / q4_0`) | Max Abs Logit Delta (`f16 / q8_0 / q4_0`) | Task Quality (`cold`: `obs+code` vs `q4_0`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CPU F16 Standard (`cpu-f16-std-z02.json`) | **PASS** | `6 / 6` | `True` (`standard`) | `0.0` / — / — | `0.0` / — / — | `0.0` / — / — | `6 / 6` (`obs+code`) |
| CPU FA Quant (`cpu-fa-quant-z02.json`, 8 cells) | **PASS** | `8 / 8` | `True` (`ggml_flash_attn_ext`) | — / `0.0` / `0.0` | — / `0.0` / `0.0` | — / `0.0` / `0.0` | `q8_0`: `4/4`; `q4_0`: `0/4` |
| RTX 3050 Ti SM86 CUDA (`cuda-z02-matrix.json`, 27 cells) | **FAIL** *(shape drift)* | `27 / 27` | `True` (`ggml_flash_attn_ext`) | `3.61e-4` / `3.70e-3` / `6.89e-2` | `0.0416` / `0.0593` / `0.8116` | `1.444` / `2.654` / `11.309` (`mean <= 0.131 / 0.281 / 1.286`, `min greedy 0.75 / 0.75 / 0.00`) | `f16` & `q8_0`: `6/6` `obs+code`, `0/3` `turkish`; `q4_0`: `1/9` |
| Tesla T4 SM75 CUDA (`t4-z02-matrix.json`, 27 cells) | **FAIL** *(shape drift)* | `27 / 27` | `True` (`ggml_flash_attn_ext`) | `1.66e-4` / `3.70e-3` / `6.89e-2` | `0.0313` / `0.0636` / `0.5087` | `1.306` / `2.786` / `12.823` (`mean <= 0.137 / 0.243 / 1.407`, `min greedy 0.75 / 0.75 / 0.00`) | `f16` & `q8_0`: `6/6` `obs+code`, `0/3` `turkish`; `q4_0`: `0/9` |

Key observations:
- **Zero KV cache corruption:** `prefix_bytes_identical == True` and `altered_kv_tensors == 0` on CPU, SM86 CUDA, and SM75 T4 across `f16`, `q8_0`, and `q4_0`.
- **Matched microbatch parity holds 100% across all GPUs (`54 / 54` cells):** Cold vs warm execution at identical microbatch shapes is bit-exact (`max_abs_logit_delta == 0.0`).
- **Two distinct sources of `q4_0` failure:** (1) On `Q4_0`, 4-bit KV quantization degrades `0.5B` exact retrieval even when cross-shape delta is `0.0` (CPU FA `q4_0`: `0/4` task pass); (2) Changed-shape execution (`prefill` `mma_f16` / `mul_mat_q` vs `decode` `fattn_vec` / `mul_mat_vec_q`) amplifies small single-layer differences across 24 layers.
- Note on `multilingual_turkish`: Qwen2.5-0.5B-Instruct Q4_0 raw prompt completion without ChatML formatting emitted date patterns even on `f16`/`q8_0` across both SM86 and SM75.

---

## 4. Z0.3 — Attention Kernel Numerical Investigation (SM86)

- **Mechanism inspected:** In `ggml-cuda` `fattn.cu:789-818, 886-940` and `fattn-vec.cuh:98-100`, on compute capabilities `< 890` (both SM75 and SM86), quantized K/V with `Q->ne[1] == 1` dispatches `BEST_FATTN_KERNEL_VEC` (`Q8_1` query quantization), whereas multi-row queries (`Q->ne[1] >= 2`) dispatch `BEST_FATTN_KERNEL_MMA_F16` (`F16` query + on-the-fly `K/V` dequant).
- **Candidate A evaluated (`cuda-z03-highprec-q.json`, `ZWAAN_FA_HIGH_PREC_QUERY=1`):** Padded `q_perm` and `inp_mask` to 3 rows via `ggml_pad` inside `zwaan_qwen2_graph.cpp` to dispatch `MMA_F16` for single-query decode too.
- **Measured A/B vs Baseline (SM86):**
  - `z03_kv_probe` (`p=200`): layer-0 attention error dropped **842×** for `q4_0` (`0.06893 -> 8.19e-5`) and **9.4×** for `q8_0` (`3.70e-3 -> 3.92e-4`), while layer-12 remained `0.59055` (`q4_0`, vs baseline `0.81161`) and `0.05377` (`q8_0`, vs baseline `0.05928`).
  - Matrix (`12` cells, `observatory_needle` + `code_lookup` × `128/512/2048`): end-to-end `q4_0` cross-shape max logit delta remained `3.722..9.889` (`cold_ub1_max=9.889`, `inc1_max=8.403`, `cold_task=0/6`, `inc1_task=1/6`), confirming that 24-layer amplification of upstream `mul_mat_q` vs `mul_mat_vec_q` deltas dominates once `Q8_1` query quantization is removed.
  - Decode throughput regression: `q4_0` dropped **-4.9%** (`288.02 -> 273.81 tok/s`) at `p=200` and **-3.5%** (`261.16 -> 252.09 tok/s`) at `p=1500`; `q8_0` dropped **-4.7%** (`288.00 -> 274.44 tok/s`) at `p=200` and **-1.6%** (`261.16 -> 256.88 tok/s`) at `p=1500`.
- **Decision (`NO-GO`):** Speculative padding edits were reverted; existing `BEST_FATTN_KERNEL_VEC` baseline is preserved and `Q4_0` KV remains **EXPERIMENTAL**.

---

## 5. Z1.0 Native Sampling & Z1.1 Multi-Sequence Execution

### Implemented Architecture
- **Z1.0 (`zwaan_sampling.h`, `zwaan_sampling.cpp`, C ABI v1 `zwaan_sample_next` & `zwaan_sample_next_ex`, Rust `SamplingExParams`, Python `SamplingParams`):**
  - Independent per-sequence `Pcg32Rng` (zero global mutable state); explicit `zwaan_seq_set_seed` protection (`explicit_seed_`) so default `seed=0` callers never overwrite an explicitly configured sequence seed.
  - Full parameter validation (`NaN`/±`Inf`, negative temperature, invalid `top_p`/`min_p`/`repeat_penalty`), safe `NaN`/`-Inf`/`+Inf` logit masking, deterministic lowest-token-ID tie-breaking.
  - Greedy, `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty` (single deduplicated scan over recent tokens), EOS & `stop_tokens` (`out_stopped`), streaming-safe UTF-8 + prefix holdback `stop_sequences`.
  - Preserves the 8-byte GPU greedy `gpu_argmax` fast path (`last_logits_d2h_us == 0`) whenever greedy without active penalties.
- **Z1.1 (`zwaan_kv_cache.{h,cpp}`, `zwaan_qwen2_runner.cpp`, `zwaan_qwen2_lifecycle_seq.cpp`, C ABI `zwaan_seq_{create,destroy,reset,set_seed}`, `zwaan_eval_batch`, Rust & Python bindings):**
  - Genuine single-graph batched `eval_batch` across active sequences sharing one immutable weight model (`NativeWeightModel`).
  - Explicit per-cell ownership (`cell_seq_id_`, `cell_pos_`), non-trivial causal mask rows isolating `(seq_id, pos)` pairs, transactional `prepare_batch_write` / `commit_batch_write` / `abort_batch_write` rollback across multi-ubatch execution, `seq_create` / `seq_destroy` / `seq_reset`, slot reuse, and KV pool reclamation (`OutOfMemory` vs `ContextOverflow`).

### Performance & Throughput (`zwaan_abi_bench` + `test_zwaan_native_z1`)

| Benchmark (`p=200, d=64, greedy, last_logits_d2h_us=0`) | RTX 3050 Ti (SM86) | Tesla T4 (SM75) |
| :--- | :--- | :--- |
| Single-seq `f16` decode / prefill / TTFT / VRAM | `306.60 tok/s` / `6112.44` / `32.72 ms` / `404 MiB` | `315.34 tok/s` / `4893.55` / `40.87 ms` / `406 MiB` |
| Single-seq `q8_0` decode / prefill / TTFT / VRAM | `287.94 tok/s` / `5616.65` / `35.61 ms` / `398 MiB` | `300.45 tok/s` / `4316.97` / `46.33 ms` / `400 MiB` |
| Single-seq `q4_0` decode / prefill / TTFT / VRAM | `253.68 tok/s` *(cold load)* / `390 MiB` | `297.07 tok/s` / `4390.83` / `45.55 ms` / `392 MiB` |
| Multi-seq `B=4` Serial (`B=1x4`, 16 steps) vs Single-Graph Batched (`B=4`) | `249.3 tok/s` -> **`737.5 tok/s`** (**2.96×**, `vram_free=3293 MiB` identical) | `243.3 tok/s` -> **`794.6 tok/s`** (**3.27×**, `vram_free=14445 MiB` identical) |

---

## 6. Capability Classification & Handoff

| Capability | Status | Evidence |
| :--- | :--- | :--- |
| CPU (`f16` standard, `q8_0` FA) KV prefix reuse & Z0.2 matrix | **VERIFIED** | `cpu-f16-std-z02.json` (`PASS`), `cpu-fa-quant-z02.json` (`PASS`), `test_zwaan_native_z1` |
| CUDA SM86 & SM75 matched-shape cold/warm parity & KV byte integrity | **VERIFIED** | `27/27` SM86 + `27/27` SM75 matched warm `0.0`, `kv_probe` `prefix_bytes_identical=True` |
| Public PyPI `0.1.0a2` CUDA wheel install & SM75 T4 execution | **VERIFIED (packaging/runtime)** / **FAIL (cross-shape)** | `t4-pypi-010a2-isolated-v2.json` |
| Z1.0 Native sampling (C++, C ABI, Rust, Python) & 0-D2H greedy fast path | **VERIFIED** | `test_zwaan_sampling` (`257/257`), `test_zwaan_native_z1` (`332/332`), `test_native_z1.py`, `zwaan_abi_bench` (`last_logits_d2h_us=0`) |
| Z1.1 Multi-sequence lifecycle & single-graph batched `eval_batch` (CPU + SM86 + T4) | **VERIFIED** | `test_zwaan_native_z1` (`332/332` on CPU+SM86 & CPU+T4), Rust `native_engine_live`, `test_native_z1.py` |
| CUDA changed-microbatch shape strict `0.2` logit parity (`f16` / `q8_0`) | **INCOMPLETE / KNOWN LIMITATION** | Reproducible `~0.43..1.44` (`f16`), `~2.65..2.79` (`q8_0`) across SM86 & SM75 |
| CUDA `q4_0` KV cache quantization | **EXPERIMENTAL** | `11.31..12.82` cross-shape logit delta and `0/4`–`1/9` task retrieval degradation |
| Z0.3 `MMA_F16` single-query padding candidate | **REJECTED (`NO-GO`)** | Reverted; `-1.6%..-4.9%` decode slowdown with `3.72..9.89` residual drift |
| L4 (`8.9`) / A100 (`8.0`) physical execution | **NOT_TESTED** | Not provisioned |
| Z2 continuous batching / paged KV / scheduler | **NOT_STARTED** | Intentionally held per sprint boundary directive (`Z2` requires explicit maintainer authorization) |
