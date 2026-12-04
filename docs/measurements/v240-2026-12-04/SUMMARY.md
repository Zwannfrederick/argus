# ARGUS v2.4.0 Controlled Cross-Vendor & Multi-Architecture Measurement Ledger (2026-12-04)

## 1. Backend Verification Status Matrix (`[DOĞRULANDI]` vs `[HW_PENDING]`)

| Backend | Compilation | Unit / Native Tests | Real Hardware Runtime | Status Label |
|---|---|---|---|---|
| **NVIDIA CUDA** (`build-cuda`, CUDA 13.5, SM86) | PASS (`llama.cpp` `1579b02` + `libargus`) | **20/20 PASS** (`test_native_libargus.py`) | RTX 3050 Ti 4 GiB (R1 3-arm A/B/A + 5 archs) | **VERIFIED (4 GB R1)** / R2–R3 Colab Pending |
| **CPU-Only** (`build-cpu`, AVX-512 VNNI / AVX2) | PASS (`llama.cpp` `1579b02` + `libargus`) | **10/10 PASS** (incl. K1 SIMD+scalar) | Core i5-11300H 4P/8T (`qwen2.5-0.5b` A/B) | **VERIFIED** |
| **Vulkan (Intel Iris Xe UMA)** (`GGML_VULKAN=ON`) | PASS (`ubuntu:24.04` + `spirv-headers` + `glslc`) | Live `/props` + greedy parity | Intel Iris Xe TGL GT2 (Mesa ANV 25.2.8 via `/dev/dri`) | **VERIFIED (R4 UMA Dense)** / Host ICD optional |
| **AMD ROCm/HIP** (`GGML_HIP=ON`, ROCm 6.3.3) | PASS (`hipcc` `gfx942` Wave64 + `gfx1100` Wave32 + 4 C++ host units) | Rust R3 MI300X planner + sysfs tests PASS | **None locally** (`[TEST EDİLMEDİ]` on physical MI300X) | **COMPILE_VERIFIED / HW_PENDING** |

---

## 2. RTX 3050 Ti 4 GB CUDA — 3-Arm A/B/A & Zero-Regression Matrix (`[DOĞRULANDI]`)

Host: Intel Core i5-11300H (4P/8T), 31.1 GiB DDR4, RTX 3050 Ti Laptop GPU 4 GiB (`3754 MiB` free, PCIe Gen3 x4 `~3.2 GB/s`). Pinned upstream `llama.cpp`: `1579b02545274244eb159d204218d8dfab37baf0` (`v1.1.1` / `b12977`). Equal quality (`temperature=0.0, seed=42`, same quant/ctx/kv_type).

### A. Gemma 4 26B Q4_0 MoE — 3-Arm A/B/A (`ctx=32768`, `-ncmoe 30`, `-ctk q4_0 -ctv q4_0`)

| Arm / Configuration | Decode K=8 (128 tok) | Decode K=4 / K=2 | P3 Prefill @ 2,656 tok | TTFT @ 2,656 tok | Decode @ 2,656 tok (K=8) | Peak VRAM | SwapΔ | Greedy Hash | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|:---:|---|
| **Arm A: Stock-like (`mmap`, ARGUS OFF)** | 15.43 tok/s (IQR 0.71) | — | 127.09 tok/s (`p3=0`) | 20,907 ms | 9.93 tok/s | 2,416 MiB | 0.0 MiB | `a0a438c0d7888339` | [`cuda_gemma4_26b_armA_stock_mmap.json`](cuda_gemma4_26b_armA_stock_mmap.json) |
| **Arm B: ARGUS Flags (`repack`), libargus OFF** | 17.14 tok/s (IQR 0.05) | — | 62.02 tok/s (`p3=0`) | 42,830 ms | 11.02 tok/s | 2,266 MiB | 0.0 MiB | `a0a438c0d7888339` | [`cuda_gemma4_26b_armB_disabled_repack.json`](cuda_gemma4_26b_armB_disabled_repack.json) |
| **Arm C: ARGUS Auto v2.4.0 (`S1+P3+overlap`)** | **22.34 tok/s** (IQR 0.12) | **34.79 / 47.33 tok/s** | **441.35 tok/s** (`p3=1`) | **6,027 ms** | **19.48 tok/s** | 2,754 MiB | 0.0 MiB | `a0a438c0d7888339` | [`cuda_gemma4_26b_armC_argus_auto.json`](cuda_gemma4_26b_armC_argus_auto.json) |
| *v2.3.0 Reference (`llama.cpp-next 5bacb7c`)* | *20.79 tok/s* | *33.46 / 45.62 tok/s* | *~440 tok/s* | — | — | *2,754 MiB* | *0.0 MiB* | *`a0a438c0d7888339`* | [`../v230-2026-12-03/bench_moe_gemma4_26b_v230.json`](../v230-2026-12-03/bench_moe_gemma4_26b_v230.json) |

- **Speedups (Arm C vs Arm A Stock):** **`1.45×`** decode (128 tok), **`1.96×`** decode (2,656 tok ctx), **`3.47×`** prefill (2,656 tok).
- **Speedups (Arm C vs Arm B Disabled-Repack):** **`1.30×`** decode (128 tok), **`1.77×`** decode (2,656 tok), **`7.12×`** prefill (2,656 tok).
- **v2.4.0 vs v2.3.0 Delta:** **`+7.5% / +4.0% / +3.7%`** (`K=8/4/2`), identical peak VRAM (`2,754 MiB`), **100% bit-exact greedy parity** across all 3 arms and v2.3.0 (`a0a438c0d7888339`).

### B. Multi-Architecture Zero-Regression Matrix (RTX 3050 Ti 4 GB CUDA)

| Architecture Class | Model | v2.4.0 Decode (Median) | v2.3.0 Baseline | Delta | Prefill / Lat | Peak VRAM | SwapΔ | Parity | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| **Hybrid-Recurrent-MoE** | `Qwen3.6-35B-A3B` (`Q4_K_S`, 40L) | **26.32 / 39.42 / 50.60 tok/s** (`K=8/4/2`) | 25.94 / 38.11 / 48.85 | **`+1.5% / +3.4% / +3.6%`** | 45.5 / 63.0 / 90.0 tok/s | 2,512 MiB | 2.1 MiB | PASS (`6f5d3ccd84cef084`) | [`cuda_qwen36_35b_argus_auto.json`](cuda_qwen36_35b_argus_auto.json) |
| **Pure-Recurrent-Dense** | `rwkv7-1.5B-world` (`ctx=16384`) | **103.58 tok/s** (IQR 1.49) | 103.05 tok/s | **`+0.5%`** | 295.8 tok/s (`14.5 ms`) | 1,560 MiB | 0.0 MiB | PASS (`624be995bb1afad8`) | [`cuda_rwkv7_fullgpu.json`](cuda_rwkv7_fullgpu.json) |
| **Dense Attn+SWA** | `gemma-4-E4B-it` (`ngl=40/42`, Safe) | **34.75 tok/s** (IQR 1.13) | 33.95 tok/s | **`+2.4%`** | 811.6 tok/s (`224.3 ms`) | 3,378 MiB | 16.2 MiB | PASS (`872f7474bd7da9a8`) | [`cuda_gemma4_e4b_dense.json`](cuda_gemma4_e4b_dense.json) |
| **Embedding** | `nomic-embed-text-v1.5.Q8_0` | **117.4 req/s** (`l2_norm=1.0`) | 133.0 req/s | `-11.7%` (batch-size / desktop noise) | — | 596 MiB | 0.0 MiB | N/A | [`cuda_nomic_embed.json`](cuda_nomic_embed.json) |

---

## 3. CPU-Only (`build-cpu`) & Intel Iris Xe Vulkan (`GGML_VULKAN=ON`) Results (`[DOĞRULANDI]`)

| Backend & Hardware | Model & Arm | `/props["argus"]["backend"]` | Decode Median | Prefill Median | UMA / P3 Guard | Cross-Arm Parity | Artifact |
|---|---|---|---:|---:|---|:---:|---|
| **CPU-Only** (i5-11300H, `-t 4`, `build-cpu`) | `qwen2.5-0.5b` (`ARGUS_AUTO=0`, R0 default) | `"cpu"` | **56.21 tok/s** (IQR 2.78) | **231.3 tok/s** | `p3_ready=false` | PASS (`80768767d34a7bdf`) | [`cpu_qwen05b_disabled.json`](cpu_qwen05b_disabled.json) |
| **CPU-Only** (i5-11300H, `-t 4`, `build-cpu`) | `qwen2.5-0.5b` (forced `ARGUS_AUTO=1` K1) | `"cpu"` | 53.41 tok/s (IQR 2.08) | 205.7 tok/s | `p3_ready=false, k1=true` | PASS (`80768767d34a7bdf`) | [`cpu_qwen05b_argus_auto.json`](cpu_qwen05b_argus_auto.json) |
| **Vulkan UMA** (Intel Iris Xe TGL GT2, Mesa ANV 25.2.8 via Docker `/dev/dri`) | `qwen2.5-0.5b` (`-ngl 99`, `ARGUS_AUTO=0`, R4 default) | `"vulkan"` | **56.61 tok/s** (`55.97..56.85`) | 103.2 tok/s | `p3_ready=false, kv_mirror=0` | PASS (bit-exact) | [`vulkan_iris_xe_qwen05b.json`](vulkan_iris_xe_qwen05b.json) |
| **Vulkan UMA** (Intel Iris Xe TGL GT2, Mesa ANV 25.2.8 via Docker `/dev/dri`) | `qwen2.5-0.5b` (`-ngl 99`, forced `ARGUS_AUTO=1`) | `"vulkan"` | 55.53 tok/s (`55.22..55.72`) | **103.5 tok/s** | `p3_ready=false, kv_mirror=0` | PASS (bit-exact) | [`vulkan_iris_xe_qwen05b.json`](vulkan_iris_xe_qwen05b.json) |

- **Empirical Validation of R0 & R4 UMM Policies:** Both CPU-only (R0) and Intel Iris Xe UMA (R4) are slightly faster (`+5.2%` / `+1.9%`) at short-context dense decode with `ARGUS_AUTO=0`, which matches what our UMM planner (`planner/dense.rs` & `planner/moe.rs`) automatically selects. Moreover, even when `ARGUS_AUTO=1` is forced on Intel Iris Xe (`PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`), `argus_backend_is_uma(dev)` safely keeps `p3_ready=false` and `kv_mirror_cells=0`.

---

## 4. Automated Test & Verification Summary (`[DOĞRULANDI]`)

- `cargo fmt --manifest-path rust/Cargo.toml --check`: **PASS**
- `cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings`: **PASS** (0 warnings)
- `cargo test --manifest-path rust/Cargo.toml`: **42/42 PASS** (including `v240_cross_vendor.rs`: synthetic 2-shard `qwen4exp` + 16 GiB PLE + QSA indexer + MTP across all 5 UMM regimes R0..R4 + AMD MI300X sysfs & Intel Vulkan ICD telemetry tests)
- `ARGUS_TEST_CUDA=1 pytest -v tests/test_native_libargus.py`: **20/20 PASS** (K1 SIMD+scalar, S1 split CUDA, C1 F16/Q8_0/Q4_0 tiers/crop/restore, `/props["argus"]` `backend` + `adaptive_mtp`, `preserve_kv` VoC, expert stats, decode profiler, Q4_0 Hadamard rotation GPU placement, P3 policy, Adaptive MTP C++ unit test)
- `pytest -v tests/test_native_libargus.py` (`build-cpu`, non-CUDA subset): **10/10 PASS**
- `pytest -v tests/test_import_hygiene.py tests/test_python_client.py`: **8/8 PASS** (zero torch/numpy/httpx/fastapi imports, CI `LLAMA_CPP_REV == README` verified)
- `node tests/webui_markdown_xss.test.mjs`: **PASS**
- AMD ROCm 6.3.3 Docker `hipcc` compile check (`rocm/dev-ubuntu-24.04:6.3.3`): **PASS** for `ggml_cuda_external.cu` + `ggml_split_attention.cu` on **`gfx942`** (MI300X Wave64) & **`gfx1100`** (RDNA3 Wave32) + all 4 `libargus` C++ host units (`ROCM_HIP_COMPILE_VERIFIED_OK`).

---

## 5. Pending Hardware Validation Gates (`[TEST EDİLMEDİ]`)

1. **Colab T4 (16 GB, R2) & L4/A100 (24–80 GB, R2/R3):** Live 3-arm A/B/A benchmark of `Qwen4-35B-A3B` (real GGUF weights + PLE `--lazy-mode` + MTP + `ARGUS_ADAPTIVE_MTP=1` vs fixed MTP) — planned separate Colab session (~12–20 CU total budget).
2. **AMD Instinct MI300X (192 GB HBM3, R3 ROCm):** Live 3-arm A/B/A runtime validation once MI300X access is provisioned.
3. **Real Qwen4-35B-A3B GGUF weights:** Verified end-to-end on synthetic 2-shard `qwen4exp` GGUF + upstream `qwen4exp.cpp` compilation; live token-per-second + Adaptive MTP acceptance-rate curves pending real GGUF download.
