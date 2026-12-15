# ARGUS v2.6.0 Upstream Backports Hardware Validation Ledger (2026-12-15)

**Test System:** Intel Core i5-11300H (4P/8T) · NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GiB GDDR6, driver `620.85.02`, SM86) · 32 GiB DDR4 (`18 GiB` available RAM during runs) · Arch Linux · GCC `16.2.1` · `llama.cpp` pinned at `1579b02545274244eb159d204218d8dfab37baf0`.

**Baseline vs Candidate:**
- **Baseline (`A`):** `v2.6.0` (`77b83de9`, pre-existing SM86 Release `build-cuda/bin` snapshot, `ldd`-isolated via `LD_LIBRARY_PATH`).
- **Candidate (`B`):** Combined 4 upstream backports integrated cleanly into `integrations/llama.cpp/argus.patch` (SHA-256 `76a25c0eeed14643936c25076946d55603095477a8f60b66e7d1a357aa2384c8`, 17 disjoint `llama.cpp` source files; verified one-pass `git apply --check`, `git apply`, and `git apply --reverse --check` on clean `1579b025`):
  1. `experiment/qwen4-hc-post-fusion` (`237c231` → merge `9f8e70f`, `llama.cpp #33707`)
  2. `experiment/qwen4-q8-sparse-decode` (`060d705` → merge `1e7a7c1`, `llama.cpp #33682`)
  3. `experiment/hybrid-checkpoint-spacing` (`30c1992` → merge `6a6b088`, `llama.cpp #34101`)
  4. `experiment/qwen4-ple-direct-conv` (`87b3a39` → merge `6fcf66f`, `llama.cpp #34164`)

**Model:** `Qwen4-35B-A3B-Q4_K_M` (3 shards, 882 tensors; 80 merged `hc_*_down_inject.weight` tensors; `blk.1.ple_conv1d.weight` = `BF16` `(4, 8192)`; `qwen4exp.attention.indexer.top_k = 2048`) + sidecar `mtp-Qwen4-35B-A3B-Q4_0.gguf`.

---

## 1. Backend Ops & Control-Plane Suites (`[DOĞRULANDI]`)

| Suite | Scope / Target | Result |
|---|---|---|
| `test-backend-ops -b CUDA0 -o DSV4_HC_POST` | Baseline `v2.6.0` & Candidate (`#33707`) | **19/19 PASS** (both arms) |
| `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT` | Candidate (`#33682`), incl. `hsk=256 hsv=256 kv=32768 nb=1 q8_0 n_kv_max=2048` | **4,638/4,638 PASS** |
| `test-backend-ops -b CPU -o CONV_2D_DW` | Candidate (`#34164`), incl. `bf16`, `dilation=3`, `4×1` PLE shape | **18/18 PASS** |
| `test-backend-ops -b CUDA0 -o CONV_2D_DW` | Candidate (`#34164`) | **15/15 PASS** (3 `bf16` cases cleanly `not supported [CUDA0]`) |
| `tests/cpp/test_ggml_split_attention.cpp` | ARGUS CUDA parallel HEA / S1 / K1 exactness | **PASS** (`4.89e-08`–`4.66e-07`, `identical_to_f16_mirror=1`, `max_vs_serial=1.19e-07`) |
| `cargo fmt --check` + `cargo test` | Rust workspace (`argus-core`, `argusd`, `argus-cli`) | **66/66 PASS** |
| `.venv/bin/pytest -q` | Python SDK + import hygiene | **11/11 PASS** (`21 skipped` — no local `stories15M.gguf` / `qwen2.5-0.5b`) |

---

## 2. Qwen4 HC-Post Fusion (`#33707`) & MTP Parity (`GO`)

- **GGUF Dispatch Check:** All 80 `hc_attn_down_inject` / `hc_ffn_down_inject` tensors in `Qwen4-35B-A3B-Q4_K_M` use merged `w_down_inject`, which emits the 3-op `SIGMOID -> SCALE -> DSV4_HC_POST` graph targeted by `#33707`.
- **Suite 1 (`f16` `-nkvo`, CPU KV, `prompt_n=34`, `n_predict=48`, 6 warm repeats):**
  - Greedy token IDs (`return_tokens=true`): **48/48 exact match** across `A1`, `B`, `A2` (`tok_hash = d443770eb3557b37`).
  - Warm median: `6.15` (`A1`) / `6.08` (`B`) / `5.86` (`A2`) tok/s; peak VRAM `3,008 / 3,006 / 3,200 MiB`.
- **Suite 1b (`ARGUS_AUTO=1 ARGUS_DYNAMIC_RAM=0`, `f16` `-nkvo`, `CUDA0 KV=80 MiB` `mem_idx` + `320 MiB` GPU mirror, `prompt_n=34`, `n_predict=48`, 6 warm repeats):**
  - Greedy token IDs: **48/48 exact match** across `A1`, `B`, `A2` (`tok_hash = 6281955f708ba43e`); peak VRAM identical at **`3,440 MiB`**.
  - Warm median: `14.01 ± 4.01` (`A1`) / `10.62 ± 5.95` (`B`) / `14.00 ± 5.83` (`A2`) tok/s. Host had `18 GiB` available RAM against `17.3 GiB` MoE weights (`rss=11.3 GiB` resident, high page-cache jitter), so **no standalone decode speedup is claimed for `#33707`** on this host state; gate passed on exact parity, `19/19` CUDA op tests, and zero VRAM overhead.
- **MTP A/B (`mtp-Qwen4-35B-A3B-Q4_0.gguf`, `--spec-draft-n-max 2`, `-c 4096`, `-ctk q8_0 -ctv q8_0`, `prompt_n=15`, `n_predict=48`, 3 warm repeats):**
  - Greedy token IDs: **48/48 exact match** (`tok_hash = f9ad7bf019cdcfed`).
  - Draft acceptance: identical **`25/41` (`61.0%`)** on every repeat in both Base and Candidate; peak VRAM `3,422 MiB` (Base) vs `3,418 MiB` (Candidate).

---

## 3. Sparse CUDA `Q8_0` Decode (`#33682`) (`GO`)

- **Configuration:** `-c 16384 -ncmoe 40 -ngl 99 --lazy-mode on -fa on -ctk q8_0 -ctv q8_0 -t 4 -np 1 --no-warmup` (CUDA-resident KV: `CUDA0 KV = 170.00 + 42.50 MiB`), **actual prompt `9,025` tokens** (`> 4,096 = 2 × indexer_top_k`), 6 warm repeats at `cache_n = 8,984`, `n_predict = 48`.

| Arm | Warm Median (`tok/s`) | `p50` (`ms/tok`) | `p95` (`ms/tok`) | Peak VRAM | Needle (`ZEPHYR-8419`) |
|---|---:|---:|---:|---:|---|
| Baseline `A1` (`v2.6.0`) | `14.72 ± 2.90` | `61.95` | `75.57` | `3,308 MiB` | HIT |
| **Candidate `B` (`#33682`)** | **`19.02 ± 3.32`** (**`+29.2%`** vs A1 / **`+45.4%`** vs A2) | **`50.93`** | `87.07` | **`3,306 MiB`** | HIT |
| Baseline `A2` (`v2.6.0`) | `13.08 ± 4.90` | `58.50` | `108.60` | `3,308 MiB` | HIT |

- **Parity Note:** Cold (`9,025` tok) and 5/6 warm repeats matched bit-for-bit across `A1`, `B`, `A2`. On 1/6 warm repeats (`#5`), Candidate diverged after the needle (`"restricts each query to attend"` vs Base `"restricts key-value access"` — both retrieving `ZEPHYR-8419` and coherent), reflecting expected FP16-MMA (`to_fp16_rows`) vs FP32-vec reduction rounding on a near-tie greedy step.
- **Split K/V Streams (`--no-kv-unified -np 2`, concurrent `7,570` + `7,572` tok on Candidate):** `ALPHA-7139` / `OMEGA-4826` 100% isolated, zero cross-leakage, peak VRAM `3,366 MiB`.
- **Negative Control (`-ctk q4_0 -ctv q4_0`, `9,025` tok):** `exact_match = true` on both cold and warm turns; peak VRAM `3,172 MiB` identical.

---

## 4. Hybrid Prompt Checkpoint Spacing (`#34101`) (`GO`)

- **Configuration:** `-c 8192 -ncmoe 40 -ngl 99 --lazy-mode on -fa on -ctk q8_0 -ctv q8_0 --ctx-checkpoints 16 --checkpoint-min-step 300 --cache-ram 768 -lv 5` (8 conversation turns → switch to Conv 2 → return to Conv 1 recent edit → older Turn-2 edit).

| Metric | Baseline (`v2.6.0`) | Candidate (`#34101`) | Delta |
|---|---:|---:|---|
| Checkpoints thinned (`63.094 MiB` each) | `8` | **`18`** | Active thinning during turns |
| RSS after 8 turns (`VmRSS` / `VmHWM`) | `18,285.6` / `19,023.4 MiB` | **`17,225.7`** / **`18,546.1 MiB`** | **`-1,060 MiB` RSS** |
| Conv 1 `recent_edit` after Conv 2 switch | `cache_n=13`, `prompt_n=1,393`, **`27,600.9 ms`** (evicted) | `cache_n=1,381`, `prompt_n=25`, **`2,600.1 ms`** (`60.1 ms` restore) | **`10.6×` faster** |
| Conv 1 `old_edit` (Turn 2 branch) | `cache_n=397`, `prompt_n=26`, `1,830.9 ms` | `cache_n=13`, `prompt_n=410`, `6,685.5 ms` | Expected trade-off |
| Output parity (8 turns + recent + old) | — | **100% exact match** | Zero divergence |

---

## 5. Direct PLE Convolution (`#34164`) (`GO`)

- **CUDA0 Behavior on `Qwen4-35B-A3B-Q4_K_M` (`blk.1.ple_conv1d.weight = BF16`):** CUDA `GGML_OP_CONV_2D_DW` accepts only `F16`/`F32`. `resolve_fused_ops` cleanly detected the device mismatch (`layer 1 is assigned to device CUDA0 but direct depthwise conv is assigned to device CPU`) and logged `direct depthwise conv not supported, set to disabled`. Zero crash, zero VRAM cost, exact parity (no CUDA speedup on BF16 GGUFs; benefit applies to CPU, Metal, or F16/F32 GGUFs).
- **CPU-Only Chunked Prefill (`-ngl 0 -b 64 -ub 16`, `prompt_n=13`, `n_predict=8`):** Candidate logged `resolve_fused_ops: direct depthwise conv enabled` and matched baseline **8/8 greedy token IDs identically** (`tok_hash = f5396d3bf3ba52b7`). Single-run prefill dropped `5,127.1 → 4,087.5 ms` (no CPU decode speed claim without repeats).
