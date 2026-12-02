# ARGUS v2.2.0 Hardware Measurements (2026-12-02)

All runs were executed on the same consumer laptop reference machine:
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4,096 MiB` VRAM, `PCIe Gen3 x4`)
- **CPU:** Intel Core i5-11300H (`4P/8T`, AVX2 + AVX-512F + AVX-512 VNNI)
- **RAM:** `32 GiB` DDR4 (`~25.6 GiB` available)
- **Control Plane:** Release Rust `argusd` (`7.5 MB` binary, zero Python runtime) + `llama-server` (`5bacb7c` + `argus.patch` + `libargus`)

## 1. Combined Final Clean-Tree Benchmark (`sha=53ba951`, `git_dirty: false`)

Source: [`v220_combined_final.json`](v220_combined_final.json) — end-to-end through release Rust `argusd` (`--manage-backend`, `vram_profile=balanced`, `load_mode=auto`, `num_ctx=32768`, `kv_cache_type=q4_0`).

| Model | Auto Plan | `K=8` Decode | `K=4` Decode | `K=2` Decode | Long Prefill (P3 `p3buf=2`) | Idle / Peak VRAM | `argusd` RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 26B A4B (`Q4_0`)** | `-ncmoe 30`, `load=none+repack`, `p3buf=2` | **`23.4 tok/s`** | **`36.9 tok/s`** | **`50.0 tok/s`** | **`882.4 tok/s`** (7,769 tok) | `2,393 / 2,479 MiB` | `13.3 MiB` |
| **Qwen 3.6 35B A3B (`Q4_K_S`)** | `-ncmoe 40`, `load=none+repack` (`Q4_K`), `p3buf=2` | **`29.5 tok/s`** | **`41.9 tok/s`** | **`52.2 tok/s`** | **`917.9 tok/s`** (7,019 tok) | `2,073 / 2,133 MiB` | `12.6 MiB` |

- Steady-state idle `argusd` (`5s` NVML polling): **`12.2 MiB` `VmRSS`**, **`0.30%` of 1 CPU core** (`0.030s` over `10s`).

## 2. Phase 3 Controlled A/B Gates (Control–Candidate–Control)

| Optimization | File(s) | Measured Result | Parity / Safety | Decision |
|---|---|---|---|---|
| **Perf-1: Opt-in CUDA Graph Capture (`ARGUS_CUDA_GRAPH_EXT`)** | [`perf1_results.json`](perf1_results.json), [`perf1_details.json`](perf1_details.json) | `balanced -ncmoe 30`: `K=8 +4.79%`, `K=4 +2.04%`, `K=2 -1.98%` (`+18 MiB` VRAM). `decode -ncmoe 29` (`-b 2048 -ub 512`): `K=8 +2.26%`, `K=4 +0.69%`, `K=2 -2.45%` (`+8 MiB` VRAM). `GGML_CUDA_GRAPH_DEBUG`: `+44` subgraphs captured, `+1,090` replays. | `100%` greedy parity (incl. 256-tok KV boundary); `ARGUS_PROFILE_KERNELS=1` safe fallback | **Opt-in (`0` default)** because `K=2` regresses `-2.0%..-2.5%` |
| **Perf-2: `Q4_K_8x8` / `Q4_K_8x4` `CPU_REPACK` + P3 Un-Repack** | [`perf2_results.json`](perf2_results.json) | `Qwen3.6-35B Q4_K_S` (95.8% `Q4_K`, `p3buf=2`): **`K=8 20.30 → 26.75 tok/s (+31.8%)`**, **`K=4 34.56 → 40.19 (+16.3%)`**, `K=2 48.63 → 50.45 (+3.7%)`, `4.6K` prefill `-1.3%`, `+0 MiB` VRAM. `Gemma4 UD-Q4_K_M` (62% `Q4_K`, `p3buf=1`): `-6.5%` decode, `-23.7%` prefill. | Live `CPU_REPACK` C++ roundtrip bit-exact; P3 GPU prefill embedding **`cos=1.0000000000`, `max_abs_diff=0.000e+00`** on both models | **Enabled in Rust planner** strictly when repackable MoE byte ratio `>= 80%`, zero unsupported-repack quants for host ISA, `p3buf=2` (or `decode`), and `>= 6 GiB` RAM headroom |
| **Perf-3: P3 2-Thread Un-Repack & Narrowed `dma_pause`** | [`perf3_results.json`](perf3_results.json) | **2-thread un-repack (`T=2, N=0`):** Gemma 4 `Q4_0` short `+1.81%`, **long (4,979 tok) `+5.20%`** (`404.6 → 425.7`); Qwen 3.6 `Q4_K_S` short `+1.94%`, long `+2.24%`. **Narrowed `dma_pause` (`T=1, N=1`):** Gemma 4 `-5.55%`, Qwen 3.6 **`-17.02%`**. | `100%` greedy parity, `0 MiB` extra VRAM / pinned RAM | **2-thread un-repack default ON on 4+ core hosts** (`ARGUS_P3_UNREPACK_THREADS=1\|2`); **`narrow_pause` pruned/deleted** |
| **Perf-4: Native C++ VoC (`argus_voc.h` inside `llama-server`)** | [`perf4_results.json`](perf4_results.json) | 1-HTTP native C++ VoC eliminates Python/NumPy runtime & 2 HTTP round-trips; `424/426` (`99.5%`) KV reuse on `K=2`; `cache_n=0` clean invalidation on `K=8+thinking` escalation. | `voc_diff = 0.000000` vs `argus_cache/voc.py`; `100%` parity on both `K=2` and cold `K=8`; dim-mismatch (`128 != 2816`) safely falls back | **Default ready** when `--argus-voc-dir` / `ARGUS_VOC_DIR` is configured; opt-in per request (`"voc": true`) |
| **Perf-5: Experimental Intra-Generation Dynamic K** | [`perf5_results.json`](perf5_results.json) | `post_think` (`8→2` on `<channel\|>`): `22.49 → 24.91 tok/s (+10.8%)`; `confidence` (`8→2`, `p>=0.90`, `streak=4`): `21.65 → 22.93 tok/s (+5.9%)`. | Hybrid-K KV isolated (`prompt_moe_top_k = -2` → `cache_n = 0` for next uniform-K request); `100%` stable with `ARGUS_CUDA_GRAPH_EXT=1` | **Strictly opt-in (default OFF)** — hybrid-K KV is not mathematically equivalent to uniform-K KV |
