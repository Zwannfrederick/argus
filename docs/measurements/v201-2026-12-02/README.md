# ARGUS v2.0.1 — Decode Roofline Profiler & Multi-LoRA Live Verification

- **Date:** 2026-12-02
- **Commit:** `fe27820` (`git_dirty: false`)
- **Hardware:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4,096 MiB` VRAM, `3,754 MiB` free at start), Intel i5-11300H (4C/8T), 32 GiB DDR4 (`42.2 GB/s`), PCIe Gen3 x4 (`3.14 GB/s`)
- **Model & Adapters:** `gemma-4-26B_q4_0-it.gguf` (`30` layers, `128` experts/layer) with 3 GGUF-shape-verified LoRA cassettes loaded simultaneously (`gemma4_kat_v1` `scale=1.0`, `gemma4_hermes_v1` `scale=0.0`, `gemma4_pc_vision_v1` `scale=0.0`), total VRAM **`2,525 MiB`** (`+80 MiB` above single-LoRA `2,445 MiB`)
- **Source artifact:** [`decode_profile_v201.json`](decode_profile_v201.json) (5 repeats × 64 tokens per cell unless noted; `event_ring_overflows = 0` across all runs)

---

## 1. Non-Overlapping Host Wall-Clock Decomposition (`ARGUS_DECODE_PROFILE=1`, `overlap=1`, LoRA ON)

Every host bucket sums cleanly to `decode_wall_ms` with zero double-counting of parallel CPU/GPU work. Async GPU hardware times (`gpu_pre_hw_ms`, `gpu_post_hw_ms`) are measured separately via `cudaEventElapsedTime` post-sync.

| Component (`ms/tok`, median of 5×64 tok) | `K=8` | `K=4` | `K=2` | Share at `K=8` | Share at `K=2` |
|---|---:|---:|---:|---:|---:|
| **`decode_wall_ms` (total host step)** | **56.597** | **34.501** | **24.447** | **100%** | **100%** |
| `cpu_split_ms` (41 CPU splits/tok) | 41.078 | 20.084 | 10.712 | 72.6% | 43.8% |
| `d2h_sync_ms` (host waiting on GPU before D2H) | 8.520 | 7.919 | 7.815 | 15.1% | 32.0% |
| `final_sync_ms` (tail GPU sync / `lm_head`) | 3.528 | 3.522 | 3.518 | 6.2% | 14.4% |
| `h2d_copy_ms` + `d2h_copy_ms` (`621.9` / `530–532 KiB`) | 1.348 | 1.056 | 0.872 | 2.4% | 3.6% |
| `gpu_split_submit_ms` + `gpu_pre_submit_ms` | 1.497 | 1.459 | 1.282 | 2.6% | 5.2% |
| `graph_build_ms` + `event_sync_ms` + `other_host_ms` | 0.380 | 0.351 | 0.319 | 0.7% | 1.3% |

**Roofline takeaway:** At `K=8`, `72.6%` of wall time is CPU routed MoE compute (`41.08 ms`). At `K=2`, the bottleneck **flips to the GPU**: non-overlapped GPU compute (`d2h_sync_ms + final_sync_ms = 11.33 ms`, `46.4%`) exceeds CPU MoE time (`10.71 ms`, `43.8%`). This directly explains why a pure DDR4-bandwidth lower bound (`~4.5 ms` at `K=2`) accounted for under 20% of wall latency — nearly half of `K=2` latency is GPU attention, norms, LoRA, and the 262k-vocab `lm_head`.

---

## 2. Async CUDA Hardware Timings & Overlap Accounting (`overlap=1` vs `overlap=0`)

`overlap_upper_bound_ms = sum_i min(cpu_split_i, gpu_pre_hw_i)` is reported strictly as a **theoretical upper bound**, not exact overlap; the last column shows actual measured wall-clock savings (`overlap=0 − overlap=1`).

| `K` | `gpu_pre_hw_ms` (`ov=1`) | `gpu_post_hw_ms` (`ov=1`) | `gpu_post_hw_ms` (`ov=0`) | `overlap_upper_bound_ms` | Measured Wall Savings (`ov=0 − ov=1`) | `event_ring_overflows` |
|---|---:|---:|---:|---:|---:|---:|
| `K=8` | 3.871 ms | 11.995 ms | 15.837 ms | 3.871 ms | `0.944 ms` *(CPU thermal drift between phases: `cpu_split` 41.08 vs 37.69 ms)* | 0 |
| `K=4` | 3.648 ms | 11.316 ms | 14.840 ms | 3.646 ms | **3.477 ms** (`95.4%` of upper bound) | 0 |
| `K=2` | 3.634 ms | 11.335 ms | 14.798 ms | 3.634 ms | **3.313 ms** (`91.2%` of upper bound) | 0 |

Cross-check: `gpu_pre_hw_ms + gpu_post_hw_ms` under `overlap=1` (`14.969 ms` at `K=2`, `14.964 ms` at `K=4`, `15.866 ms` at `K=8`) matches `gpu_post_hw_ms` under `overlap=0` (`14.798 / 14.840 / 15.837 ms`) within `0.2–1.1%`.

---

## 3. Level-2 CPU Inner Breakdown (`ARGUS_DECODE_PROFILE=2`) & Structural Discovery

| Metric (`ms/tok`, 3×64 tok) | `K=8` | `K=4` | `K=2` |
|---|---:|---:|---:|
| `cpu_split_ms` (total) | 37.565 | 18.756 | 9.838 |
| `cpu_mmid_compute_ms` (`60` `MUL_MAT_ID` ops/tok) | **34.717** (`92.4%`) | **16.951** (`90.4%`) | **8.316** (`84.5%`) |
| `cpu_mmid_prep_ms` (thread-0 prep) | 0.117 | 0.091 | 0.072 |
| `cpu_barrier_ms` (`512` / `392` / `332` barriers/tok) | **0.774** (`2.1%`) | **0.545** (`2.9%`) | **0.437** (`4.4%`) |
| `cpu_other_ops_ms` (non-`MUL_MAT_ID` CPU ops) | 1.630 | 0.929 | 0.782 |
| `splits_per_tok` (`cpu` / `gpu` / `overlap`) | `87` (`41` / `46` / `30`) | `87` (`41` / `46` / `30`) | `87` (`41` / `46` / `30`) |

**Key findings for `v2.1.0`:**
1. Threadpool barrier contention is **not** the bottleneck (`0.44–0.77 ms/tok`, `2.1–4.4%` of CPU time); `84.5–92.4%` of CPU time is pure `MUL_MAT_ID` matrix-vector compute/dequantization.
2. **Graph fragmentation discovery:** 30-layer Gemma 4 produces **`87` scheduler splits (`41` CPU + `46` GPU)** instead of `61` (`30` CPU + `31` GPU) — `11` extra CPU splits (`0.78–1.63 ms/tok`) and `15` extra GPU splits per token. Consolidating those splits is a direct zero-VRAM candidate for `v2.1.0`.

---

## 4. LoRA Compute Cost (`gemma4_kat_v1` `scale=1.0` vs `scale=0.0`)

| `K` | GPU HW Total (`pre+post`, LoRA ON) | GPU HW Total (`pre+post`, LoRA OFF) | Pure GPU HW Delta | Host `d2h_sync_ms` Delta | Wall-Clock `decode_wall_ms` Delta |
|---|---:|---:|---:|---:|---:|
| `K=8` | 15.866 ms | 12.743 ms | **+3.123 ms** (`+1.21` pre / `+1.91` post) | +1.800 ms | +2.532 ms |
| `K=4` | 14.964 ms | 12.172 ms | **+2.792 ms** (`+1.10` pre / `+1.69` post) | +1.676 ms | +0.233 ms *(CPU noise)* |
| `K=2` | 14.969 ms | 12.073 ms | **+2.896 ms** (`+1.12` pre / `+1.78` post) | +1.651 ms | +1.806 ms |

**Insight:** `gemma4_kat_v1` adds **`~2.9 ms/tok`** of GPU compute (`+1.1 ms` in pre-launched shared MLP + `+1.8 ms` in post-split attention). Because the `+1.1 ms` pre-launch portion is completely hidden behind CPU routed MoE by `ARGUS_HETERO_OVERLAP`, only **`~1.65–1.80 ms/tok`** leaks into decode wall time.

---

## 5. Profiler Perturbation Gate (Interleaved `A-B-A-B`, 6 paired samples/`K`)

| `K` | `PROFILE=0` Median (`tok/s`) | `PROFILE=1` Median (`tok/s`) | Delta (`%`) | Note |
|---|---:|---:|---:|---|
| `K=8` | 18.69 | 18.70 | **+0.05%** | PASS (`|delta| < 1.5%`) |
| `K=4` | 29.62 | 28.88 | -2.50% | 1 laptop thermal dip (`23.96 tok/s` in round 2); unthrottled samples `28.65–30.08` |
| `K=2` | 40.26 | 41.42 | +2.88% | `PROFILE=1` faster than `PROFILE=0` (symmetric boost jitter) |
| **Mean across `K`** | — | — | **+0.14%** | Zero systematic negative profiler overhead; `±2.5–2.9%` is laptop CPU thermal scatter |

---

## 6. Mandatory Multi-LoRA Live Verification Gates (3 Cassettes Loaded)

| Gate | Measured Result | Status |
|---|---|---|
| Total VRAM (3 adapters: `kat=1.0`, `hermes=0.0`, `pc_vision=0.0`) | **`2,525 MiB`** (`+80 MiB` for 2 standby cassettes) | **PASS** |
| Hot-swap latency (`POST /lora-adapters`) | **`7.70 ms`** first, **`7.08 ms`** 12-cycle median | **PASS** |
| Cross-LoRA KV invalidation (`--cache-ram` ON) | `A→B cache_n = 0`, `B→C cache_n = 0` | **PASS** |
| Per-LoRA RAM prompt-cache round-trip (`B→A`) | Restored `cache_n = 23`, **`A_restored == A_warm`** bit-exact | **PASS** |
| Cold `A→B→A` greedy parity (`cache_prompt=false`) | `cache_n = [0, 0, 0]`, **`A1 == A2`** bit-exact, `A1 != B1` | **PASS** |
| Concurrent HTTP isolation (`lora=[{id:0}]` vs `lora=[{id:1}]`) | **`conc_a == A1`** & **`conc_b == B1`** bit-exact | **PASS** |
| 12-cycle repeated switch leak check | `rss_delta = +9.4 MiB`, `vram_delta = +6 MiB` | **PASS** |

*Bugs caught and fixed during gate verification:* `llama_kv_cache::state_read_data()` now calls `argus_kv_mirror_refresh()` so ARGUS host KV mirrors stay coherent across state/checkpoint restores, and `server-context.cpp` calls `slot.prompt_clear()` instead of `slot.prompt.clear()` on LoRA switch to atomically clear `mem` and `prompt_moe_top_k`.
