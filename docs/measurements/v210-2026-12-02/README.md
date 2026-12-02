# ARGUS v2.1.0 Hardware Efficiency Measurements (`2026-12-02`)

Recorded on a clean git tree (`git_rev`: `8c5fd1180f61206df3034ccc0c29e591057c28d4`, `git_dirty: false`) on **NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM, PCIe Gen3 x4 = 3.14 GB/s) + Intel Core i5-11300H (4C/8T, AVX-512 VNNI) + 32 GiB DDR4**, serving `gemma-4-26B_q4_0-it.gguf` (`-c 32768 -ngl 99 -nkvo -fa on -ctk q4_0 -ctv q4_0 -t 4 -b 4096 -ub 512`).

Raw machine-generated artifact: [`v210_hardware_efficiency.json`](v210_hardware_efficiency.json).

---

## Gate A — Decode Efficiency (`P0.5` GPU KV-Rotation + `P0.6` `CPU_REPACK` + `30/30` Overlap)

Moving `Q4_0` Hadamard KV-rotation matrices (`k_rot` / `v_rot`, `5.08 MiB`) to `CUDA0` under `-nkvo` reduces per-token graph splits from **`87` (`41` CPU / `46` GPU) → `62` (`31` CPU / `31` GPU)** while keeping all **`30/30`** heterogeneous CPU/GPU overlap launches active (`event_ring_overflows = 0`).

5 repeats × 64 greedy tokens (`temperature=0`, `seed=42`, `cache_prompt=false`):

| Configuration | `K=8` median (IQR) | `K=4` median (IQR) | `K=2` median (IQR) | Short-prompt CPU prefill (`K=8/4/2`) | Splits / Overlap |
|---|---:|---:|---:|---:|---:|
| `mmap` `-ncmoe 30` (`v2.1.0`, `62` splits) | **21.32 tok/s** (`0.53`) · `45.94 ms` (`33.45 ms` CPU) | **33.50 tok/s** (`2.56`) · `28.83 ms` (`17.29 ms` CPU) | **44.57 tok/s** (`2.96`) · `21.36 ms` (`9.93 ms` CPU) | `32.7 / 59.4 / 101.2 tok/s` | `62.0 / 30.0` |
| `CPU_REPACK` `-ncmoe 30` (`balanced`, `--load-mode none --no-host`) | **22.52 tok/s** (`1.56`, **`+5.6%`**) · `43.35 ms` (`30.60 ms` CPU) | **35.50 tok/s** (`2.50`, **`+6.0%`**) · `27.15 ms` (`15.66 ms` CPU) | **48.10 tok/s** (`3.38`, **`+7.9%`**) · `19.71 ms` (`8.37 ms` CPU) | **`39.2 / 69.9 / 121.8 tok/s`** (`+20%`) | `62.0 / 30.0` |
| `CPU_REPACK` `-ncmoe 29` (`decode`, `+1` GPU MoE layer) | **23.28 tok/s** (`+9.2%` vs mmap) | **37.18 tok/s** (`+11.0%` vs mmap) | **49.17 tok/s** (`+10.3%` vs mmap) | — | `60.0` |

> **Numeric note (`CPU_REPACK`):** AVX-512 VNNI `Q4_0_8x8` (`vpdpbusd`) accumulates integer dot products in a different rounding order than standard `Q4_0` `vpmaddubsw`, so free-form 64-token greedy continuations can diverge at tie tokens (`exact_match_vs_mmap: false`). P3 `Q4_0_8x8 → Q4_0` un-repack is independently verified **100% bit-exact** against live `libggml-cpu` `CPU_REPACK` in `tests/cpp/test_ggml_decode_attention.cpp` (`test_unrepack_q4_0x8`) and achieves **`12/12` exact parity** on Gate C factual prefill+decode.

---

## Gate B — `P1` Adaptive VRAM Planner & Empirically Rejected `--moe-cache-mib`

- **Calibrated VRAM accuracy (`gemma-4-26B_q4_0-it.gguf`, tied embeddings, `-nkvo` shared arena):**
  - `balanced` / `prefill` (`-ncmoe 30`, `p3buf=2`, `CPU_REPACK`): planner predicts `2,437.5 MiB` idle (`-b 2048` baseline; measured `2,565 MiB` at `-b 4096` due to larger compute buffer), `p3_buffers=2`, `load_mode=none`, `--no-host`.
  - `decode` (`-ncmoe 29`, `p3buf=1`, `CPU_REPACK`): planner accounts for the one-time `+240 MiB` GPU-MoE `MUL_MAT_ID` compute-buffer jump and predicts `3,085.8 MiB` idle vs **`2,995 MiB`** live (`798 MiB` free — conservative by `+91 MiB`, never underestimates).
  - `coexist`: raises safety reserve to `1,024 MiB`, forces `p3_buffers=1` and `mmap` (zero extra RSS pinning, zero `slot[1]` lease).
- **Empirically rejected SOTA (`--moe-cache-mib 512 --moe-cache-cpu-share 1.0`):**
  - Consumes `3,077 MiB` VRAM, fragments the graph to **`152.0` splits/tok** (`61` CPU / `91` GPU), and regresses decode across every `K`: **`18.90 tok/s`** at `K=8` (`-16.1%` vs `repack -ncmoe 30`), **`29.04 tok/s`** at `K=4` (`-18.2%`), **`40.85 tok/s`** at `K=2` (`-15.1%`). Kept strictly off.

---

## Gate C — `P2` Double-Buffered Async P3 DMA (`ARGUS_P3_BUFFERS=1` vs `2`)

Dedicated low-priority non-blocking `cudaStream_t dma_stream` + `2 × 2 MiB` pinned bounce ring + cooperative Copy-Engine yield during brief ubatch H2D input copies + on-demand `slot[1]` (`408.4 MiB`, freed immediately in `argus_expert_cache_unload()`).

| Prompt tokens | `mmap p3buf=1` | `mmap p3buf=2` | `mmap` gain | `repack p3buf=1` | `repack p3buf=2` | `repack` gain | Parity | VRAM after PP (`buf=1` / `buf=2`) |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| **547** (3 reps) | `5,623.7 ms` (`97.27 tok/s`) | `5,513.3 ms` (`99.22 tok/s`) | `+2.0%` | `7,983.1 ms` (`68.52 tok/s`) | **`5,222.2 ms` (`104.75 tok/s`)** | **`1.53×`** | `4/4 true` | `2,613 / 2,613 MiB` |
| **2,366** (3 reps) | `11,093.6 ms` (`213.28 tok/s`) | **`9,399.4 ms` (`251.72 tok/s`)** | **`1.18×`** | `15,963.4 ms` (`148.21 tok/s`) | **`9,567.2 ms` (`247.30 tok/s`)** | **`1.67×`** | `4/4 true` | `2,613 / 2,613 MiB` |
| **4,766** (2 reps) | `14,102.6 ms` (`337.95 tok/s`) | **`10,586.8 ms` (`450.19 tok/s`)** | **`1.33×`** | `19,099.8 ms` (`249.53 tok/s`) | **`10,849.8 ms` (`439.31 tok/s`)** | **`1.76×`** | `4/4 true` | `2,615 / 2,615 MiB` |

- **Zero permanent VRAM penalty:** `vram_after_pp_mib` is identical (`2,613–2,615 MiB`) for `p3buf=1` and `p3buf=2`.
- **`CPU_REPACK` + `p3buf=2` eliminates the un-repack prefill tax:** at 4,766 tokens, `repack p3buf=2` (`439.31 tok/s`) is **`1.76×`** faster than `repack p3buf=1` AND **`+30.0%`** faster than `v2.0.1` `mmap p3buf=1` (`337.95 tok/s`).
