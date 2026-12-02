# ARGUS (`libargus` + ARGUS Studio)

**An autonomous C++/CUDA KV-cache & MoE bandwidth orchestrator for `llama.cpp`, paired with a local desktop assistant stack (ARGUS Studio, OS-first Hermes 2.0, and Hyprland Quick-Ask).**

Instead of pinning KV caches and MoE expert weights to a single device or forcing multi-minute cold prefills on consumer GPUs, `libargus` orchestrates memory across GPU VRAM and host RAM with phase-shared buffers, dynamic RAM pressure control, and disk-persisted KV slots — while keeping every optimization exact and verified on real hardware.

**Status: v1.0.0.** Measured on an RTX 3050 Ti Laptop (4 GB VRAM, PCIe Gen3 x4, 4-core Intel i5-11300H, 32 GiB RAM):
- **Unified `llama.cpp-next` (`5bacb7c`) + `libargus` Engine (`Qwen3.6-35B-A3B`, 64K `-nkvo -ctk q4_0 -ctv q4_0`):**
  One unified CUDA binary serves `qwen35moe`, `gemma4`, `inkling2_loop`, and dense models. On the same binary, `ARGUS_AUTO=1` + `ARGUS_P3_COALESCE=1` accelerates 2,865-token prefill **`2.89×`** (`105.78 → 305.73 tok/s`, `27.09 s → 9.37 s`) via `P3` layer-major prefill (`498 MiB` phase-shared arena) and accelerates decode **`2.45×`** (`8.50 → 20.83 tok/s`) via `S1` GPU mirrors (`65,536/65,536` cells in `360 MiB` VRAM) + `ARGUS_HETERO_OVERLAP`, while reclaiming `1,521.9 MiB` of non-active GGUF host pages and preserving exact needle recall through dirty-mirror file-backed slot restores ([v1.0 measurements](docs/measurements/v100-2026-11-24/README.md)).
- **Long-Context 35B MoE at 32K–128K Filled Context (`Qwen3.6-35B-A3B` Q4_K_M, `--cpu-moe`):**
  Where stock GPU KV OOMs at 64K and 128K, `libargus` (`S1` split decode + `K1` SIMD CPU attention + `P2` GPU prefill) delivers **`6.6×` faster decode at 64K** (`12.31` vs `1.86 tok/s`) and **`6.0×` faster decode at 128K** (`6.18` vs `1.02 tok/s`), while `P3` cuts 32K/64K prefill time **`1.93× / 1.86×`** (`114.3 s → 59.1 s` at 32K; `242.2 s → 130.4 s` at 64K) ([M1](docs/measurements/v080-m1-2026-09-27/README.md), [P3](docs/measurements/v080-prefill-2026-09-28/README.md), [Hetero](docs/measurements/v080-libargus-2026-10-27/hetero_architecture_report.md)).
- **Looped-MoE Priority RAM Pinning + Slot Persistence (`Inkling-2-Mini-Unbound-v2`, 32K + Vision):**
  `argus_dynamic_ram.cpp` pins hot loop-core layers first (`24/24L [loop-core]`, `784.3 MiB` non-active GGUF pages reclaimed, `2,496 / 4,096 MiB` VRAM), while `SlotCacheManager` (`--slot-save-path`, 4 GiB LRU) cuts Studio Turn-1 wall time from **`138.72 s` → `38.94 s` (`3.56×`, `-99.8 s`)** via warm base-prefix restore (`56.4 ms`) and cuts session-switch resume prefill **`66.8×`** (`2,620 → 27` evaluated tokens, `58.6 ms` restore). Hermes 2.0 OS-first tools read active window & selection in **`8.84 ms`** and clipboard in **`0.94 ms`** without touching Vision ([v1.0 measurements](docs/measurements/v100-2026-11-24/README.md)).

[![packaging](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml)

Türkçe belge: [README_TR.md](README_TR.md)

---

## Status at a glance

Every number below is backed by a recorded run or a failing-on-regression test. Unmeasured regimes are marked **Not measured**.

| Claim | Status | Evidence |
|---|---|---|
| Unified `llama.cpp-next` (`5bacb7c`) + `argus.patch` runs `qwen35moe`, `gemma4`, `inkling2_loop`, and dense models in one CUDA binary with live `GET /props` `"argus"` telemetry | Proven | [`integrations/llama.cpp/argus.patch`](integrations/llama.cpp/argus.patch), [`test_native_libargus.py`](tests/test_native_libargus.py) |
| `K1` exact grouped SIMD CPU decode (`f32`/`f16`/`q8_0`/`q4_0`) matches `float64` within `2e-6` and is bit-identical across `{1,2,3,4,8}` threads | Proven (10 geometries, SIMD + scalar) | [`test_ggml_decode_attention.cpp`](tests/cpp/test_ggml_decode_attention.cpp) |
| `S1` split decode (GPU `f16` mirror + CPU `K1`) & `C1` mixed-precision write-through (`f16`/`q8_0`/`q4_0`) match reference and survive `seq_rm`, `llama_state_set_data`, and dirty-mirror `llama_state_seq_load_file` (`POST /slots/0?action=restore`) | Proven (22-step E2E across `f16`/`q8_0`/`q4_0` × `k1`/`mirror`/`split` + 64K Qwen3.6 live slot restore) | [`test_llama_kv_tiers.cpp`](tests/cpp/test_llama_kv_tiers.cpp), [`qwen36_unified_ab.json`](docs/measurements/v100-2026-11-24/qwen36_unified_ab.json) |
| Unified `Qwen3.6-35B-A3B` 64K (`-nkvo -ctk q4_0 -ctv q4_0`): `ARGUS_AUTO=1` vs stock `-nkvo` | Proven: **`2.89×` prefill** (`305.73` vs `105.78 tok/s`), **`2.45×` decode** (`20.83` vs `8.50 tok/s`), needle preserved across slot restore | [`v1.0 measurements`](docs/measurements/v100-2026-11-24/README.md) |
| `Qwen3.6-35B-A3B` filled 64K & 128K decode where stock GPU KV OOMs | Proven: **`6.6×`** at 64K (`12.31` vs `1.86 tok/s`), **`6.0×`** at 128K (`6.18` vs `1.02 tok/s`); 128K live P3 prefill **Not measured** | [`M1 report`](docs/measurements/v080-m1-2026-09-27/README.md), [`P3 report`](docs/measurements/v080-prefill-2026-09-28/README.md) |
| `Inkling-2-Mini` (32K + Vision) looped-MoE priority RAM pinning, warm slot persistence & Hermes OS-first `<10 ms` context | Proven: **`3.56×` Turn-1** (`138.72 s → 38.94 s`), **`66.8×` fewer prefill tokens** on session restore (`58.6 ms`), `8.84 ms` OS context | [`inkling2_slot_persistence.json`](docs/measurements/v100-2026-11-24/inkling2_slot_persistence.json) |
| Upstream `--moe-cache-mib` on PCIe Gen3 x4 | **Empirically rejected** (`1.70 tok/s` vs `9.5 tok/s` baseline = `5.6×` slower decode; kept off) | [`v1.0 measurements`](docs/measurements/v100-2026-11-24/README.md) |
| Unsupported attention features or `-np > 1` fall back cleanly to stock `llama.cpp` KV at load | Proven | [`test_unsupported_model_falls_back_to_stock_kv_at_load`](tests/test_native_libargus.py) |
| End-to-end 32K–128K runs on `Gemma-4-26B-A4B` & 262K long-context throughput | **Not measured** | — |

---

## Architecture (`libargus` v1.0)

```text
llama.cpp-next (5bacb7c) + argus.patch + argus_cache/csrc/ (ARGUS_AUTO=1)
  |
  +-- [Memory & Telemetry Layer] ------------------------------------------------+
  |   1. Dynamic RAM Watchdog (argus_dynamic_ram.cpp):                           |
  |      Reclaims non-active GGUF mmap pages, enforces a 512 MiB hysteresis      |
  |      headroom for desktop/IDE coexistence, and prioritizes looped-MoE        |
  |      core layers (inkling2_loop) so hot layers pin first and yield last.     |
  |   2. Lock-Free Telemetry (argus_telemetry.h -> GET /props ["argus"]):        |
  |      Exports live P3 calls/tokens, S1/K1 attention counts, KV mirror cells,  |
  |      and pinned/reclaimed RAM MiB with zero mutex contention.                |
  |                                                                              |
  +-- [Prefill Phase] -----------------------------------------------------------+
  |   1. P3 Layer-Major MoE Prefill (ggml_layer_prefill.cpp):                    |
  |      Detaches KV mirrors, borrows the phase-shared VRAM arena to stage one   |
  |      layer's --cpu-moe experts on GPU across all ubatches (1x PCIe pass      |
  |      per layer instead of N_ubatches x), then re-attaches KV mirrors.        |
  |   2. P2 GPU Prefill Attention (ggml_kv_tiers.cpp):                           |
  |      Streams host K/V views to GPU once per batch for FlashAttention.        |
  |                                                                              |
  +-- [Decode & Persistence Phase] ----------------------------------------------+
      1. C1 Mixed-Precision Write-Through (ggml_split_attention.cu):             |
         Writes new KV rows in F16 to GPU mirror and F16/Q8_0/Q4_0 to host RAM.  |
      2. S1 Split Decode + K1 Exact SIMD CPU (ggml_decode_attention.cpp):        |
         GPU attends mirrored [0, G) while AVX2/AVX-512 K1 attends [G, n_kv);    |
         merged via exact log-sum-exp reduction.                                 |
      3. Mirror-Safe Slot Restore (~llama_io_read_{host,file,device}):           |
         Refreshes GPU KV mirrors immediately after state or file slot restore.  |
```

---

## Building `llama.cpp` with `libargus`

Apply the single unified [`integrations/llama.cpp/argus.patch`](integrations/llama.cpp/argus.patch) onto pinned commit `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` (full flags in [`integrations/llama.cpp/README.md`](integrations/llama.cpp/README.md)):

```bash
git -C /path/to/llama.cpp apply /path/to/ARGUS/integrations/llama.cpp/argus.patch
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=ON -DARGUS_CORE_DIR=/path/to/ARGUS/argus_cache/csrc
cmake --build /path/to/llama.cpp/build-cuda --target llama-server -j"$(nproc)"
```

### Runtime Configuration (`argus_config.h`)

| Variable | Values | Meaning |
|---|---|---|
| `ARGUS_AUTO` | `1` / `on` / `0` / `off` | Autonomous mode: enables `K1`, `S1` (`auto` VRAM mirror), `P2`, `P3`, `MADV_RANDOM`, `ARGUS_HETERO_SCHED`, and `ARGUS_HETERO_OVERLAP`. Any explicit knob below overrides its default. |
| `ARGUS_KV_CPU_ATTENTION` | `k1` / `stock` | Enables exact grouped SIMD CPU decode attention over `-nkvo` host KV. |
| `ARGUS_K1_MAX_TOKENS` | int (default `16`) | Max decode batch size routed to `K1`/`S1`. |
| `ARGUS_KV_VRAM_BYTES` | `auto` or byte count | `S1` F16 GPU mirror budget (`auto` sizes dynamically from free VRAM). |
| `ARGUS_KV_VRAM_MARGIN` | bytes (default `256 MiB`) | Free VRAM headroom preserved by `auto` (adapts down to `64 MiB` floor when needed for `P3`). |
| `ARGUS_KV_PREFILL` | `gpu` / `cpu` | `P2` GPU FlashAttention during prefill on host KV. |
| `ARGUS_PREFILL` | `layers` / `batches` | `P3` layer-major MoE prefill (`ARGUS_P3_COALESCE=1` coalesces checkpoints; `ARGUS_P3_MIN_TOKENS=auto` adapts `64..256`). |
| `ARGUS_HETERO_SCHED` / `ARGUS_HETERO_OVERLAP` | `1` / `0` | Adaptive `n_ubatch`/2-layer reserve envelope and async GPU `ffn_shexp` ↔ CPU MoE overlap. |
| `ARGUS_DYNAMIC_RAM` / `ARGUS_RAM_RESERVE_MIB` | `1` / `0`, MiB (default `3456`) | Elastic host MoE RAM controller with 512 MiB hysteresis and looped-MoE core pinning. |
| `ARGUS_MMAP_POLICY` / `ARGUS_MADV_RANDOM` | `normal` / `sequential` / `random` | OS page-cache policy for host MoE tensors. |

---

## Local Stack: ARGUS Studio, Hermes 2.0 & Hyprland Quick-Ask

| Component | Port / Trigger | Capabilities |
|---|---|---|
| `llama-server` (`ARGUS-next + libargus`) | `:8080` | OpenAI API, `--slot-save-path`, `--metrics`, `--sleep-idle-seconds`, auto `-nkvo` OOM guard, `/props` `"argus"` telemetry |
| **ARGUS Studio** | `:8090` | Two sharp modes (`Operatör & Asistan` + `Araştırma & Çalışma`), persistent KV slot cache, multi-round Vision KV prefix stability, SQLite FTS5 BM25 Turkish-folded chat search, scanned PDF OCR (`tur+eng`), read-only session files in Python sandbox, Study Deck SQLite persistence, workspace bookmarks, live VRAM/RAM/libargus/slot meters |
| **Hermes 2.0 (OS-First)** | `pc_system_context` | `<10 ms` Hyprland active window, Wayland clipboard/selection, SwayNC/Mako notifications & MPRIS media without Vision; adaptive settle-polling when Vision GUI clicks are needed |
| **Global Quick-Ask** | `scripts/argus_quick_ask.py --popup` | Rofi prompt + live window/selection/clipboard → floating `kitty` streaming popup → `[c]` copy / `[s]` open exact `?session=` in Studio |

Optional Hyprland keybind (`~/.config/hypr/hyprland.conf` or Lua config):
```ini
bind = SUPER SHIFT, A, exec, /path/to/ARGUS/scripts/argus_waybar.sh quick-ask
```

---

## Verification Suites

```bash
# 1. Python unit, Studio, adapter & hygiene suite
.venv/bin/python -m pytest -q --ignore=tests/test_native_libargus.py

# 2. Native llama.cpp-next C++/CUDA kernel, slot-restore & telemetry suite
ARGUS_TEST_CUDA=1 \
ARGUS_LLAMA_CPP_DIR="$PWD/scratch/llama.cpp-next" \
ARGUS_LLAMA_BUILD=build-cuda \
ARGUS_TEST_GGUF="$PWD/scratch/models/stories15M.gguf" \
ARGUS_TEST_QUANT_GGUF="$PWD/scratch/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  .venv/bin/python -m pytest -v tests/test_native_libargus.py
```

## Known Limits

- **Single KV stream (`-np 1`):** Multi-stream (`-np > 1` without unified cache) or MLA/ALiBi/soft-capping/sinks fall back cleanly to `llama.cpp`'s native KV cache at load.
- **S1 GPU head dimensions:** `d` in `{64, 128, 256, 512}`; other geometries fall back to CPU `K1`.
- **Single test machine:** Measurements were recorded on i5-11300H + RTX 3050 Ti Laptop (4 GB VRAM, PCIe Gen3 x4). Re-measure before extrapolating to other hardware.

## License

ARGUS is licensed under the [Apache 2.0 License](LICENSE).
