# ARGUS v1.0.0 Controlled Measurements (2026-11-24)

**Hardware:** Intel Core i5-11300H (4C/8T) · 32 GiB DDR4 (~42 GB/s) · NVIDIA GeForce RTX 3050 Ti Laptop (4 GB VRAM, PCIe Gen3 x4 ~3.1 GB/s) · Linux / Hyprland.  
**Unified Engine:** `scratch/llama.cpp-next/build-cuda/bin/llama-server` (upstream `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` + unified `integrations/llama.cpp/argus.patch` + `argus_cache/csrc/`).  
**Controls:** GPU verified idle (`0%` util, no competing 3D processes); background `codebase-memory` indexer paused with `SIGSTOP` and resumed via `trap CONT`.

---

## 1. Unified Engine A/B: `Qwen3.6-35B-A3B` at 64K (`-nkvo -ctk q4_0 -ctv q4_0`)

Artifact: [`qwen36_unified_ab.json`](qwen36_unified_ab.json).  
Exact command shared by both modes: `-c 65536 -ngl 99 -ncmoe 40 -fa on -nkvo -ctk q4_0 -ctv q4_0 -np 1 -t 4 -tb 6 -b 2048 -ub 512 --load-mode mmap --slot-save-path ...`.  
Prompt: `2,865` tokens with 6-digit needle (`657446`) near the start, `temperature=0.0`.

| Mode (Same Unified Binary) | Prefill (`tok/s` / `s`) | Decode (`tok/s`) | End-to-End Wall (`s`) | Needle (`657446`) | Live `/props` `argus` Telemetry |
|---|---:|---:|---:|:---:|---|
| `Stock -nkvo` (`ARGUS_AUTO` unset) | `105.78` (`27.09 s`) | `8.50` | `28.39 s` | Found | `p3_calls=0`, `kv_mirror_cells=0`, `ram_reclaimed_mib=1521.9` |
| **`ARGUS_AUTO=1` + `P3_COALESCE=1`** | **`305.73` (`9.37 s`)** | **`20.83`** | **`9.91 s`** | **Found** | `p3_calls=2 (498 MiB shared)`, `kv_mirror_cells=65536/65536 (360 MiB)`, `s1_gpu_calls=70`, `k1_cpu_calls=90`, `ram=40/40L`, `reclaimed=1521.9 MiB` |
| **Speedup (`ARGUS_AUTO` vs Stock)** | **`2.89×`** | **`2.45×`** | **`2.87×`** | Parity | — |

**File-Backed Slot Restore Parity Check (`POST /slots/0?action=save` → `erase` → dirty unrelated decode → `restore`):**
- Save: `68.3 ms` · Restore: `172.0 ms` (`n_restored = 2,876`)
- Follow-up prompt: `cache_n = 2,861`, `prompt_n = 26`
- Needle after dirty-mirror restore: **`needle_preserved = true`** (`"657446.\n\nThe 6-digit vault verification pass"`), verifying `~llama_io_read_file()` refreshes the S1 GPU mirror on file restore.

---

## 2. Real Studio UX: `Inkling-2-Mini-Unbound-v2` (32K + Vision) Slot Persistence & Hermes OS-First

Artifact: [`inkling2_slot_persistence.json`](inkling2_slot_persistence.json).  
Live stack: `argus-llm.service` (`ARGUS-next CUDA + libargus`, `24/24L [loop-core]` RAM pinning, `784.3 MiB` non-active GGUF pages reclaimed, `2,496 / 4,096 MiB` VRAM) + `argus-studio.service` (`:8090`, full `assistant` mode + `pc_mode=ask` tool schemas = `2,620` prompt tokens).

| Scenario | Slot Restore (`ms`) | `cache_n` (Skipped) | `prompt_n` (Evaluated) | Prefill Speed / Est. Time | Total Wall (`s`) | Reply |
|---|---:|---:|---:|---:|---:|---|
| **Cold Turn-1** (empty slot + empty disk) | — | `0` | `2,620` | `19.9 tok/s` (`~131.7 s`) | `138.72 s` | `"4"` |
| **New Session Turn-1** (after `slots/0?action=erase`, **Warm Base Restore**) | **`56.4 ms`** | **`2,048` (78.2%)** | **`572`** | `19.0 tok/s` (`~30.1 s`) | **`38.94 s`** (**`3.56×`**, `-99.8 s`) | `"8"` |
| **Return to Session 1 Turn-2** (**Session Slot Restore**) | **`58.6 ms`** | **`2,616` (99.0%)** | **`27`** | `13.7 tok/s` (`~1.97 s`) | **`19.22 s`** (*`148` gen tok; **`66.8×`** fewer prefill tokens*) | `"Toplama işlemini (2+2) sordum."` |

**Hermes 2.0 OS-First (`pc_system_context`, zero-vision / zero-LLM):**
- Active window + primary selection (`hyprctl` + `wl-paste -p`): **`8.84 ms`**
- Clipboard (`wl-paste`): **`0.94 ms`**

---

## 3. Rejected Alternative: Upstream `--moe-cache-mib` on PCIe Gen3 x4

Tested on `Inkling-2-Mini-Unbound-v2-Q4_K_M` (`--moe-cache-mib 512 --moe-cache-cpu-share 0.5`):
- Measured `tg = 1.70 tok/s`, `pp = 14.35 tok/s` vs baseline `9.5–9.86 tok/s` decode (**`5.6×` slower decode**).
- **Root cause:** Misses stream weights across PCIe Gen3 x4 (`~3.1 GB/s`), which is an order of magnitude slower than DDR4 RAM (`~42 GB/s`). `--moe-cache-mib` is intentionally kept **OFF** in ARGUS launch plans.

---

## 4. Native C++/CUDA Correctness Gate (`tests/test_native_libargus.py`)

Verified on `scratch/llama.cpp-next/build-cuda` (`14 passed, 0 failed` in `115.25 s`):
- `K1` SIMD (`-march=native`) & scalar: 10 geometries across `{1,2,3,4,8}` threads, `< 2e-6` vs `float64`, bit-identical across thread counts.
- `S1` CUDA split GPU + CPU + `C1` tier append: `f16`/`q8_0`/`q4_0` match reference.
- End-to-end `Qwen2.5-0.5B` (`f16`, `q8_0`, `q4_0` × `k1`, `mirror`, `split`): 22-step decode + crop (`seq_rm`) + memory restore (`llama_state_set_data`) + dirty-mirror file-backed slot restore (`llama_state_seq_load_file`) all within stock drift bounds.
- `GET /props` live `"argus"` JSON telemetry check & `-np 2` graceful fallback to stock KV.
