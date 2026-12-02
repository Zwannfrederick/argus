# ARGUS v2.0.0 Hardware A/B Measurements (`2026-12-02`)

**Hardware:** NVIDIA RTX 3050 Ti Laptop GPU (**4,096 MiB VRAM**, PCIe Gen3 x4 `3.14 GB/s`), Intel Core i5-11300H (4 cores), 32 GiB DDR4 (`42.2 GB/s`), Linux.  
**Model & Adapter:** `gemma-4-26B_q4_0-it.gguf` (`13.44 GiB`) + `gemma4_kat_v1.gguf` (`39 MB`) + `voc_gate_q40.npz` (`11 KB`, 2,817 params).  
**Server Config:** `-c 32768 -ngl 99 -ncmoe 30 -fa on -nkvo -ctk q4_0 -ctv q4_0 -np 1 -t 4 -tb 6 -b 512 -ub 512 --load-mode mmap --no-warmup --embeddings --pooling last` with `ARGUS_AUTO=1 ARGUS_P3_COALESCE=1`.  
**Baseline GPU State:** Idle (`40 / 3,754 MiB` used, `0%` util), `codebase-memory-mcp` SIGSTOPped during run (`396ce96`, clean working tree).  
**Raw Artifact:** [gemma4_kat_v200_ab.json](gemma4_kat_v200_ab.json)

---

## 1. Gemma 4 `ARGUS_HETERO_OVERLAP` A/B (6-Sample Medians, Greedy `temp=0, seed=42`)

Overlapping Gemma 4's GPU shared dense MLP (`cur_mlp`) with CPU routed MoE experts (`cur_moe`) yields **+10.8% to +14.6% lossless decode speedup** across all active expert settings with **bit-exact greedy output parity**:

| Mode | `ARGUS_HETERO_OVERLAP=0` | `ARGUS_HETERO_OVERLAP=1` | Speedup | Greedy Text Exact Parity |
|---|---:|---:|---:|:---:|
| `moe_top_k = 8` (default) | `16.95 tok/s` | **`19.43 tok/s`** | **`+14.6%`** | `true` |
| `moe_top_k = 4` (KAT sweet spot) | `26.23 tok/s` | **`29.05 tok/s`** | **`+10.8%`** | `true` |
| `moe_top_k = 2` (fast/aleatoric) | `34.82 tok/s` | **`38.78 tok/s`** | **`+11.4%`** | `true` |

---

## 2. Single-Pass KV-Preserving VoC (`preserve_kv=True`) & `P3` under `--embeddings`

On a 666-token prompt routed to `K=2` (`Ankara`):

| Metric | Stateless `/embeddings` (`preserve_kv=False`) | Single-Pass (`preserve_kv=True`, `396ce96`) | After `chat_template_kwargs` fix (`a0daad8`) |
|---|---:|---:|---:|
| VoC Probe Time (`probe_ms`) | `5,290.3 ms` | `5,064.3 ms` | — |
| Chat Prompt Tokens Evaluated (`prompt_n`) | `666` | **`5`** | **`2`** |
| Chat Cached KV Reused (`cache_n`) | `0` | **`661 / 666` (`99.2%`)** | **`664 / 666` (`99.7%`)** |
| Chat Prompt Time (`prompt_ms`) | `5,433.5 ms` | **`162.0 ms` (`33.5×` faster)** | — |
| End-to-End Wall Time (`probe + chat`) | `10,832.7 ms` | **`5,418.6 ms` (`2.00×` faster)** | — |
| `P3` Calls Under `--embeddings --pooling last` | engaged | **`p3_calls_delta = 1`** (`133.5 tok/s`) | `P3=1` vs `P3=0`: **`cos = 1.000000, L2 = 0.0000`** |
| `K=2 → K=4/8` Escalation Guard (`cache_n`) | `0` | **`0`** (zero KV contamination) | **`0`** |

---

## 3. Per-Layer `moe_top_k_layers` Hourglass Profile (`[4×8, 8×14, 4×8]`, Mean `K=5.87`)

| Profile | 96-tok Decode Median | 4-Problem Math Thinking Score | Math Thinking Decode Median |
|---|---:|:---:|---:|
| Uniform `K=8` | `19.43 tok/s` | `4/4` | `18.89 tok/s` |
| **Hourglass `[4×8, 8×14, 4×8]`** | **`23.20 tok/s` (`+19.4%` vs `K=8`)** | **`4/4`** | **`23.44 tok/s` (`+24.1%` vs `K=8`)** |
| Uniform `K=4` | `29.05 tok/s` | `4/4` | `29.73 tok/s` |

---

## 4. Autonomous Memory Footprint (`ARGUS_AUTO=1`)

- **Total GPU VRAM (`nvidia-smi`):** **`2,445 / 4,096 MiB`** (including `180.0 MiB` full `32,768/32,768` S1 KV mirror + `408.4 MiB` phase-shared P3 arena).
- **Dynamic RAM Watchdog:** **`30/30` MoE layers (`12,251.3 MiB`)** active under standalone `ARGUS_AUTO=1` (`MADV_RANDOM`), **`923.1 MiB`** non-active GPU-offloaded GGUF OS page cache reclaimed on load.
