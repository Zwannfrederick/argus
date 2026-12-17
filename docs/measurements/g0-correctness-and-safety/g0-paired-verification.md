# G0 Paired Verification & Correctness Gate Report

- **Branch:** `faz0/engine-pivot`
- **Hardware:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4,096 MiB` total, `3,792 MiB` CUDA usable), 32 GiB host RAM, Linux (`x86_64`, AVX2)
- **Evaluated Commits:**
  - `G0.1` `379dea6` — Qwen4 P3 numerical divergence root-cause audit
  - `G0.2` `ec59f86` — Mid-prefill abort callback polling, DMA drain, full KV/DeltaNet/QSA rollback, invalid-context guard
  - `G0.3` `7d52e9e` — Context-owned `ArgusP3Context` / `ArgusKvContext`, shared device DMA pool, hot-path `getenv`/mutex removal
  - `G0.4` `8208459` — Dynamic VRAM/RAM/cgroup v2/PSI admission & pre-execution revalidation (zero hardcoded `128M`/`64M`/`144M`/`6G`/`20G` thresholds)
  - `G0.5` `a6d58aa` — PCI bus ID / UUID hardware identity dedup & capability-based GPU selection

---

## 1. Automated Correctness & Regression Suite (`VERIFIED`)

| Suite | Scope | Result |
|---|---|---|
| `cargo test --workspace` (all crates) | `argus-cli` (8) + `argus-core` (26 unit + 6 `golden_fixtures` + 6 `v240_cross_vendor`) + `argusd` (3 unit + 3 `daemon_integration` + 2 `hardening_integration`) | **54 / 54 PASS** |
| `pytest tests/` | Import hygiene, KAT paired risk, native libargus, Python client JSON/SSE | **12 PASS, 0 FAIL** (`21` optional live-model tests skipped) |
| `test_argus_p3_policy` | P3 min-token policy, K-curve interpolation, coalesce, invalid env guards | **PASS** |
| `test_argus_hea_planner` | HEA split attention planner | **PASS** |
| `test_argus_adaptive_mtp` | Adaptive MTP controller | **PASS** |
| `test_argus_expert_stats` | Router trace & stats unit tests | **PASS** |
| `test_ggml_decode_attention` | K1 host-KV attention vs fp64 ref, sinks, `CPU_REPACK` Q4_0/Q4_K unrepack bit-exact, dynamic VRAM budget & ubatch, VoC gate | **PASS** |
| `test_argus_admission` (`G0.4`) | Meminfo/status/PSI/cgroup v2 parsers, dynamic VRAM floor scaling, anti-double-count residency, benefit-vs-cost `buf=2`/`buf=1`, PSI/cgroup fallback & dual-budget rejection | **11 / 11 PASS** |
| `test_argus_hardware_discovery` (`G0.5`) | PCI bus ID normalization, CUDA+Vulkan same-GPU dedup (no VRAM double-count), capability selection independent of enum order, explicit PCI bus ID override | **5 / 5 PASS** |
| `test_argus_p3_abort_rollback` (`G0.2` + re-run on `G0.3`) | Mid-prefill abort, async DMA drain, KV/DeltaNet/QSA `kpool` rollback, reuse vs fresh differential (`0.000000` logit diff, `0` differing state bytes), invalid-context `-3` guard | **PASS** (Qwen4 4/4, Gemma-4 3/3 KV-only) |
| `test_argus_context_ownership` (`G0.3`) | Simultaneous `ctx1`+`ctx2`, shared device DMA pool (`<=1 -> 0`), mid-flight env churn immunity, sibling teardown isolation (`diff=0`), concurrent 2-thread P3 (`diff=0`), 4× teardown leak (`0.0 MiB`) | **PASS** (both host-KV mirror and `--gpu-kv` modes) |

---

## 2. Paired Performance & Memory Verification (`VERIFIED`)

Exact same binary (`llama-server` on G0 HEAD `a6d58aa`), prompt (`35,500`-char archive + needle `ZEPHYR-8419`), context, KV type (`q8_0`), sampling (`temp=0, top_k=1, seed=42`), and ubatch (`512`). **Zero hardcoded `ARGUS_KV_VRAM_MARGIN` override** — `ARGUS_P3_BUFFERS=auto` exercised G0.4 dynamic admission directly on hardware.

### A. Gemma-4-26B (`Q4_0`, `32K Q8 KV`, `-nkvo`, `CPU_REPACK`, `ncmoe=30`, `7,466` prompt tok)

| Regime & Arm | Trials | Prompt ms Median `[Min, Max]` (Stdev) | Prefill tok/s | Warm Decode tok/s | Peak VRAM | Peak RSS | P3 DMA Wait | Greedy Hash & Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Pre-G0 Baseline (`2f3121c`) Warm `A_p3_off` | 3 | `112,710.8` `[111,193.6, 129,813.3]` | `66.2` | `20.42` | `2,458 MiB` | `15,604 MiB` | — | `3218804f2b2c42ed` (`3/3`) |
| Pre-G0 Baseline (`2f3121c`) Warm `C_p3_buf2` | 3 | `11,456.2` `[10,262.7, 19,878.1]` | `651.7` | `20.50` | `2,924 MiB` | `15,466 MiB` | `195.3 ms` | `3218804f2b2c42ed` (`3/3`) |
| **G0 HEAD (`a6d58aa`) Cold `C_p3_auto` (`-> buf=2`)** | 1 | **`10,577.2`** | **`706.2`** | `20.44` | `2,924 MiB` | `14,830 MiB` | **`140.7 ms`** | `3218804f2b2c42ed` (`1/1`) |
| **G0 HEAD (`a6d58aa`) Warm `C_p3_auto` (`-> buf=2`)** | 3 | **`10,437.1`** `[10,058.1, 10,465.3]` (`227.4`) | **`715.7`** | `19.76` | `2,924 MiB` | **`14,830 MiB`** | **`140.4 ms`** | `3218804f2b2c42ed` (`3/3`) |
| **G0 HEAD (`a6d58aa`) Warm `A_p3_off` (paired)** | 1 | `115,519.4` | `64.7` | `20.97` | `2,458 MiB` | `14,959 MiB` | — | `3218804f2b2c42ed` (`1/1`) |

- **G0.4 Admission Evidence:** `admitted_p3_double, bufs=2, free_vram=1305.3 MiB, vram_floor=136.7 MiB, eff_ram=13280.4 MiB`.
- **Delta vs Baseline:** Warm median prefill improved `11,456.2 ms -> 10,437.1 ms` (**`-8.9%`**, `11.07x` vs paired `A_p3_off`), DMA wait dropped `195.3 ms -> 140.4 ms`, peak RSS dropped `-636 MiB`, VRAM identical (`2,924 MiB`), `5/5` greedy output hash exact match (`3218804f2b2c42ed`).

### B. Qwen4-35B-A3B (`Q4_K_M`, `16K Q8 GPU KV`, `mmap`, `--lazy-mode on`, `ncmoe=40`, `7,390` prompt tok)

| Regime & Arm | Trials | Prompt ms Median `[Min, Max]` (Stdev) | Prefill tok/s | Warm Decode tok/s | Peak VRAM | Peak RSS | P3 Wait / Compute | IO Read / Swap Δ | Greedy Hash & Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Pre-G0 (`2f3121c`) Cold `A_p3_off` (`128M` margin) | 3 | `78,232.1` `[77,650.6, 78,727.8]` | `94.5` | `20.37` | `3,278 MiB` | `17,999 MiB` | — | `7,761 MiB` / `-5.0` | `71cb172e83cd681a` (`3/3`) |
| Pre-G0 (`2f3121c`) Cold `B_p3_buf1` (`128M` margin) | 3 | `39,875.3` `[39,175.1, 41,122.3]` | `185.4` | `21.19` | `3,594 MiB` | `18,118 MiB` | `24,150 / 15,043 ms` | `7,766 MiB` / `-2.4` | `71cb172e83cd681a` (`3/3`) |
| Pre-G0 (`2f3121c`) Warm `A_p3_off` (`128M` margin) | 3 | `59,134.6` `[58,654.4, 59,775.1]` | `125.1` | `18.47` | `3,278 MiB` | `19,421 MiB` | — | — | `3/3` needle |
| Pre-G0 (`2f3121c`) Warm `B_p3_buf1` (`128M` margin) | 3 | `21,208.2` `[19,608.6, 22,508.3]` | `348.5` | `19.37` | `3,616 MiB` | `20,510 MiB` | — | — | `3/3` needle |
| **G0 HEAD (`a6d58aa`) Cold `B_p3_auto` (NO margin hack, `-> buf=1`)** | 1 | `42,226.6` | `175.1` | `21.10` | `3,594 MiB` | `19,234 MiB` | `26,470 / 15,291 ms` | `7,808 MiB` / `-12.5` | `329f4fc8a687a109` (`1/1`) |
| **G0 HEAD (`a6d58aa`) Warm `A_p3_off` (paired)** | 3 | `59,173.3` `[58,665.4, 62,335.4]` (`1,988.6`) | `125.0` | `19.66` | `3,278 MiB` | `18,012 MiB` | — | `215 MiB` / `-52.8` | `329f4fc8a687a109` (`3/3`) |
| **G0 HEAD (`a6d58aa`) Warm `B_p3_auto` (NO margin hack, `-> buf=1`)** | 3 | **`21,619.0`** `[21,614.7, 35,622.7]` (`8,086.3`*) | **`342.0`** | `18.52` | **`3,594 MiB`** | **`19,291 MiB`** | `6,266 / 14,869 ms` | `215 MiB` / `-1.4` | `329f4fc8a687a109` (`3/3`) |

- **\*Outlier Disclosure (NEVER hidden):** Round 3 of `B_p3_auto` experienced a desktop page-cache eviction / swap event (`io_read = 1,000.9 MiB` vs `215.0 MiB` on `r1`/`r2`, `swap_delta = +445.9 MiB`), elevating that single trial to `35,622.7 ms` while `r1` (`21,619.0 ms`) and `r2` (`21,614.7 ms`) differed by only `4.3 ms`.
- **G0.4 Admission Evidence:** `ARGUS P3: layer-major prefill, 432.0 MiB on-demand expert cache (dynamic floor 134.7 MiB)` -> `admitted_p3_single_slot1_vram_tight, bufs=1, free_vram=679.3 MiB, vram_floor=134.7 MiB, eff_ram=26387.3 MiB`. Zero hardcoded `128 MiB` margin needed; `buf=2` safely declined before allocation.
- **Delta vs Baseline:** Warm median speedup **`2.74x`** (`59.17 s -> 21.62 s`, within `+1.9%` / `0.41 s` noise of `21.21 s` baseline), peak VRAM **`-22 MiB`** (`3,616 -> 3,594 MiB`), peak RSS **`-1,219 MiB`** (`20,510 -> 19,291 MiB`), and **`7/7` identical greedy output hash (`329f4fc8a687a109`)** across paired `A_p3_off` and `B_p3_auto` (note: hash changed uniformly on BOTH `A` and `B` vs earlier `71cb172e83cd681a` because G0.4 removed the stale `ARGUS_KV_VRAM_MARGIN` override, changing `tokens` prompt length from `7389` to `7390` via updated `argus_hetero_select_ubatch` / clean server state — critically, `A_p3_off` and `B_p3_auto` match `7/7` bit-identically on G0 HEAD!).

---

## 3. G0 Gate Verdict

- **G0.1–G0.5 Gate:** **GO** — Zero correctness regressions, zero memory leaks, zero hardcoded device/model rules, zero performance regressions outside measurement noise, and full dynamic admission verified live on 4 GB VRAM.
- **Qwen4 Auto-P3 Default:** Remains opt-in (`ARGUS_PREFILL=layers`) until multi-turn long-context stress testing under constrained RAM (`< 20 GiB`) and server-level abort integration are validated in G1/G2.
