# ARGUS v2.5.0 RTX 3050 Ti Hardware Validation Ledger (2026-12-06)

> **Hardware:** NVIDIA RTX 3050 Ti Laptop GPU 4 GiB (PCIe Gen3 ×4, Driver `620.85.02`, CUDA `13.5`) · Intel Core i5-11300H (4P/8T) · 32 GiB DDR4 (`31.1 GiB` OS-visible) · Arch Linux.  
> **Pinned Backend Binary:** `llama.cpp` `1579b02545274244eb159d204218d8dfab37baf0` + `integrations/llama.cpp/argus.patch` (`build-cuda`, `sha256: d48d32998d52865bef9458ca48f42264f63fea7418594d03890ba798d075301d`).  
> **Context Transparency:** Every measurement row reports **Allocated Context Capacity (`-c`)** separately from **Measured Prompt Tokens** actually evaluated during the run.

---

## 1. Auto Memory Config & Pre-Launch Memory Fit Preflight (`[DOĞRULANDI]`)

Scope verified from `experiment/auto-memory-config` (`53388f0`, building on `experiment/auto-memory-fit` `ae1fe8a`) plus follow-up fixes (`c573c50`, `a73c70c`).

### 1.1 `Qwen4-35B-A3B` (3-Shard `32.90 GB`, MTP OFF, `lazy_mode="on"`, `flash_attn="on"`, `vram_profile="balanced"`)

Greedy deterministic completions (`temperature=0.0`, `seed=42`; 6 repeats on the 70-token short prompt, plus 1 long 3,923-token prompt where capacity allowed).

| Arm / Config | Resolved `-c` / KV / Placement | Allocated Ctx (`-c`) | Measured Prompt Tok | Short TTFT Median | Short / Long Prefill (`tok/s`) | Short Decode Median (`tok/s`) | Peak VRAM | Backend `VmHWM` | Greedy Hash (Short) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline Pre (explicit)** | `32768`, `q4_0`, GPU KV (`ncmoe=40`) | `32,768` | `70` / `3,923` | `915.33 ms` | `76.80` / `91.42` | **`22.21`** | **`3,318 MiB`** | `18.32 GiB` | `a45af7ddc9b10a3b` |
| **Baseline Post (explicit, warm)** | `32768`, `q4_0`, GPU KV (`ncmoe=40`) | `32,768` | `70` / `3,923` | `1,282.40 ms` | `55.78` / `79.93` | **`19.48`** | **`3,318 MiB`** | `18.40 GiB` | `a45af7ddc9b10a3b` |
| **Context Auto only (`ctx="auto", kv="q4_0"`)** | `32768`, `q4_0` preserved, GPU KV (`ncmoe=40`) | `32,768` | `70` / `3,923` | `1,110.38 ms` | `63.42` / `70.96` | **`20.50`** | **`3,318 MiB`** | `17.79 GiB` | `a45af7ddc9b10a3b` *(bit-exact)* |
| **KV Auto only @ 32K (`ctx=32768, kv="auto"`)** | `32768` preserved, `f16` (`-nkvo` + S1 `31,744/32,768`, `k1=100`) | `32,768` | `70` / `3,923` | `1,673.41 ms` | `42.67` / `66.61` | `5.93` (`-71.5%`) | `3,620 MiB` (`+302`) | `18.89 GiB` | `8722041bb795b7a4` |
| **KV Auto only @ 16K (`ctx=16384, kv="auto"`)** | `16384` preserved, `f16` (`-nkvo` + S1 `16,384/16,384`, `k1=100`) | `16,384` | `70` | `1,596.26 ms` | `43.93` / — | `8.29` | `3,258 MiB` | `18.48 GiB` | `8722041bb795b7a4` |
| **Both Auto (`ctx="auto", kv="auto"`)** | `32768`, `f16` (`-nkvo` + S1 `31,744/32,768`, `k1=100`) | `32,768` | `70` / `3,923` | `1,694.19 ms` | `41.84` / `69.54` | `5.93` | `3,620 MiB` | `18.96 GiB` | `8722041bb795b7a4` |
| **Stock `llama.cpp --fit on` (`--lazy-mode on`)** | `4096`, `f16`, GPU KV (`ARGUS_AUTO=0`) | `4,096` | `70` | `2,911.14 ms` | `24.07` / — | `13.44` | `2,830 MiB` | `18.59 GiB` | `8722041bb795b7a4` |

**Key Engineering Takeaway (Honest Caveat):**
- `--num-ctx auto` with explicit `--kv-cache-type q4_0` keeps `Qwen4-35B-A3B` on the fast GPU-KV path (**`20.50 tok/s`**, `3,318 MiB` VRAM, bit-exact parity with explicit baseline `22.21 / 19.48 tok/s`).
- `--kv-cache-type auto` intentionally selects unquantized `f16` KV and never silently downgrades to lossy `q4_0`/`q8_0`. On 4 GB `Qwen4-35B-A3B`, `f16` KV (`800 MiB` at 32K, `400 MiB` at 16K) exceeds GPU-KV headroom and spills via `-nkvo` (`ARGUS_AUTO=1`), hitting `k1_cpu_calls=100` (`5.93–8.29 tok/s`, `+302 MiB` VRAM at 32K). Users on 4 GB GPUs running Qwen4 should pair `--num-ctx auto` with explicit `--kv-cache-type q4_0`.
- Explicit settings are never silently altered: `ctx=32768`, `ctx=16384`, and `kv="q4_0"` were strictly preserved in all arms.

### 1.2 Small & Different-Geometry GGUFs + Stock `--fit on` Controls

| Model (Geometry) | Arm | Allocated Ctx (`-c`) | Measured Prompt Tok | Decode Median (`tok/s`) | Peak VRAM | Parity / Notes |
|---|---|---:|---:|---:|---:|---|
| `stories15M.gguf` (`head_dim=48, ctx_train=128`) | Legacy fixed (`131072, q4_0`) | — | — | Crashed (`exit 1`) | `136 MiB` | Failed context creation |
| `stories15M.gguf` (`head_dim=48, ctx_train=128`) | ARGUS `auto/auto` (`f16, ngl=7`) | `128` | `9` | **`579.27`** | **`206 MiB`** | Bit-exact `1a9d0d701631ac02` |
| `stories15M.gguf` (`head_dim=48, ctx_train=128`) | Stock `--fit on` | `128` | `9` | `1,070.81` | `224 MiB` | Bit-exact `1a9d0d701631ac02` |
| `qwen2.5-0.5b-instruct-q4_k_m` (`head_dim=64, ctx_train=32768`) | ARGUS `auto/auto` (`f16, ngl=25`) | `32,768` | `69` / `3,865` | **`252.15`** | **`980 MiB`** | Bit-exact `486e7b79637dada6`; 3,865-tok needle `COBALT-7914` PASS |
| `qwen2.5-0.5b-instruct-q4_k_m` (`head_dim=64, ctx_train=32768`) | ARGUS explicit (`4096, q8_0`) | `4,096` | `69` | `243.97` | `592 MiB` | Explicit `4096` & `q8_0` preserved |
| `qwen2.5-0.5b-instruct-q4_k_m` (`head_dim=64, ctx_train=32768`) | Stock `--fit on` | `32,768` | `69` / `3,865` | `250.06` | `984 MiB` | Bit-exact `486e7b79637dada6`; needle PASS |
| `gemma-4-E4B-it-Q4_K_M` (`head_dim_k=512, swa_k=256`) | ARGUS `auto/auto` (`f16, ngl=26/42`) | `32,768` | `73` | **`20.45`** | **`2,526 MiB`** | Started cleanly at full 32K cap |
| `gemma-4-E4B-it-Q4_K_M` (`head_dim_k=512, swa_k=256`) | Stock `--fit on` (`--lazy-mode on`) | `4,096` | `73` | `29.11` | `2,784 MiB` | Stock cut context to 4K |

### 1.3 Pre-Launch Refusal Without Backend Spawn (Synthetic Metadata — No Large Download)

Verified with an instrumented stub binary writing a sentinel marker if executed (`backend_spawned_marker_exists = false` in all 4 cases, plus automated Rust integration tests in `hardening_integration.rs`):

| Test Case | Config | Backend Spawned? | Supervisor State & Refusal Reason |
|---|---|---:|---|
| Synthetic `1.2 TB` sparse `future_unknown` GGUF | `memory_fit_preflight: true` | **NO (`false`)** | `ERROR`: `1144409 MiB` weights, `3233 MiB` usable VRAM, `>= 1143736 MiB` required RAM vs `24436 MiB` available |
| Synthetic `1.2 TB` sparse `future_unknown` GGUF | `num_ctx: "auto", kv_cache_type: "auto"` | **NO (`false`)** | `ERROR`: requires supported causal GGUF with validated attention/weight metadata |
| Synthetic `60 GiB` known-arch `llama` GGUF | `num_ctx: "auto", kv_cache_type: "auto"` | **NO (`false`)** | `ERROR`: rejected before launch with RAM/VRAM budget rationale (`argus-core` + `hardening_integration`) |
| `stories15M.gguf` (`head_dim=48`) | `num_ctx: "auto", kv_cache_type: "q4_0"` | **NO (`false`)** | `ERROR`: explicit `q4_0` incompatible with `head_dim=48`; **requested codec not changed** |

---

## 2. KV Tier Placement Evidence (`[DOĞRULANDI]` — Offline Tool Merged, New Hot/Cold Policy `NO-GO`)

Evaluated `experiment/kv-tier-evidence` (`2ebfa05`, plus `-lv 4` logging fix `5426eaa`) across **60 fresh-server physical trials** on `gemma-4-26B_q4_0-it.gguf` (`sha256: 3eca3b8f...`, `-ncmoe 30 -t 4 -tb 6 -fa on -ctk q4_0 -ctv q4_0 --no-context-shift -lv 4`, `K=8`, `seed=2026`, MTP/VoC OFF). Both equal-capacity (`paired`) and fixed-budget (`frontier`) JSONL datasets passed `scripts/compare_kv_tiers.py` (`rc=0`).

### 2.1 Equal-Capacity Paired Comparison (`-c 8192`, 3 Alternating Repeats, Gemma 4 `<|turn>` Template)

| Workload | Arm | Allocated Ctx (`-c`) | Measured Prompt Tok | TTFT Median | Decode Median | Peak VRAM | Peak RSS | Mirror / Telemetry | Retrieval & Hash |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `needle_4k` | `native` | `8,192` | `4,171` | **`5,876.7 ms`** | `20.57 tok/s` | `2,734 MiB` | **`14,344 MiB`** | `0` mirror (`p3_bufs=2`, `s1_gpu=0`) | **3/3 PASS** (`99678da13eb9`) |
| `needle_4k` | `s1-same` (`-nkvo`) | `8,192` | `4,171` | `6,046.9 ms` (`+2.9%`) | `19.79 tok/s` | **`2,688 MiB`** | `14,389 MiB` | `45.0 MiB` (`8,192/8,192`, `s1_gpu=10`) | **3/3 PASS** (`99678da13eb9`, bit-exact) |
| `needle_4k` | `s1-f16` (`-nkvo`, `F16=1`) | `8,192` | `4,171` | `6,055.4 ms` (`+3.0%`) | **`22.14 tok/s`** | **`2,688 MiB`** | `14,389 MiB` | `160.0 MiB` (`8,192/8,192`, `s1_gpu=10`) | **3/3 PASS** (`99678da13eb9`, bit-exact) |
| `short_math` | `native` | `8,192` | `74` | `2,944.0 ms` | `22.37 tok/s` | **`2,054 MiB`** | `14,344 MiB` | `0` mirror (`p3_bufs=0`) | Hash `118c77a3eb8d` |
| `short_math` | `s1-same` (`-nkvo`) | `8,192` | `74` | `2,940.6 ms` | `21.50 tok/s` | `2,416 MiB` (`+362`) | `14,389 MiB` | `45.0 MiB` (`8,192/8,192`, `s1_gpu=10`) | Hash `b28d8fcd1bb0` (diverged) |
| `short_math` | `s1-f16` (`-nkvo`, `F16=1`) | `8,192` | `74` | `2,945.4 ms` | `22.18 tok/s` | `2,416 MiB` (`+362`) | `14,389 MiB` | `160.0 MiB` (`8,192/8,192`, `s1_gpu=10`) | Hash `118c77a3eb8d` (matched native) |

### 2.2 Fixed Memory Budget Frontier (`peak_vram <= 3,686 MiB`, `peak_rss <= 25,600 MiB`)

| Allocated Ctx (`-c`) | Measured Prompt Tok | Arm | TTFT | Prefill (`tok/s`) | Decode (`tok/s`) | Peak VRAM | Peak RSS | Mirror & P3 Telemetry | Retrieval & Hash |
|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `32,768` | `15,388` | `s1-same` | `20.06 s` | `767.4` | `18.30` | **`2,784 MiB`** | `14,549 MiB` | `180 MiB` (`32,768/32,768`), `p3_bufs=2` | PASS (`3474e1236d85`) |
| `32,768` | `15,388` | `s1-f16` | `20.07 s` | `767.9` | `18.83` | `3,016 MiB` | `14,550 MiB` | `640 MiB` (`32,768/32,768`), `p3_bufs=2` | PASS (`3474e1236d85`) |
| `65,536` | `15,388` | `native` | **`19.31 s`** | **`797.8`** | `18.34–19.35` | `3,286 MiB` | `14,401 MiB` | `0` mirror, `p3_bufs=2` | PASS |
| `65,536` | `15,388` | `s1-same` | `20.07 s` | `767.4` | `18.24–19.05` | **`2,998 MiB`** | `14,761 MiB` | `360 MiB` (`65,536/65,536`), `p3_bufs=2` | PASS (`3474e1236d85`) |
| `65,536` | `15,388` | `s1-f16` | `23.76 s` | `648.1` (`-15.5%`) | `19.00–19.56` | `3,472 MiB` | `14,761 MiB` | `1,280 MiB` (`65,536/65,536`), **`p3_bufs=1`** | PASS (`3474e1236d85`) |
| `131,072` | `15,388` | `native` | `93.81 s` | `164.1` | `19.03` | `3,162 MiB` | `14,469 MiB` | **`p3_ready=false`** (P3 lost) | PASS |
| `131,072` | `15,388` | `s1-same` | **`23.71 s`** (`3.96×`) | **`649.6`** | `18.27` | `3,304 MiB` | `15,188 MiB` | **`720 MiB` (`131,072/131,072`, 100%)**, `p3_bufs=1` | PASS (`3474e1236d85`) |
| `131,072` | `15,388` | `s1-f16` | `23.80 s` | `647.0` | `19.99` | `3,528 MiB` (`+224`) | `15,188 MiB` | `945 MiB` (**`48,384/131,072`**, 36.9%), `p3_bufs=1` | PASS (`3474e1236d85`) |
| `131,072` | `4,171` | `native` / `s1-same` / `s1-f16` | `30.17 s` / **`9.09 s`** / `9.06 s` | `138.3` / **`459.4`** / `460.9` | `20.54` / `19.65` / `21.74` | `3,162` / `3,304` / `3,528 MiB` | `14,464` / `15,187` / `15,187 MiB` | `native` `p3=false`; `s1-same` 100%; `s1-f16` 36.9% | **3/3 PASS** (`99678da13eb9`, bit-exact) |

### 2.3 Unsupported Arms & Policy Verdict
- **`unsupported` arms:** Non-`q4_0`/`q8_0` host KV codecs (e.g., `f16` host KV rejected by `compare_kv_tiers.py`), UMA/CPU regimes (`R4`/`R0` disable S1 mirror), `argus_skip` attention models (MLA, sinks, ALiBi, soft-cap, Grok), and `Qwen4` `f16` `-nkvo` (hits `k1_cpu_calls=100`, not pure S1).
- **Verdict (`NO-GO` on new runtime policy):** At equal `8K` capacity, `native` already beats S1 on TTFT and short-prompt VRAM; at `64K–131K` fixed budget, existing `s1-same` dominates `s1-f16` (preserving `p3_bufs=2` at 64K and 100% vs 36.9% mirror coverage at 131K with `224 MiB` lower VRAM). **No new hot/cold KV policy is enabled.** Only the offline verifier (`scripts/compare_kv_tiers.py`) and updated worksheet (`docs/kv-tier-evidence.md`) are shipped.

---

## 3. Local Bounded Document Chat & Native OpenAI Web Tools (`[DOĞRULANDI]`)

Verified live on RTX 3050 Ti (`gemma-4-E4B-it-Q4_K_M.gguf`) via headless Chrome (CDP) against the combined `argusd` binary (`a28fac0`), plus Rust integration tests (`daemon_integration.rs`).

### 3.1 Local PDF / XLSX / DOCX End-to-End WebUI Matrix
| Check | Fixture / Scenario | Result | Observed Evidence |
|---|---|---|---|
| **PDF citation** | 2-page `sample_report.pdf` | **PASS** | Answered `KESTREL-8821, sayfa 2`; `web_disabled=True`; `export_clean=True` |
| **XLSX citation** | 2-sheet `sample_sheet.xlsx` | **PASS** | Answered `Konum: Ankara-B4, Sayfa Adı: Depo, Hücre Adresi: B2 (Depo!A2:B2)`; `web_disabled=True`; `export_clean=True` |
| **DOCX citation** | 3-paragraph `sample_memo.docx` | **PASS** | Answered `FALCON-3190`, `[Word başlık: Mimari Karar / paragraf 3]`; `web_disabled=True`; `export_clean=True` |
| **Rejection suite (5/5)** | `corrupt.pdf`, `empty_text.pdf` (no OCR), `oversized.pdf` (>1 MiB), `corrupt.docx`, `macro.xlsm` | **PASS** | All 5 cleanly rejected with explicit Turkish errors (client + server limit check for >1 MiB) |
| **Privacy & isolation** | New chat + `localStorage` + export + network audit | **PASS** | `leaked_in_localStorage=[]`, `leaked_in_new_chat_dom=[]`, `non_local_network_requests=[]` (`15/15` loopback), `tools` stripped from backend payload on document turns |
| **Stream cancel & recovery** | Mid-stream Stop button → next turn `"3+4?"` | **PASS** | Cancelled cleanly (`aria-label="Gönder"`), next turn answered `7` |

### 3.2 Native OpenAI Function-Calling Web Search (`web_search` + `web_fetch`)
- Verified live on `gemma-4-E4B` via `/api/chat` (`web_search: true`, no document): model autonomously emitted OpenAI `tool_calls` (`web_search`), received live grounded results (4 sources including `https://github.com/Zwannfrederick/argus`), and streamed an accurate summary with zero errors.
- SSRF hardening (`web_fetch.rs`) and `<untrusted_web_data>` prompt-injection delimiter neutralization (`web_search.rs`) verified by unit tests (`12/12` `argusd` unit tests).

---

## 4. Automated Verification Summary (`[DOĞRULANDI]`)

- `cargo fmt --manifest-path rust/Cargo.toml --check`: **PASS**
- `cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings`: **PASS** (`0` warnings)
- `cargo test --manifest-path rust/Cargo.toml --locked --workspace -- --test-threads=1`: **62/62 PASS**
- `node --check rust/crates/argusd/assets/markdown.js rust/crates/argusd/assets/app.js` & `node tests/webui_markdown_xss.test.mjs`: **PASS**
- `python3 scripts/compare_kv_tiers.py --self-test`: **PASS**
- `pytest -q tests/test_import_hygiene.py tests/test_python_client.py`: **8/8 PASS**
