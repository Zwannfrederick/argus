# ARGUS G3 — First Independent Native Inference Report & G4 Proposal

> **Branch:** `faz0/engine-pivot` (base `b8466d6`; `main` untouched at `3877de5`, zero remote pushes)  
> **Hardware Under Test:** NVIDIA RTX 3050 Ti Laptop GPU (`4 GB` / `3792 MiB` VRAM, SM 8.6), `32 GB` system RAM, Linux x86_64  
> **Historic Milestone (`VERIFIED`):** ARGUS loaded `Qwen2.5-0.5B-Instruct` (`F16`, `Q4_0`, `Q4_K_M`), ran its own byte-level BPE tokenizer and ChatML template, built and executed its own 24-layer dense computation graph over `libggml`, managed its own contiguous KV cache on `ArgusBufferPool`, enforced cancellation/invalidation contracts, exposed all 35 C ABI v1 symbols via `libargus_native_engine.so`, and generated text end-to-end inside a clean directory containing **zero `libllama.so`, zero `llama-server`, and zero `llama_*` code symbols**.

---

## 1. Native Execution Architecture (`VERIFIED`)

```mermaid
flowchart TD
    subgraph Consumer["Consumers & Control Plane"]
        CLI["argus CLI (--engine inprocess --engine-backend native)"]
        DAEMON["argusd (InProcessRuntime::with_implementation(Native))"]
        RUST["argus-core::engine (RAII Rust FFI, Send + !Sync)"]
        CLI --> RUST
        DAEMON --> RUST
    end

    subgraph NativeABI["libargus_native_engine.so (35 C ABI v1 symbols — ZERO libllama.so)"]
        LIFE["argus_native_abi_lifecycle.cpp\n(device discovery, model/context lifecycle)"]
        EXEC["argus_native_abi_exec.cpp\n(eval, logits, greedy sample, KV, tokenizer)"]
    end

    subgraph NativeRuntime["libargus_native_runtime.so (ZERO libllama.so)"]
        ARCH["ModelArchDesc (argus_arch_desc.*)\nMetadata-only Qwen2 dense validation"]
        WLOAD["NativeWeightModel (argus_weight_loader.*)\nCPU mmap zero-copy + GPU offload + reclaim"]
        KV["NativeKvCache (argus_kv_cache.*)\nContiguous F16/Q8_0/Q4_0 on ArgusBufferPool"]
        RUN["Qwen2Runner (argus_qwen2_runner.*)\n19-op graph, ggml_set_rows, static decode reuse,\nFA/Standard dispatch, cancel + overwrite invalidation"]
        TOK["ArgusTokenizer (argus_tokenizer.* + argus_unicode_tables.h)\nByte-level BPE, Unicode Qwen2 pre-tok, streaming UTF-8, ChatML"]
        ARCH --> WLOAD
        WLOAD --> RUN
        KV --> RUN
    end

    subgraph NativeCore["libargus_native_core.so (links ONLY libggml-base.so)"]
        GGUF["NativeGgufModel (G2.1)"]
        POOL["ModelWeightStore + ArgusBufferPool (G2.4)"]
        RES["ResidencyController (G2.5)"]
    end

    subgraph Substrate["Swappable Compute Substrate"]
        GGML["libggml / libggml-base / libggml-cuda / libggml-cpu"]
    end

    RUST -->|"dlopen libargus_native_engine.so\n(zero silent fallback)"| NativeABI
    NativeABI --> NativeRuntime
    NativeRuntime --> NativeCore
    NativeRuntime --> GGML
    NativeCore --> GGML
```

---

## 2. Atomic Commit Chain (M1–M9) (`VERIFIED`)

| Milestone | Commit | Key Deliverables |
|---|---|---|
| **M1** (`G3.1–G3.2`) | `3238ddb` | Metadata-driven `ModelArchDesc` + `NativeWeightModel` (CPU mmap `291/291` pointer-identical zero-copy, GPU offload + host page reclaim, 5-dtype mixed `Q4_K_M` preservation, tied-embedding support, admission rollback) — `test_argus_g3_m1_weights`: **85/85 PASS** |
| **M2–M3** (`G3.3–G3.4`) | `8211898` | Contiguous `NativeKvCache` on `ArgusBufferPool` + 24-layer `Qwen2Runner` + **First Independent Native Token** (`Token 0 = 330`, **`max_abs = 0.000000`** bit-exact across all `151,936` logits, `16/16` greedy match) |
| **M4** (`G3.5`) | `cc09d6c` | Layer-level differential verifier (`argus_g3_native_diff`) + 128-token free-running/teacher-forced & Turn-2 multi-turn KV reuse suite across `F16`, `Q4_0`, `Q4_K_M` — **801/801 stages & 72/72 KV layers `0.00e+00` bit-exact** |
| **M5** (`G3.6`) | `e58d38b` | Standalone `ArgusTokenizer` (byte-level BPE + Unicode General Category Qwen2 pre-tokenizer + `StreamingUtf8Decoder` + Qwen2.5 ChatML template) — **22/22 (`100.0%`) token-ID & EOG parity**, `1.55×` faster than `libllama` |
| **M6** (`G3.7`) | `27e06ac` | End-to-end zero-`libllama` English & Turkish text generation (`EOS`, stop-string, max-tokens, prefill & mid-decode context overflow, cancel + recovery) — `test_argus_g3_m6_generate`: **15/15 PASS** |
| **M7** (`G3.3/G3.8`) | `41b2653` | `ggml_set_rows` + static decode graph reuse (unlocking automatic GGML CUDA Graph replay) + 8-arm dispatch matrix (`F16`/`Q4_0`/`Q4_K_M` × `F16`/`Q8_0`/`Q4_0` KV × `FlashAttn`/`Standard` × `CUDA`/`CPU`) — **8/8 `0.00e+00` bit-exact** + unsupported `Q4_0 KV + Standard` cleanly rejected |
| **M8** (`G3.9`) | `c0f0d8a` | `libargus_native_engine.so` (all `35` C ABI v1 symbols, zero `libllama.so`) + orthogonal Rust `EngineImplementation` (`--engine-backend reference\|native` separated from `--engine subprocess\|inprocess`) + `argus-cli` & `argusd` integration + `g3_native_engine_end_to_end_zero_libllama` live test + `daemon_integration` (`3/3`) |
| **M9** (`G3.10–G3.12`) | `76994b1` | 60-check C ABI safety/stress suite (`test_argus_g3_m9_safety`: **60/60 PASS**), decode-mask fast path, modular ABI split (`561` + `399` + `93` LOC, all files strictly `< 1000` LOC), 8-workload ABBA paired benchmarks (**8/8 >= 95% decode parity**), and clean-environment zero-`libllama` proof |

---

## 3. M3 — First Independent Native Token Evidence (`VERIFIED`)

Recorded permanently in [m3_first_native_token.json](m3_first_native_token.json):
- **Commit Hash:** `8211898`
- **Model:** `qwen2.5-0.5b-instruct-fp16.gguf` (`F16` weights, `F16` KV, `ngl=99`, `flash_attn=true`)
- **Input Token IDs (`15` tokens):** `[840, 20772, 304, 825, 2797, 11652, 3170, 4938, 33394, 13388, 444, 10994, 3950, 9471, 25]`
- **Native Output Token 0:** **`330`** (`top1 logit = 17.687130`, `top1-top2 margin = 1.285055`)
- **Reference Output Token 0:** **`330`** (`top1 logit = 17.687130`, `top1-top2 margin = 1.285055`)
- **Full `151,936`-Vocab Logits Comparison:** `max_abs_diff = 0.0`, `mean_abs_diff = 0.0`, `rmse = 0.0`, `cosine = 1.00000000`, `top5_overlap = 5/5`, `nan_inf = 0` (**bit-exact**)
- **16-Token Greedy Sequence:** `16/16` exact match (`[330, 4086, 21634, 525, 6188, 311, 6923, 3460, 14713, 315, 1467, 6157, 11, 714, 807, 614]`)
- **Execution Time (initial uncached M3 run):** `prefill_15tok = 175.36 ms`, `decode_15tok = 180.52 ms` (`83.09 tok/s`; later accelerated to `135.5 tok/s` F16 / `250–282 tok/s` Q4 after M7/M9 static decode graph reuse + decode-mask fast path)
- **Loaded Runtime Libraries (`/proc/self/maps`):** `libargus_native_core.so.1.0.0`, `libargus_native_runtime.so.1.0.0`, `libggml*.so.1.2.0`, CUDA/cuBLAS, glibc/libstdc++ — **`runtime_libllama_loaded: false`**

---

## 4. M4 & M7 — Tensor-Level Differential Verification Report (`VERIFIED`)

Raw JSON reports: [m4_differential_report.json](m4_differential_report.json), [m7_quant_kv_dispatch.json](m7_quant_kv_dispatch.json).

### 4.1 24-Layer Intermediate Tensor, KV State & 128-Token Parity (`F16`, `Q4_0`, `Q4_K_M`)

| Variant | Prefill Stages Bit-Exact | Worst Stage `max_abs` | First Diverging Op | 24-Layer KV (`K`/`V` `max_abs`) | Free-Running `32` / `128` | Teacher-Forced `128` (`step127 max_abs`) | Multi-Turn Turn-2 `32` (`max_abs`) |
|---|---:|---:|---|---:|---:|---:|---:|
| **`F16`** | **`267/267`** | `0.00e+00` | `NONE` | `0.0` / `0.0` | **`32/32`** · **`128/128`** | **`128/128`** (`0.00e+00`) | **`32/32`** (`0.00e+00`) |
| **`Q4_0`** | **`267/267`** | `0.00e+00` | `NONE` | `0.0` / `0.0` | **`32/32`** · **`128/128`** | **`128/128`** (`0.00e+00`) | **`32/32`** (`0.00e+00`) |
| **`Q4_K_M`** (5 mixed dtypes) | **`267/267`** | `0.00e+00` | `NONE` | `0.0` / `0.0` | **`32/32`** · **`128/128`** | **`128/128`** (`0.00e+00`) | **`32/32`** (`0.00e+00`) |

### 4.2 M7 Quantized KV, Attention Dispatch & Backend Matrix (`VERIFIED`)

| Matrix Case | Backend | Attention | KV Dtype | Greedy Match | Turn-2 Match | Step-0 `max_abs` | Final Step `max_abs` | Cosine |
|---|---|---|---|---:|---:|---:|---:|---:|
| `cuda_f16_kv_f16_fa` | CUDA | FlashAttn | `F16` | **`64/64`** | **`32/32`** | `0.00e+00` | `0.00e+00` | `1.00000000` |
| `cuda_q4_0_kv_f16_fa` | CUDA | FlashAttn | `F16` | **`64/64`** | **`32/32`** | `0.00e+00` | `0.00e+00` | `1.00000000` |
| `cuda_q4_k_m_kv_f16_fa` | CUDA | FlashAttn | `F16` | **`64/64`** | **`32/32`** | `0.00e+00` | `0.00e+00` | `1.00000000` |
| `cuda_q4_k_m_kv_q8_fa`* | CUDA | FlashAttn | `Q8_0` | **`64/64`** | **`32/32`** | `0.00e+00` | `0.00e+00` | `1.00000000` |
| `cuda_q4_k_m_kv_q4_fa`* | CUDA | FlashAttn | `Q4_0` | **`64/64`** | **`32/32`** | `0.00e+00` | `0.00e+00` | `1.00000000` |
| `cuda_q4_k_m_kv_f16_std` | CUDA | Standard | `F16` | **`32/32`** | **`32/32`** | `0.00e+00` | `0.00e+00` | `1.00000000` |
| `cpu_q4_k_m_kv_f16_fa` | CPU | FlashAttn | `F16` | **`16/16`** | **`32/32`** | `0.00e+00` | `0.00e+00` | `1.00000000` |
| `cpu_q4_k_m_kv_f16_std` | CPU | Standard | `F16` | **`16/16`** | **`32/32`** | `0.00e+00` | `0.00e+00` | `1.00000000` |
| `q4_0 KV + Standard` | CUDA | Standard | `Q4_0` | **Rejected cleanly** (`ARGUS_STATUS_UNSUPPORTED`: quantized V requires FlashAttention) |

*\*Quantized KV Scientific Note (`VERIFIED`): `Qwen2.5-0.5B` exhibits extreme channel outliers in `Kcur-0` (`max = 130.4` from `attn_k.bias`). Unrotated `Q8_0`/`Q4_0` KV matches `libllama` (`LLAMA_ATTN_ROT_DISABLE=1`) to `0.00e+00` bit-exact; however, against `F16` ground truth, unrotated `Q4_0` KV degrades `0.5B` generation quality severely (`max_abs = 7.23`, `rmse = 1.98`), whereas `llama.cpp` v240 applies Walsh-Hadamard KV rotation (`n_rot_k/v = 64`) to mitigate outlier quantization loss. Recommendation: keep `F16` KV default for tiny dense models and evaluate native Walsh-Hadamard KV rotation in G4.*

---

## 5. M5 — Independent Tokenizer Parity Report (`VERIFIED`)

Raw JSON report: [m5_tokenizer_parity.json](m5_tokenizer_parity.json).
- **Corpus Coverage (`22/22`, `100.0%` exact token-ID parity vs `libllama`):** Turkish (`çğıöşüÇĞİÖŞÜ`, dotted/dotless `İ`/`ı`), English contractions (`'s/'t/'re/'ve/'m/'ll/'d` case-insensitive), Chinese CJK + mixed digits/ASCII, Greek/Cyrillic/Arabic/Japanese/NBSP Unicode, ZWJ/flag Emoji (`🚀🔥🧠👨‍👩‍👧‍👦🇹🇷✅`), Rust/C++/Python source code, nested JSON, Markdown tables, math symbols (`∫_0^∞`, `√π`, `∑`), whitespace/newlines (`\r\n`, tabs, trailing spaces), special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<tool_call>`, `<|fim_prefix|>`) with both `parse_special=false` and `parse_special=true`, and full ChatML boundaries.
- **EOG Parity (`151643..151665`):** `100%` match (including `<|im_end|>`, `<|endoftext|>`, `<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`).
- **Streaming Partial UTF-8:** `22/22` exact match (`StreamingUtf8Decoder` matches batch `decode()` byte-for-byte with zero split-codepoint corruption).
- **Performance:** Native encode `743.2 µs` vs Reference `1,154.7 µs` (**`1.55×` faster**), metadata-only tokenizer load `115.5 ms`, zero external tokenizer runtime dependencies.
- **Chat Template Note:** `ArgusTokenizer::apply_chat_template` faithfully implements `Qwen2.5-0.5B-Instruct`'s exact GGUF Jinja template (including Qwen's default system prompt when `messages[0].role != "system"`) and explicitly returns `ARGUS_STATUS_UNSUPPORTED` on unknown custom Jinja overrides.

---

## 6. G3.11 — Matched Reference vs ARGUS Native Benchmarks (`VERIFIED`)

Raw JSON report: [g311_native_vs_ref_bench.json](g311_native_vs_ref_bench.json).  
Schedule: **ABBA-balanced** (`ref, nat, nat, ref, ref, nat` — `n=3` independent trials per arm) through the identical `dlopen` C ABI harness (`g3_abi_bench`), `MemAvailable = 18.4–18.6 GiB`, `Memory PSI = 0.00 / 0.00`, GPU `55 -> 67°C`, `runtime_libllama = false` on all 24 native trials.

| Workload (`Qwen2.5-0.5B-Instruct`, `ngl=99`) | Hash Parity | Native Decode (med) | Ref Decode (med) | **Native/Ref Decode** | Native Prefill (med) | Ref Prefill (med) | **Native/Ref Prefill** | Native Load (med) | Ref Load (med) | VRAM Delta (Nat / Ref) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: `F16` + `F16 KV` (`p=256, d=64`)** | **EXACT** | `135.5 t/s` | `136.5 t/s` | **`99.3%`** | `2,883.7 t/s` | `2,918.6 t/s` | **`98.8%`** | **`491.5 ms`** | `3,277.7 ms` | `1,034 / 1,036 MiB` |
| **B: `Q4_0` + `F16 KV` (`p=256, d=64`)** | **EXACT** | `282.0 t/s` | `289.7 t/s` | **`97.3%`** | `5,602.0 t/s` | `6,564.1 t/s` | `85.3%` | **`307.1 ms`** | `1,447.1 ms` | `408 / 408 MiB` |
| **C: `Q4_K_M` + `F16 KV` (`p=15, d=64`)** | **EXACT** | `258.7 t/s` | `261.7 t/s` | **`98.8%`** | `382.3 t/s` | `440.8 t/s` | `86.7%` | **`295.3 ms`** | `1,478.4 ms` | `448 / 448 MiB` |
| **C: `Q4_K_M` + `F16 KV` (`p=256, d=64`)** | **EXACT** | `250.2 t/s` | `260.7 t/s` | **`96.0%`** | `3,679.7 t/s` | `3,682.4 t/s` | **`99.9%`** | **`283.0 ms`** | `1,471.2 ms` | `450 / 450 MiB` |
| **C: `Q4_K_M` + `F16 KV` (`p=1024, d=64`)** | **EXACT** | `245.9 t/s` | `252.3 t/s` | **`97.5%`** | `8,470.7 t/s` | `8,997.8 t/s` | `94.1%` | **`295.2 ms`** | `1,532.8 ms` | `452 / 452 MiB` |
| **D: `Q4_K_M` + `Q8_0 KV` (`p=256, d=64`)** | **EXACT** | `251.2 t/s` | `251.0 t/s` | **`100.1%`** | `3,948.6 t/s` | `4,210.2 t/s` | `93.8%` | **`335.0 ms`** | `1,488.3 ms` | `442 / 444 MiB` |
| **D: `Q4_K_M` + `Q4_0 KV` (`p=256, d=64`)** | **EXACT** | `247.3 t/s` | `254.2 t/s` | **`97.3%`** | `3,765.3 t/s` | `3,466.2 t/s` | **`108.6%`** | **`306.3 ms`** | `1,487.8 ms` | `434 / 438 MiB` |
| **Cold File (`POSIX_FADV_DONTNEED`, `p=256`)** | **EXACT** | `228.5 t/s` | `240.3 t/s` | **`95.1%`** | `1,327.1 t/s`* | `2,428.2 t/s` | `54.7%`* | **`1,386.3 ms`** | `1,639.4 ms` | `450 / 450 MiB` |

- **>= 95% Gate Status (`VERIFIED`):** **8/8 workloads clear `>= 95%` decode parity (`95.1%–100.1%`)**, while warm model loading is **`4.4×–6.7×` faster** (`283–491 ms` vs `1,447–3,278 ms`) and VRAM delta matches or beats reference by `0–4 MiB`.
- *\*Cold File Prefill Attribution (`VERIFIED`): Cold runs intentionally omit the 1-token warmup, so Native pays first-touch lazy-mmap faulting of CPU `token_embd.weight` + first-use cuBLAS handle init (`~85 ms`) inside TTFT (`192 ms` vs `105 ms`), whereas Reference paid `~253 ms` more inside `load_ms` (`1,639 ms` vs `1,386 ms`). Total cold `load + TTFT` is **`1,579 ms` Native vs `1,744 ms` Reference** (`165 ms` faster end-to-end).*

---

## 7. G3.12 — Independence Verification & Resource Ownership (`VERIFIED`)

Raw JSON proof: [g312_independence_proof.json](g312_independence_proof.json).
- **Clean-Environment Staging Execution:** Copied ONLY `libargus_native_{core,runtime,engine}.so*`, `libggml*.so*`, `test_argus_g3_m6_generate`, and `test_argus_g3_m9_safety` (`23` files, **ZERO `libllama.so`, ZERO `llama-server`, ZERO `libargus_engine.so`**) into an isolated temporary directory (`LD_LIBRARY_PATH=$STAGE`):
  - `readelf -d` (`DT_NEEDED`), `ldd` full transitive closure, and `nm -D -u` across all 5 targets: **ZERO `libllama.so`**, **ZERO undefined `llama_*` symbols**.
  - `test_argus_g3_m6_generate` (end-to-end English + Turkish text generation): **15/15 PASS** in clean dir.
  - `test_argus_g3_m9_safety` (60-check C ABI cancellation/concurrency/lifecycle suite): **60/60 PASS** in clean dir (`mid-prefill cancel turnaround = 40.2 ms`, `5×` model load/unload & `10×` context create/destroy `0 MiB` VRAM leak).
  - Source audit: **`0` `llama_*` symbols** anywhere in `include/argus_engine.h`, `engine/include_internal/*.h`, or `engine/src/argus_*.cpp`.
- **GGML Provenance Disclosure (`VERIFIED`):** `libggml*.so` compute substrate libraries are currently built from the GGML tree inside `scratch/llama.cpp-v240/ggml`, strictly decoupled from `libllama` at compile, link, and runtime.
- **Resource Ownership (`VERIFIED`):**
  - Immutable weights: `NativeGgufModel` -> `ModelWeightStore` (`291/291` CPU mmap pointer-identical zero-copy; GPU `ngl=99` packed with exact `ggml_backend_buft_get_alloc_size` + alignment + `ResidencyController::reclaim_offloaded_file_pages()` reclaiming `941.5 / 329.2 / 372.8 MiB` host page-cache on `F16`/`Q4_0`/`Q4_K_M`).
  - Mutable context state: per-context non-singleton `ArgusBufferPool` (`NativeKvCache` transactional `acquire_batch`), zero per-token KV reallocation, zero full-cache copy on watermark rollback, explicit invalidation on unsafe overwrite-abort or interior KV hole.
  - File size hygiene: every native header and source file is strictly below the `1000`-line ceiling (largest: `argus_qwen2_runner.cpp` `929` LOC, `argus_gguf_loader.cpp` `780` LOC, `argus_tokenizer.cpp` `670` LOC, `argus_native_abi_lifecycle.cpp` `561` LOC, `argus_native_abi_exec.cpp` `399` LOC).

---

## 8. Remaining `llama.cpp` Dependency Map (`VERIFIED`)

| Component | ARGUS Native (`libargus_native_engine.so`) | Temporary Reference (`libargus_engine.so`) | Status |
|---|---|---|---|
| GGUF loading & metadata | **100% Native** (`NativeGgufModel`) | `llama_model_load_from_file` (6 + 8 syms) | **Native complete (G2/G3)** |
| Weight materialization & residency | **100% Native** (`NativeWeightModel` + `ModelWeightStore` + `ResidencyController`) | `llama_model` internals | **Native complete (G3)** |
| Byte-level BPE tokenizer & ChatML | **100% Native** (`ArgusTokenizer`) | `llama_vocab` (12 syms) | **Native complete for Qwen2 (G3)**; SPM/Gemma4 in G4 |
| Dense Qwen2 graph + KV + cancel + greedy | **100% Native** (`Qwen2Runner` + `NativeKvCache`) | `llama_context` / `llama_process` (23 syms) | **Native complete for Qwen2 dense (G3)** |
| Stochastic sampling (`temp/top_k/top_p/min_p/repeat`) | Explicit `ARGUS_STATUS_UNSUPPORTED` in G3 | `argus_sample_next` (already native C++ in `llama_ref_exec.cpp`, zero `llama_*`) | Reusable directly in G4 |
| MoE / Hybrid / SWA / DeltaNet / QSA / P3 (`Gemma-4`, `Qwen4-35B`) | Explicit `ARGUS_STATUS_UNSUPPORTED` in G3 | `llama_ref_*.cpp` (`36` unique `llama_*` syms across `engine/src/llama_ref_*.cpp`) | **Target: G4** |
| Subprocess daemon default (`--engine subprocess`) | Kept unchanged (default) | Managed `llama-server` | **Retire in G5 after G4 soak** |

---

## 9. G4 Migration Proposal (Not Started — Awaiting Approval)

1. **G4.1 — Shared Native Sampling & Multi-Architecture Registry:** Reuse our backend-independent stochastic sampler (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, deterministic PRNG) inside `libargus_native_engine.so`; introduce minimal `ArchRunner` dispatch interface (no framework bloat) for `qwen2`, `gemma4`, and `qwen4exp`.
2. **G4.2 — Native Gemma-4 (26B MoE + SWA + PLE) + Native P3 Layer-Major Engine:** Port ARGUS's own P3 double-buffered DMA arena (`ggml_layer_prefill.cpp` + `argus_admission.h`), SPM tokenizer path (`tokenizer.ggml.model == "llama"` / `"spm"`), SWA KV ring, and PLE host-table residency directly onto `libargus_native_runtime.so` without `libllama`, differential-verified against `Gemma-4-E4B` & `Gemma-4-26B` (`11.5 s` P3 `buf=2` baseline preserved!).
3. **G4.3 — Native Qwen4-35B-A3B (Hybrid DeltaNet + QSA + MoE):** Port DeltaNet recurrent state + QSA indexer + P3 `buf=1` onto `ArgusBufferPool` + `ResidencyController`, plus optional Walsh-Hadamard KV rotation for quantized `Q8_0`/`Q4_0` KV quality parity.
4. **G4.4 — Standalone `ggml` Submodule / Fetch Boundary & Worker-Process Isolation (`G4/G5`):** Decouple the `ggml` build tree from `scratch/llama.cpp-v240` and evaluate thin single-binary `argusd --engine-worker` crash isolation before retiring `libllama` in G5.

---

## 10. GO / NO-GO Decision & Platform Honesty (`VERIFIED` / `NOT TESTED`)

- **G3 Acceptance Gate:** **GO** — All 9 milestones (`M1`–`M9`) verified on live RTX 3050 Ti + CPU: `0.00e+00` bit-exact parity across `801/801` prefill stage tensors, `72/72` KV layers, `384/384` 128-token free-running & teacher-forced decode steps, `96/96` multi-turn tokens, `8/8` quant/KV/attention/backend matrix arms, `22/22` (`100%`) tokenizer parity, `60/60` C ABI safety checks, `8/8` ABBA benchmarks clearing `>= 95%` decode parity (`95.1%–100.1%`), and clean-environment zero-`libllama.so` execution.
- **`NOT TESTED` Platform Boundaries:** Multi-GPU (2+ discrete GPUs), Vulkan, ROCm/HIP, and Apple Metal remain `NOT TESTED` on live hardware in G3. Stochastic sampling, continuous batching (`n_seq_max > 1`), paged KV (`16/32/64`), and MoE/hybrid architectures (`Gemma-4`, `Qwen4-35B`) remain explicitly outside G3 scope (`ARGUS_STATUS_UNSUPPORTED`, zero silent fallback).
