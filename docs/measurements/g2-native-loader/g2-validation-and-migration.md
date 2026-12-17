# ARGUS G2 — Native Model Loading, Resource Ownership, Validation & G3 Plan

> **Branch:** `faz0/engine-pivot` (base `51fa0be`; `main` untouched at `3877de5`, no remote push)  
> **Hardware Under Test:** NVIDIA RTX 3050 Ti Laptop GPU (`4 GB` / `3792 MiB` VRAM, SM 8.6), `32 GB` system RAM, Linux x86_64  
> **Strategic Mandate:** GGUF stays; GGML (`libggml-base` / `libggml`) remains a swappable compute substrate; ARGUS owns model loading, tensor registry, resource admission, buffer ownership, residency policy, and public ABI; `llama.cpp` remains strictly a temporary reference oracle confined behind `engine/src/llama_ref_*.cpp` (zero new `llama.cpp` internal APIs added in G2).

---

## 1. G2 Atomic Commit Chain (`VERIFIED`)

| Sub-phase | Deliverable | Key Files | Commit |
|---|---|---|---|
| **G2.1–G2.2** | `libllama`-free `libargus_native_core.so` (`NativeGgufModel` loader, bounded pre-flight DoS guards, multi-shard consistency, lazy RAII `mmap`, deterministic partial-init cleanup) + standalone & sequential differential tests | `engine/CMakeLists.txt`, `engine/include_internal/argus_gguf_loader.h`, `engine/src/argus_gguf_loader.cpp`, `tests/cpp/test_argus_native_loader.cpp`, `tests/cpp/test_argus_loader_diff.cpp` | `0c1af4c` |
| **G2.3–G2.5** | Unified 11-bucket `ResourceBudgetBreakdown` (Rust control plane) + `ArgusResourceBudget` (native verifier), non-singleton `ModelWeightStore` + `ArgusBufferPool` (stream/event reuse, batch rollback), and `ResidencyController` (4 disjoint memory domains, `mincore`/`smaps_rollup`/pressure reclaim) | `argus_cache/csrc/argus_admission.h`, `engine/include_internal/argus_{buffer_pool,residency}.h`, `engine/src/argus_{buffer_pool,residency}.cpp`, `rust/crates/argus-core/src/planner/{mod,dense,moe}.rs`, `tests/cpp/test_argus_resource_ownership.cpp` | `24c3c40` |
| **G2.8** | `ContextThreadScope` fixing cross-thread `NativeContext: Send + !Sync` migration (config + PCI TLS binding on every eval/reset/rollback/free) + permanent live regressions (`RTLD_LOCAL` TLS, Gemma-4 `32K` SWA `cp.swa_full=false`, 4-thread migration, `CancelToken`/`Drop` race, logits generation) | `engine/src/llama_ref_{internal.h,lifecycle.cpp,exec.cpp}`, `rust/crates/argus-core/tests/native_engine_live.rs` | `5374020` |
| **G2.6** | `Qwen2.5-0.5B-Instruct` (`F16`/`Q4_0`/`Q4_K_M`) deterministic G3 golden oracle (`argus_diff_diag --g3-golden`, `412` tensors, `missing=[]`) + compact JSON manifest (`54 KB`, raw `.bin` stays in gitignored `scratch/`) + unlocked all `10` skipped KV-tier tests (`21/21 PASS`) | `tools/diff_diag/{argus_diff_diag.cpp,generate_g3_golden.py}`, `docs/measurements/g2-native-loader/qwen2.5-0.5b-g3-golden-manifest.json` | `6e962c8` |
| **G2.1/G2.9** | 64 KiB read-ahead buffered `pread` callback (`8.3×` faster native GGUF inspect), modular split of `argus_gguf_kv.cpp` (`780` + `218` LOC, all files well below `1000`-line ceiling), G2.9 loader/pool benchmark harness, and `--balanced-order` ABBA thermal balancing on G1 four-way harness | `engine/src/argus_gguf_{internal.h,kv.cpp,loader.cpp}`, `tools/bench/g2_loader_bench.cpp`, `benchmarks/{g2_native_loader_bench.py,g1_fourway_bench.py}` | `45eebed` |

---

## 2. G2.0 — Dependency & Ownership Audit (`VERIFIED`)

Static scan of `engine/src/` confirmed **zero new `llama_*` symbols** added in G2 (`53` `llama_*` API/type symbols remain strictly confined to `engine/src/llama_ref_*.cpp`; `0` in `engine/include_internal/` and `engine/src/argus_*.cpp`):

| Responsibility | Remaining `llama_*` Symbols (in `llama_ref_*.cpp`) | `ggml_*` Substrate Symbols | Parser / Replacement Ownership | Target Removal |
|---|---|---|---|---|
| **Backend Init & Logging (3)** | `llama_backend_init`, `llama_backend_free`, `llama_log_set` | `ggml_log_level` | Direct `ggml_backend_load_all()` + ARGUS logger | **G3 / G5** |
| **Model Loading (6)** | `llama_model`, `llama_model_params`, `llama_model_default_params`, `llama_model_tensor_buft_override`, `llama_model_load_from_file`, `llama_model_free` | `ggml_backend_buffer_type_t` | **Replaced for native path in G2** by `NativeGgufModel` + `ModelWeightStore` (`libggml-base` GGUF callback — no 3rd parser created); reference coexists as oracle | **G5** (retire ref) |
| **Metadata (8)** | `llama_model_meta_val_str`, `llama_model_size`, `llama_model_n_layer`, `llama_model_n_embd`, `llama_model_n_ctx_train`, `llama_model_n_expert_used`, `llama_model_is_hybrid`, `llama_model_is_recurrent` | — | **Replaced for native path in G2** by `NativeGgufModel::metadata()` & type-safe `kv_*()` | **G5** (retire ref) |
| **Tokenizer & Chat Template (12)** | `llama_vocab`, `llama_model_get_vocab`, `llama_vocab_{n_tokens,bos,eos,is_eog}`, `llama_tokenize`, `llama_token_to_piece`, `llama_detokenize`, `llama_model_chat_template`, `llama_chat_apply_template`, `llama_chat_message` | — | Standalone BPE/SPM tokenizer from GGUF `tokenizer.ggml.*` KV + native template renderer | **G3** |
| **Context Lifecycle (5)** | `llama_context`, `llama_context_params`, `llama_context_default_params`, `llama_init_from_model`, `llama_free` | — | Native context over `ArgusBufferPool` + `libggml` graph executor | **G3** (dense), **G4** (MoE/hybrid) |
| **Execution & Batching (11)** | `llama_batch_ext`, `llama_batch_ext_{init,free,clear,add_token,set_pos,set_output_logits}`, `llama_pos`, `llama_seq_id`, `llama_process`, `llama_get_logits_ith`, `llama_set_argus_exec_phase` | — | ARGUS-owned graph builder & `ggml_backend_sched` runner | **G3 / G4** |
| **Sampling (0)** | **None — 100% ARGUS-native since G1** (`argus_sample_next`) | — | Already independent | **Done (G1)** |
| **KV Management (5)** | `llama_memory_t`, `llama_get_memory`, `llama_memory_{clear,seq_rm,seq_pos_max}` | `ggml_type` | `ArgusBufferPool`-backed KV tensors (`KvCacheView`) | **G3 / G4** |
| **Cancellation & Invalidation (2)** | `llama_set_abort_callback`, `llama_argus_context_is_invalid` | — | Native `ggml_backend_sched` abort callback + context state guard | **G3 / G4** |
| **TLS Bridge / Telemetry (3)** | `llama_argus_swap_thread_config`, `llama_argus_set_thread_pci_bus_id`, `llama_argus_get_telemetry_raw` | — | Retires automatically when `libllama` is dropped | **G5** |
| **Device Selection (0 `llama_*`)** | None (`argus_backend.h` PCI/UUID dedup) | `ggml_backend_dev_{count,get,by_type,description,memory,buffer_type}`, `ggml_backend_dev_t` | Kept on `libggml` compute substrate | **Substrate** |

**Parser Non-Duplication Audit (`VERIFIED`):** ARGUS keeps strictly two complementary parsers and created **zero** third parser:
1. `rust/crates/argus-core/src/gguf_reader.rs` — fast header-only Rust scanner for pre-load CLI/planner layout inspection.
2. `libggml-base`'s `gguf_init_from_callback` — reused inside `engine/src/argus_gguf_loader.cpp` behind a 64 KiB read-ahead bounded callback + 24-byte DoS pre-flight + post-parse bounds/shard validator (closing `gguf.cpp`'s blind spots on `no_alloc` truncated payloads, zero dims, huge metadata DoS, `GGML_ABORT` on KV type mismatch, and multi-shard consistency).

---

## 3. G2.1–G2.5 Ownership Dependency Graph (`VERIFIED`)

```mermaid
flowchart TD
    subgraph ControlPlane["Rust Control Plane (Authoritative Policy Owner)"]
        GR["argus-core::gguf_reader\n(header-only pre-load scan)"]
        HW["argus-core::hw_discovery\n(PCI/UUID dedup, UMA vs Discrete)"]
        PL["argus-core::planner\n(PlacementPlan + 11-bucket ResourceBudgetBreakdown)"]
        GR --> PL
        HW --> PL
    end

    subgraph NativeCore["libargus_native_core.so (ZERO libllama.so — links ONLY libggml-base.so)"]
        GL["NativeGgufModel\n(argus_gguf_loader + argus_gguf_kv)\nBounded callback + multi-shard + lazy RAII mmap"]
        MWS["ModelWeightStore\n(Immutable shared: FileMapped, GPU/Host Weights)"]
        ABP["ArgusBufferPool (per-context, non-singleton)\n(Mutable KV/Recurrent, Pinned Staging, TempExec)\nSlot-local ggml_backend_event_t reuse + batch rollback"]
        RES["ResidencyController\n(4 disjoint domains: Lazy/Streaming/AnonRepacked/Mutable)\nmincore + smaps_rollup + madvise/fadvise reclaim"]
        ADM["argus_admission.h + argus_backend.h\n(Live pre-alloc / pre-exec verifier: VRAM/RAM/cgroup/PSI)"]
        GL --> MWS
        GL --> RES
        ADM --> ABP
        ADM --> MWS
    end

    subgraph RefOracle["libargus_engine.so (Temporary G1-G4 Coexistence)"]
        ABI["include/argus_engine.h (C99 ABI v1, 35 symbols)"]
        REF["llama_ref_{lifecycle,exec}.cpp\n(ContextThreadScope + temporary libllama oracle)"]
        ABI --> REF
    end

    PL -->|"Authoritative params (C ABI / CLI)"| ABI
    PL -->|"G3+ direct native plan"| ADM
```

### Key Ownership Contracts (`VERIFIED`)
- **Single authoritative policy (G2.3):** Rust `planner::plan_universal_placement()` owns static placement and emits all 11 budget buckets (`ResourceBudgetBreakdown`) with proportional dynamic OS reserve (`clamp(6% RAM, 256 MiB, 2048 MiB)`), separating discrete GPU vs Unified UMA. Native `argus_admission.h` (`ArgusResourceBudget` + `argus_evaluate_p3_admission`) acts strictly as the live pre-allocation / pre-execution safety verifier using live VRAM, `MemAvailable`, `mincore()`, cgroup v2, swap, and PSI — zero duplicated placement algorithms.
- **Immutable vs mutable isolation (G2.4):** `ModelWeightStore` holds shared read-only weights (`FileMappedImmutable`, `ModelWeightGpu`, `ModelWeightHost`). `ArgusBufferPool` is strictly per-context/owner (no global singleton) and rejects immutable classes, pools reusable `TempExecGpu`/`TempExecHost`/`PinnedHostStaging` slots with best-fit slack bounds, synchronizes GPU reuse strictly via per-slot `ggml_backend_event_t` (device-side `ggml_backend_event_wait` on stream handoff; slot-only `ggml_backend_event_synchronize` on host overwrite — zero global `cudaDeviceSynchronize`), and provides transactional `acquire_batch()` rollback on partial failure.
- **Disjoint physical residency (G2.5):** `ResidencyController` partitions tensors into non-overlapping domains (`DeviceOffloaded`, `FileBackedLazy`, `FileBackedStreaming`, `AnonRepacked`, `MutableRuntime`), verifying `sum(domains) == total_tensor_bytes` (zero double-counting), applying `MADV_RANDOM` to PLE tables and `MADV_SEQUENTIAL`/`MADV_NORMAL` to MoE streaming weights, and strictly confining `MADV_DONTNEED` + `POSIX_FADV_DONTNEED` to clean file-backed interior pages (never anonymous/repacked RAM).

---

## 4. G2.1 / G2.2 / G2.6 Correctness, Security & Differential Results (`VERIFIED`)

### 4.1 Adversarial GGUF Security Suite (`test_argus_native_loader`, **NO `libllama.so`**)
All **18** negative security tests + **2-shard** positive & partial-init rollback + **0 FD leak** checks **PASSED**:
- Truncated header (`<24 B`), invalid magic, unsupported version (`99`), `n_kv` DoS (`50M`), `n_tensors` DoS (`50M`), oversized string DoS (`512 MiB` header cap), non-power-of-two alignment (`48`), excessive alignment (`4 MiB`), zero dim, negative dim, `n_dims > 4`, `int64` dim overflow (`2^40 × 2^40`), invalid `Q4_0` block alignment (`ne[0]=30`), unsupported quant (`999`), **truncated tensor data out-of-bounds** (missed by `gguf_init_from_file(no_alloc=true)`), misaligned tensor offset, single-shard duplicate tensor, missing shard (`2 of 2`), inconsistent shard architecture, cross-shard duplicate tensor, inconsistent `split.tensors.count`, and deterministic FD/mmap cleanup (`fds_before == fds_after == 6`).

### 4.2 Sequential Differential Validation vs `libllama` + Raw GGUF (`test_argus_loader_diff`)

| Model | Arch | Shards | Tensors Checked | Total Tensor MiB | Exact Content Hashes Verified | Reference Check Mode | Status |
|---|---|---:|---:|---:|---:|---|---|
| `qwen2.5-0.5b-instruct-fp16.gguf` | `qwen2` | 1 | `291/291` | `1,202.09` | `21/21` sampled | Full `llama_model_load_from_file` + raw GGUF | **PASS** |
| `qwen2.5-0.5b-instruct-q4_0.gguf` | `qwen2` | 1 | `291/291` | `403.20` | **`291/291` (100%)** | Full `llama_model_load_from_file` + raw GGUF | **PASS** |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `qwen2` | 1 | `291/291` | `462.96` | **`291/291` (100%)** | Full `llama_model_load_from_file` + raw GGUF | **PASS** |
| `gemma-4-E4B-it-Q4_K_M.gguf` | `gemma4` | 1 | `720/720` | `4,731.51` | `21/21` sampled | Full `llama_model_load_from_file` + raw GGUF | **PASS** |
| `gemma-4-26B_q4_0-it.gguf` | `gemma4` | 1 | `658/658` | `13,755.40` | `21/21` sampled | `vocab_only` + raw GGUF (avoids 14 GiB double load) | **PASS** |
| `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | `qwen4exp` | 3 | `882/882` | `31,363.30` | `20/20` sampled (all 3 shards) | `vocab_only` + raw GGUF (avoids 32 GiB double load) | **PASS** |

### 4.3 G2.6 — `Qwen2.5-0.5B-Instruct` Provenance, 21/21 KV Tests & G3 Golden Manifest (`VERIFIED`)
- **Source Repo:** `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (official Qwen release), pinned Git revision **`9217f5db79a29953eb74d5343926648285ec7e67`** (stored locally in gitignored `scratch/models/qwen2.5-0.5b/`, never committed):
  - `qwen2.5-0.5b-instruct-fp16.gguf` (`1,266,426,656 B`): SHA256 `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc`
  - `qwen2.5-0.5b-instruct-q4_0.gguf` (`428,729,888 B`): SHA256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`
  - `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`491,399,968 B`): SHA256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`
- **All 10 previously skipped KV tests unlocked & verified (`tests/test_native_libargus.py`):** **21/21 PASSED, 0 SKIPPED, 0 FAILED** (`86.26s` live on RTX 3050 Ti — including `f16`/`q8_0`/`q4_0` × `k1`/`mirror`/`split` decode/crop/save/restore parity + `test_q4_0_kv_rotation_gpu_placement_and_p3_telemetry_fields`).
- **Deterministic G3 Golden Reference (`tools/diff_diag/generate_g3_golden.py` -> [qwen2.5-0.5b-g3-golden-manifest.json](qwen2.5-0.5b-g3-golden-manifest.json)):** Reproducibly captures all **`412`** tensors per variant with `missing_required_stages: []` across `F16`, `Q4_0`, and `Q4_K_M`: prompt token IDs, `inp_embd`, `attn_norm-*`, raw `Qcur/Kcur/Vcur`, post-RoPE `Qcur/Kcur`, attention out (`__fattn__`/`attn_out`), `ffn_inp` residual, `ffn_norm-*`, `ffn_out-*`, `l_out-*` residual, `result_norm`, `result_output`, full `logits_step0.bin`, full `state_post_prefill.bin` (KV state), and 16-step greedy decode sequence.

### 4.4 G2.8 — G1 Follow-Up Regressions & Thread-Migration Safety (`VERIFIED`)
- **Fixed real thread-migration defect (`5374020`):** `argus_eval_prefill`, `argus_eval_decode`, `argus_eval_batch`, `argus_context_reset`, `argus_kv_rollback`, `argus_context_get_telemetry`, and `argus_context_free` previously did not bind the context's `ArgusConfig` and `pci_bus_id` onto the calling thread's local + `libllama.so` TLS slots when a `NativeContext` moved (`Send`) to another thread. Fixed via zero-allocation RAII `ContextThreadScope` (properly scoped before `delete ctx` on free) with nested-scope PCI restoration.
- **Verified live on RTX 3050 Ti (`native_engine_live` 3/3 PASS + `test_argus_engine_abi` ALL PASS + `cargo test --workspace` 65/65 PASS):**
  - `RTLD_LOCAL` TLS propagation via Rust `libloading`: `argus_auto=true` + `kv_offload=false` activates `ARGUS KV tiers: cells [0, 1024)` + `S1` + `K1` inside `libllama.so` (`kv_total_cells > 0`).
  - Gemma-4 `32K Q8_0` SWA context creation succeeds cleanly on 4 GB VRAM (`cp.swa_full = false`).
  - 4-thread `NativeContext` migration (`T1` create & baseline -> `T2` TLS perturbation + migrated prefill/decode/telemetry + `T3` mid-prefill cancel + rollback + bit-exact recovery -> `T4` `Drop` teardown with `<64 MiB` VRAM delta).
  - `CancelToken` / `Drop` concurrent race (`8 × 2,000` hammering cancels during `Drop`), borrowed logits monotonic `generation`, repeated 2× load/unload, and callback teardown barrier.
- **Preserved guardrails:** `--engine subprocess` remains default; Qwen4 P3 remains opt-in (`ARGUS_AUTO` unchanged).

---

## 5. G2.7 — Future KV Layout Investigation (`16 / 32 / 64` Token Page Size) (`VERIFIED` Layout / `INFERRED` Paged Tradeoffs)

### 5.1 Physical Tensor Layout & Quantization Alignment Proof (`VERIFIED`)
From `llama-kv-cache.cpp:268-269`:
```cpp
ggml_tensor * k = ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream);
ggml_tensor * v = ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream);
```
- **Quantization runs along `ne[0] = n_embd_k_gqa = n_head_kv × head_dim`**, NOT along `ne[1] = kv_size` (`Q8_0` = `34 B / 32 elems`, `Q4_0` = `18 B / 32 elems`).
- Therefore, when `v_trans == false` (required by FlashAttention and ARGUS K1/S1), **`Q8_0`/`Q4_0` block size (`32`) constrains `head_dim % 32 == 0` and is physically orthogonal to token page size `P ∈ {16, 32, 64}`!**
- **Exception (`v_trans == true` non-FA fallback):** Transposing `V` places `kv_size` on `ne[0]`, forcing `P % 32 == 0` (`P=16` invalid for quantized transposed `V`).
- **Kernel & tier alignment:** ARGUS K1 (`ggml_decode_attention.cpp:34`) uses `block = 32` cells; GGML CUDA FlashAttention tiles KV in `32`/`64`-cell chunks (`n_kv` padded to `256`); ARGUS S1 mirror allocates in `256`-cell quanta (`256` divides evenly by `16`, `32`, and `64`).

### 5.2 Quantitative Geometry Matrix Across 4 Real Models (`VERIFIED` Exact Byte Math)

| Model (Full-Attn Layers) | KV Dtype | `P=16` (`K`/L · All-L Page · Avg Frag/Seq) | `P=32` (`K`/L · All-L Page · Avg Frag/Seq) | `P=64` (`K`/L · All-L Page · Avg Frag/Seq) |
|---|---|---|---|---|
| **Qwen2.5-0.5B** (`L=24, Hkv=2, d=64`) | `F16` | `4.0 KiB` · `192 KiB` · `90 KiB` | `8.0 KiB` · `384 KiB` · `186 KiB` | `16.0 KiB` · `768 KiB` · `378 KiB` |
| | `Q8_0` | `2.1 KiB` · `102 KiB` · `48 KiB` | `4.25 KiB` · `204 KiB` · `99 KiB` | `8.5 KiB` · `408 KiB` · `201 KiB` |
| | `Q4_0` | `1.1 KiB` · `54 KiB` · `25 KiB` | `2.25 KiB` · `108 KiB` · `52 KiB` | `4.5 KiB` · `216 KiB` · `106 KiB` |
| **Gemma-4-E4B** (`L=6, Hkv=2, d=512`) | `Q8_0` | `17.0 KiB` · `204 KiB` · `96 KiB` | `34.0 KiB` · `408 KiB` · `198 KiB` | `68.0 KiB` · `816 KiB` · `402 KiB` |
| **Gemma-4-26B** (`L=5, Hkv=8, d=512`) | `Q8_0` | `68.0 KiB` · `680 KiB` · `319 KiB` | `136.0 KiB` · `1.33 MiB` · `659 KiB` | `272.0 KiB` · `2.66 MiB` · `1.31 MiB` |
| **Qwen4-35B** (`L=10, Hkv=4, d=256`) | `Q8_0` | `17.0 KiB` · `340 KiB` · `159 KiB` | `34.0 KiB` · `680 KiB` · `329 KiB` | `68.0 KiB` · `1.33 MiB` · `669 KiB` |

- **Block table overhead (`4 B` per page index/seq):** `32K` ctx = `8 KiB` (`P=16`), `4 KiB` (`P=32`), `2 KiB` (`P=64`); `128K` ctx = `32 / 16 / 8 KiB` — negligible even on 4 GB VRAM.
- **PCIe H2D/D2H & GPU gather tradeoff (`INFERRED`):** Tiny `1.1–2.25 KiB` per-layer pages (`Qwen2.5-0.5B Q4_0` at `P=16/32`) under-utilize PCIe DMA burst size (`>= 4 KiB`), while `P=64` on wide-head `Gemma-4-26B` wastes `1.31–2.52 MiB` per active sequence and coarsens prefix-cache hit granularity to 64 tokens. No single fixed `P` is optimal across both narrow-head (`d=64`) and wide-head (`d=512`) architectures.
- **G3 Minimum Layout Decision (`VERIFIED` design boundary):** **Do NOT block G3 on paged KV or RadixAttention.** G3's vertical slice (`Qwen2.5-0.5B` dense) uses **contiguous per-layer `[n_embd_kv, n_ctx]` KV tensors owned by `ArgusBufferPool`** behind a minimal `KvCacheView` (`page_size = 0` for contiguous; `page_size ∈ {16, 32, 64}` parameterized for G4+ benchmarking once continuous batching and paged attention kernels exist).

---

## 6. G2.9 — Benchmarks & Regression Verification (`VERIFIED`)

Raw JSON outputs: [g29_loader_pool_bench.json](g29_loader_pool_bench.json), [g29_cold_vs_warm_loader.json](g29_cold_vs_warm_loader.json), [g29_fourway_gemma4_26b_balanced.json](g29_fourway_gemma4_26b_balanced.json), [g29_fourway_qwen4_35b_balanced.json](g29_fourway_qwen4_35b_balanced.json).

### 6.1 Like-for-Like Native Loader vs Reference Loader (`n=3` ABBA-Balanced Warm + True Cold-Disk `POSIX_FADV_DONTNEED`)

| Model | `native_inspect` (Warm Median) | `llama_vocab` (Warm Median)* | `native_mmap` (Warm · Cold `FADV_DONTNEED`) | `native_mmap` First Touch / Cleanup | `native_mmap` PSS / Cold Resident | `llama_full` (Warm, GPU/mmap)* |
|---|---:|---:|---:|---:|---:|---:|
| `qwen25_f16` (`1.20 GiB`) | **`22.97 ms`** | `161.98 ms` | `22.86 ms` · N/A | `11.4 µs` / `1.45 ms` | `198.5 MiB` / N/A | `597.43 ms` (`944 MiB` VRAM) |
| `qwen25_q4_0` (`403 MiB`) | **`22.20 ms`** | `163.74 ms` | `22.49 ms` · N/A | `8.4 µs` / `1.47 ms` | `198.4 MiB` / N/A | `325.28 ms` (`332 MiB` VRAM) |
| `qwen25_q4_k_m` (`463 MiB`) | **`22.67 ms`** | `170.52 ms` | `22.88 ms` · **`103.67 ms`** (cold `inspect=79.38 ms`) | `11.0 µs` / `1.48 ms` | `198.5 MiB` / **`5.3 MiB` (`1.1%`)** | `342.77 ms` (`374 MiB` VRAM) |
| `gemma4_e4b` (`4.73 GiB`) | **`53.61 ms`** | `448.89 ms` | `53.67 ms` · **`225.53 ms`** (cold `inspect=195.38 ms`) | `8.8 µs` / `3.14 ms` | `212.6 MiB` / **`7.9 MiB` (`0.17%`)** | `1,002.96 ms` (`1488 MiB` VRAM) |
| `gemma4_26b` (`13.76 GiB`) | **`53.94 ms`** | `456.62 ms` | `53.08 ms` · N/A | `7.8 µs` / `3.13 ms` | `212.6 MiB` / N/A | Skipped (`>6 GiB`) |
| `qwen4_35b` (`31.36 GiB`, 3 shards) | **`39.77 ms`** | `299.43 ms` | `40.14 ms` · N/A | `9.0 µs` / `3.42 ms` | `212.3 MiB` / N/A | `468.69 ms` (`ngl=0` mmap) |

*\*Attribution note (`VERIFIED`): `native_inspect` / `native_mmap` validate GGUF headers, build the full tensor registry, and lazily `mmap` shards (`0` tensor copies, `<8 MiB` read on cold open of a `4.73 GiB` file). `llama_vocab` additionally initializes CUDA backends and constructs BPE/SPM tokenizer trie tables, and `llama_full` uploads `ngl` weight layers to VRAM. These differences are explicitly separated and NOT presented as a like-for-like GPU-load speedup.*

### 6.2 `ArgusBufferPool` Repeated Lifecycle Benchmark (`25` Cycles × `20` Steps, Live RTX 3050 Ti)
- **Throughput:** `1,500` total buffer requests (CPU host + `8 MiB` CUDA GPU + `4 MiB` pinned host) completed in **`50.68 ms`** (`33.8 µs/op`).
- **Pooling efficiency:** `75` backing allocations (`3`/cycle), `1,425` pool hits (**`95.0%` reuse ratio**), `0.0` active internal fragmentation, `1,000` slot-local CUDA events recorded (zero global device sync), `peak_pool = 13.0 MiB`, `pinned = 4.0 MiB`.
- **Leak check:** **`vram_leak_mib = 0.0 MiB`**, `rss_delta_mib = +0.2 MiB`.

### 6.3 Balanced-Order (`ABBA`) G1 Four-Way Regression Check (`Gemma-4-26B` & `Qwen4-35B`)

| Model / Config (`n=3` ABBA Balanced) | Metric (Median) | A: `subprocess` | B: `libllama` | C: `c_abi` | D: `rust_abi` |
|---|---|---:|---:|---:|---:|
| **Gemma-4-26B** (`32K Q8_0`, `ncmoe=30`, P3 `buf=2`, `1657`p+`64`d) | Greedy Hash (`12/12`) | `c71a8278c1b82763` | `c71a8278c1b82763` | `c71a8278c1b82763` | `c71a8278c1b82763` |
| | Prefill (`ms` / `t/s`) | `11,961` (`138.5`) | `8,143` (`203.5`) | `7,850` (`211.1`) | **`7,188–8,381`** (`205.9` med, `230.5` max) |
| | Peak VRAM / RSS (`MiB`) | `2,390.0` / `14,364.5` | `2,387.5` / `14,330.4` | `2,387.5` / `14,330.4` | **`2,387.5`** / **`14,330.5`** |
| **Qwen4-35B-A3B** (`16K Q8_0`, `ncmoe=40`, P3 `buf=1`, `1654`p+`64`d) | Greedy Hash (`12/12`) | `6e5be52076566995` | `6e5be52076566995` | `6e5be52076566995` | `6e5be52076566995` |
| | Prefill (`ms` / `t/s`) | `14,876` (`111.2`) | `9,925` (`166.7`) | `10,215` (`161.9`) | **`9,897`** (**`167.1 t/s`**) |
| | Peak VRAM / RSS (`MiB`) | `3,184.0` / `18,807.4` | `3,183.5` / `18,688.4` | `3,183.5` / `18,716.6` | **`3,183.5`** / **`18,737.8`** |

> **Honest Environmental Note (`VERIFIED`):** During this G2.9 balanced four-way sweep, active user desktop applications (`Chrome`, `ChatGPT`, `Vesktop`, `Antigravity`, `QtWebEngine`) occupied `~10.0 GiB` anonymous RAM with host swap `96%` full (`4,437–4,517 / 4,607 MiB` used). Consequently, host-MoE decode throughput dropped across **all four arms identically** (including stock `subprocess` and `libllama`: `2.1–9.1 t/s` Gemma-4-26B vs `18.2–20.8 t/s` on a clean-swap pre-run 10 minutes earlier; `3.8–19.2 t/s` Qwen4-35B, with `c_abi` hitting `19.19 t/s` before swap pressure peaked). Prefill, VRAM (`0.0 MiB` delta), FFI latency (`420–855 ns`), and `24/24` greedy hashes match G1 with **zero regression** from G2's `ContextThreadScope` or native core additions.

---

## 7. Crash Isolation Analysis: In-Process vs Worker-Process (`INFERRED` — Analysis Only, Zero IPC Added)

- **Direct In-Process (`--engine inprocess`):** Lowest latency (`~0.4–0.8 µs` FFI, `0` IPC serialization, `-34 to -101 MiB` RSS vs `llama-server`), C++ exception firewall prevents unwind crashes, **but** CUDA/GGML SIGSEGV or SIGABRT terminates `argusd`.
- **Subprocess (`--engine subprocess`, current default):** Full OS address-space fault isolation via `llama-server` with supervisor restart/backoff, at the cost of HTTP/JSON overhead and slower cancel turnaround (`llama-server` waits for in-flight decode).
- **Recommended Future Option (G4/G5, NOT built in G2):** Once `libargus_engine` gains native execution (G3/G4), if server-side crash isolation is required without `llama-server`, spawn a thin single-binary `argusd --engine-worker` child process communicating over a minimal Unix-domain socket (control/token frames, no JSON on hot path) rather than introducing a generic RPC/plugin framework. Keep `--engine subprocess` as default until G3/G4 soak tests pass.

---

## 8. G2.10 — Acceptance Criteria & Linker Independence Proof (`VERIFIED`)

### Build Graph & Dynamic Dependency Proof
```text
libargus_native_core.so (DT_NEEDED):
  libggml-base.so.1, libstdc++.so.6, libm.so.6, libgcc_s.so.1, libc.so.6
  -> ZERO libllama.so, ZERO libggml-cuda.so

test_argus_native_loader (ldd full transitive runtime closure):
  linux-vdso.so.1, libargus_native_core.so.1, libggml-base.so.1,
  libstdc++.so.6, libm.so.6, libgcc_s.so.1, libc.so.6, libgomp.so.1, ld-linux-x86-64.so.2
  -> ZERO libllama.so anywhere in runtime dependency closure

test_argus_resource_ownership (DT_NEEDED):
  libargus_native_core.so.1, libggml.so.1, libggml-base.so.1, libstdc++.so.6, libm.so.6, libgcc_s.so.1, libc.so.6
  -> ZERO libllama.so
```

### 10/10 Acceptance Gate Verification
1. **Native Loader builds without `libllama`:** `VERIFIED` (`readelf -d` + `ldd` above).
2. **GGUF model & tensor registry open independently:** `VERIFIED` across 6 models (single-file + 3-shard `31.3 GiB` Qwen4).
3. **Differential parity vs reference loader:** `VERIFIED` (`3,133` tensors checked, `665` exact content hashes matched `100%`).
4. **Explicit deterministic resource ownership:** `VERIFIED` (`ModelWeightStore` + non-singleton `ArgusBufferPool`, `0.0 MiB` VRAM leak, `0` FD leaks).
5. **Partial allocation failure cleanup safe:** `VERIFIED` (`acquire_batch` rollback + partial multi-shard `NativeGgufModel::open` rollback).
6. **Public C ABI v1 backward compatible:** `VERIFIED` (strictly `35` `argus_*` symbols, `65/65` Rust workspace tests, `test_argus_engine_abi` PASS).
7. **G1 correctness & performance preserved:** `VERIFIED` (`24/24` balanced 4-way greedy hash parity, exact VRAM parity, zero prefill/FFI regression).
8. **All applicable KV tests pass:** `VERIFIED` (**21/21 PASS, 0 SKIPPED** in `tests/test_native_libargus.py`).
9. **Native graph model & tensor access ready:** `VERIFIED` (`NativeGgufModel`, `ModelWeightStore`, `ArgusBufferPool`, `ResidencyController`, and `412`-tensor `Qwen2.5-0.5B` G3 golden manifest).
10. **Zero new `llama.cpp` internal dependencies:** `VERIFIED` (`0` new `llama_*` symbols or patch hunks added in G2).

---

## 9. G3 Minimal Native Execution Plan (Ready for Approval — Not Started)

**G3 Goal:** First end-to-end **zero-`libllama`** native inference vertical slice running `Qwen2.5-0.5B-Instruct` (`F16 -> Q4_0 -> Q4_K_M`) over `libargus_native_core.so` + `libggml`, validated tensor-by-tensor against our G2.6 `412`-tensor golden manifest!

1. **G3.1 — Standalone Native Tokenizer (`engine/src/argus_tokenizer.*`):**
   - Load `tokenizer.ggml.{tokens,merges,token_type,bos_token_id,eos_token_id}` directly from `NativeGgufModel::kv_*` (byte-level BPE for Qwen2 + SPM path), verified 100% token-ID identical against `libllama` on `Qwen2.5-0.5B`.
2. **G3.2 — Native Weight Materializer (`engine/src/argus_weight_loader.*`):**
   - Bind `NativeGgufModel` tensors onto `ggml_tensor` headers backed by `ModelWeightStore` (`ggml_backend_dev_buffer_from_host_ptr` for CPU mmap or `ggml_backend_tensor_set` into `ModelWeightGpu` for offloaded layers) with `ResidencyController` page reclaim.
3. **G3.3 — Minimal Contiguous Native KV Cache (`engine/src/argus_kv_cache.*`):**
   - Allocate per-layer `[n_embd_kv, n_ctx]` `K`/`V` tensors (`F16`/`Q8_0`/`Q4_0`) directly inside per-context `ArgusBufferPool` (`ContextMutableGpu` / `ContextMutableHost`), supporting `clear`, `seq_rm` rollback, and `pos_max` behind a `KvCacheView` ready for G4+ configurable `16/32/64` paging.
4. **G3.4 — Native `Qwen2` Dense Graph Runner (`engine/src/argus_graph_qwen2.*`):**
   - Build and execute the 24-layer `Qwen2` graph (`inp_embd` -> `RMSNorm` -> `Q/K/V` + bias -> `RoPE` -> `ggml_flash_attn_ext` / `mul_mat` -> `Wo` + residual -> `RMSNorm` -> `SwiGLU FFN` + residual -> `output_norm` -> `lm_head`) over `ggml_backend_sched` + `ArgusBufferPool`, with native abort callback & state rollback.
   - Differential-validate every single stage (`inp_embd`, `attn_norm`, `Q/K/V`, `RoPE`, `attn_out`, `ffn_inp`, `ffn_out`, `l_out`, `result_norm`, `logits`, `KV state`, and 16-step greedy tokens) against [qwen2.5-0.5b-g3-golden-manifest.json](qwen2.5-0.5b-g3-golden-manifest.json) across `F16 -> Q4_0 -> Q4_K_M`.
5. **G3.5 — Native Backend Wiring Behind `include/argus_engine.h`:**
   - Expose an internal `argus_native_backend` implementing `include/argus_engine.h` without `libllama`, selectable alongside `llama_ref_engine`, with a **zero-`libllama` build target** proving end-to-end native prefill + decode + sampling + cancellation!

### Platform Honesty Statement (`NOT TESTED`)
- Multi-GPU (2+ discrete GPUs), Vulkan, ROCm/HIP, and Apple Metal remain `NOT TESTED` on live hardware in G2.
- Qwen4 tight-RAM & long multi-turn P3 soak tests remain pending (`ARGUS_AUTO` default unchanged).
