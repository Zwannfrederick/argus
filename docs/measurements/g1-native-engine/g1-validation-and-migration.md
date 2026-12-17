# ARGUS G1 — Native Engine Interface Validation, Dependency Map & G2 Migration Plan

> **Branch:** `faz0/engine-pivot` (`main` untouched at `3877de5`, no remote push)  
> **Hardware Under Test:** NVIDIA RTX 3050 Ti Laptop GPU (`4 GB` / `3792 MiB` VRAM, SM 8.6), `32 GB` system RAM, Linux x86_64  
> **Strategic Mandate:** `ARGUS` owns public API, execution lifecycle, memory management, scheduling, model loading, and graph execution; `llama.cpp` is strictly a temporary reference implementation behind `engine/src/llama_ref_*.cpp` (to be removed from production builds by G5). GGUF stays; GGML remains a swappable compute substrate.

---

## 1. G1 Deliverables & Atomic Commits (`VERIFIED`)

| Sub-phase | Deliverable | Files / Artifacts | Commit |
|---|---|---|---|
| **G1.1** | Pure C99/C++17 backend-independent public ABI (`v1`, `struct_size` + `abi_version` on all 11 POD structs, opaque handles, explicit memory/logits/thread/error/cancel/invalidation contracts) | `include/argus_engine.h` (`491` LOC, **0** `llama_*`/`ggml_*` symbols) | `fb8efd2` |
| **G1.2** | Private `llama_ref_engine` adapter (`libargus_engine.so`, `-fvisibility=hidden`, strictly **35** exported `argus_*` C symbols, C++ exception firewall, zero-alloc `llama_batch_ext` decode, lock-free cancel + mutex teardown barrier, template-marker fallback for Gemma-4/ChatML/Llama-3) | `engine/CMakeLists.txt`, `engine/src/llama_ref_{internal.h,lifecycle.cpp,exec.cpp}`, `argus_cache/csrc/argus_backend.h`, `tests/cpp/test_argus_engine_abi.cpp` | `fb8efd2`, `bea82de` |
| **G1.2 fix** | Cross-DSO `RTLD_LOCAL` TLS bridge + SWA KV fix (`cp.swa_full = false`): caught directly via G1.5 4-way VRAM parity testing (eliminated `+396 MiB` VRAM & missing K1 activation under `libloading` `RTLD_LOCAL` and `3.4 GiB` SWA KV waste on 32K Gemma-4-26B) | `integrations/llama.cpp/argus.patch`, `engine/src/llama_ref_{lifecycle,exec}.cpp` | `bea82de`, `22422b5` |
| **G1.3** | Safe Rust RAII bindings (`NativeEngine` / `NativeModel` `Send + Sync`; `NativeContext` `Send + !Sync`; compile-time borrowed `LogitsView<'ctx>`; UAF-proof `CancelToken`; `StreamTextFilter` UTF-8 + stop sequences) | `rust/crates/argus-core/src/engine/{ffi.rs,types.rs,mod.rs}`, `rust/crates/argus-core/tests/native_engine_live.rs` | `20fd957` |
| **G1.4** | In-process execution (`--engine subprocess\|inprocess`, default `subprocess` preserved) in `argusd` & `argus-cli`; `CancelOnDropStream` binds HTTP/SSE client disconnect + `/api/chat/stop` to native `argus_context_cancel()` with DMA drain, rollback, and automatic context recreation if invalidated | `rust/crates/argusd/src/{inprocess.rs,inprocess_http.rs,api_ops.rs,api.rs,main.rs,openai.rs,chat_proxy.rs}`, `rust/crates/argus-cli/src/{cli.rs,main.rs,chat.rs}`, `rust/crates/argusd/tests/inprocess_integration.rs` | `697c4fc` |
| **G1.7** | Repository-native differential diagnostic & benchmark harnesses (zero personal paths, zero model/dump commits) | `tools/diff_diag/{argus_diff_diag.cpp,compare_dumps.py}`, `tools/bench/g1_fourway_native.cpp`, `rust/crates/argus-core/examples/g1_fourway_rust.rs`, `benchmarks/{p3_paired_bench.py,g1_fourway_bench.py}` | `7db34d9`, `22422b5` |
| **G1.9** | Cross-engine matrix updated to un-fix `32-token` paged KV (`16/32/64` configurable, layout & benchmark gated) | `docs/plans/cross-engine-research-matrix.md` | `fb8efd2` |

> **Crash-Isolation Caveat (`VERIFIED` design constraint):** In `--engine inprocess` mode, `libargus_engine.so` executes inside `argusd`'s process address space. Every C ABI entry point is wrapped in a `try/catch(...)` exception firewall preventing C++ unwind crashes, **but** C++ guards cannot isolate native CUDA driver or GGML segfaults/SIGABRTs. `--engine subprocess` (`llama-server`) therefore remains the default until parity and soak gates complete.

---

## 2. G1.5 — 4-Way Performance Validation (`VERIFIED`)

All benchmarks ran in **Release** (`-O3 -DNDEBUG`, `enable_timing=false`, `ARGUS_DECODE_PROFILE=0`, `n = 3` paired repeats per model) across four transports with identical model, prompt, context, KV dtype (`q8_0`), offload, threads (`-t 4 -tb 8`), and greedy sampling (`temp=0, top_k=1`):
- **A (`subprocess`)**: Managed `llama-server` HTTP/SSE
- **B (`libllama`)**: Direct C++ `libllama` reference call
- **C (`c_abi`)**: `libargus_engine` C ABI from C++
- **D (`rust_abi`)**: Release Rust bindings (`argus_core::engine`) over `libargus_engine`

Raw JSON data: [fourway_gemma4_e4b_release.json](fourway_gemma4_e4b_release.json), [fourway_gemma4_e4b_instrumented.json](fourway_gemma4_e4b_instrumented.json), [fourway_gemma4_26b_release.json](fourway_gemma4_26b_release.json), [fourway_qwen4_35b_release.json](fourway_qwen4_35b_release.json).

### 2.1 Gemma-4-E4B Dense (`ngl=20`, `4K Q8_0`, `857` prompt tok, `64` decode tok, `n=3`)

| Metric (Median `[min..max]`) | A: `subprocess` | B: `libllama` | C: `c_abi` | D: `rust_abi` |
|---|---:|---:|---:|---:|
| **Greedy Output Hash (12/12)** | `ed7c51830a5b1654` | `ed7c51830a5b1654` | `ed7c51830a5b1654` | `ed7c51830a5b1654` |
| **Model Load (ms)** | `6,934.4` `[6830..8222]` | `6,084.3` `[5571..6104]` | **`5,837.9`** `[5697..5875]` | `5,977.7` `[5503..6015]` |
| **Ctx Create / Destroy (ms)** | N/A (process) | `93.8` / `13.4` | `94.7` / `13.2` | `95.0` / `13.3` |
| **Prefill (ms / tok/s)** | `2,022.5` (`423.7 t/s`) | `1,639.0` (`522.9 t/s`) | `1,700.2` (`504.1 t/s`) | `1,701.2` (`503.8 t/s`) |
| **TTFT (ms)** | `2,025.3` | `1,646.6` | `1,707.2` | `1,708.5` |
| **Decode Cool `r1` / Hot `r3` (tok/s)** | `13.70` / `9.78` | `13.14` / `9.82` | **`13.44`** / `9.74` | **`13.29`** / `9.64` |
| **E2E Cool `r1` (ms)** | `6,624.4` | `6,456.3` | **`6,350.2`** | **`6,351.6`** |
| **Pure FFI `logits_view` (ns/call)** | N/A (HTTP JSON) | `577.8` | `662.9` (`+85 ns`) | `645.2` (`+67 ns`) |
| **Peak RSS / VRAM (MiB)** | `5,301.3` / `1,758.0` | `5,287.0` / `1,761.5` | `5,287.2` / `1,761.5` | **`5,287.1`** / **`1,761.5`** |
| **Steady-State Decode Heap Δ (62 tok)** | N/A | `12,192 B` | `12,192 B` (`+0 B` extra) | N/A |
| **Extra Tensor Copies** | JSON + SSE UTF-8 | `0` | `0` | `0` (`LogitsView<'ctx>`) |
| **Mid-Prefill Cancel Latency (ms)** | HTTP close (waits) | N/A | **`21.55 ms`** | **`43.53 ms`** |

### 2.2 Gemma-4-26B MoE (`32K Q8_0`, `ngl=99`, `ncmoe=30`, P3 `buf=2`, `~1,656` prompt tok, `64` decode tok, `n=3`)

| Metric (Median `[min..max]`) | A: `subprocess` | B: `libllama` | C: `c_abi` | D: `rust_abi` |
|---|---:|---:|---:|---:|
| **Greedy Output Hash (12/12)** | `c71a8278c1b82763` | `c71a8278c1b82763` | `c71a8278c1b82763` | `c71a8278c1b82763` |
| **Model Load (ms)** | `5,960.7` `[4016..6226]` | `4,136.2` `[3954..4952]` | `4,129.0` `[3855..4152]` | **`4,058.4`** `[3894..6939]` |
| **Ctx Create / Destroy (ms)** | N/A | `125.0` / `25.2` | `128.5` / `28.2` | `130.1` / `26.0` |
| **Prefill (ms / tok/s)** | `6,724.3` (`246.4 t/s`) | `6,323.7` (`262.0 t/s`) | `6,633.5` (`249.8 t/s`) | **`5,847.1`** (`283.4 t/s`) |
| **TTFT (ms)** | `6,727.8` | `6,328.0` | `6,638.1` | **`5,851.6`** |
| **Decode (tok/s)** | `17.28` `[14.1..18.1]` | `15.61` `[14.5..16.3]` | `15.71` `[13.7..16.4]` | `14.57` `[14.5..17.0]` |
| **E2E (ms)** | `10,851.1` | `10,441.9` | `10,753.2` | **`10,202.6`** (`min 9,211.6`) |
| **Pure FFI `logits_view` (ns/call)** | N/A | `394.2` | `420.8` (`+26.6 ns`) | **`422.1`** (`+27.9 ns`) |
| **Peak RSS / VRAM (MiB)** | `14,364.3` / `2,390.0` | `14,330.9` / `2,387.5` | `14,331.4` / `2,387.5` | **`14,330.5`** / **`2,387.5`** |
| **Mid-Prefill P3 `buf=2` Cancel (ms)** | N/A | N/A | **`267.97 ms`** | **`237.87 ms`** |

### 2.3 Qwen4-35B-A3B Hybrid DeltaNet/QSA/PLE (`16K Q8_0`, `ngl=99`, `ncmoe=40`, P3 `buf=1`, `~1,654` prompt tok, `64` decode tok, `n=3`)

| Metric (Median `[min..max]`) | A: `subprocess` (`r1` cold*) | B: `libllama` | C: `c_abi` | D: `rust_abi` |
|---|---:|---:|---:|---:|
| **Greedy Output Hash (12/12)** | `6e5be52076566995` | `6e5be52076566995` | `6e5be52076566995` | `6e5be52076566995` |
| **Model Load (ms)** | `12,509.5` (`r2/r3: 9.5–12.5s`) | **`4,042.3`** `[3842..11004]` | `4,214.2` `[4133..4337]` | `5,497.9` `[4023..6180]` |
| **Ctx Create / Destroy (ms)** | N/A | `1,631.8` / `16.2` | `1,578.5` / `15.8` | `1,600.5` / `17.0` |
| **Prefill (ms / tok/s)** | `11,042.5` (`149.8 t/s`) | **`9,822.9`** (`168.4 t/s`) | `10,095.6` (`163.8 t/s`) | `10,296.4` (`160.6 t/s`) |
| **TTFT (ms)** | `11,046.7` | **`9,827.3`** | `10,100.8` | `10,300.8` |
| **Decode (tok/s)** | `17.64` `[10.8..17.7]` | `16.92` `[15.8..18.7]` | `18.33` `[18.0..18.4]` | **`18.46`** `[18.4..20.36]` |
| **E2E (ms)** | `14,617.6` | `13,549.9` | `13,537.9` | **`13,395.1`** (`min 13,195.4`) |
| **Pure FFI `logits_view` (ns/call)** | N/A | `398.7` | `492.0` (`+93 ns`) | `705.3` (`min 411.6 ns`) |
| **Peak RSS / VRAM (MiB)** | `18,841.3` / `3,184.0` | `18,737.2` / `3,183.5` | `18,748.6` / `3,183.5` | **`18,740.1`** / **`3,183.5`** |
| **Mid-Prefill Cancel + DeltaNet Rollback** | N/A | N/A | **`99.95 ms`** | **`99.90 ms`** |

*\*Note: `r1 subprocess` was the very first load of Qwen4 after Gemma-4-26B, incurring cold NVMe page-cache load (`79.8 s` load, `27.4 s` prefill, `10.82 t/s` decode); `r2/r3` warm runs are directly comparable across all 4 arms (`10.78–11.04 s` subprocess vs `9.70–10.32 s` native/Rust).*

### 2.4 Isolated GPU → Host Logits Transfer vs FFI Overhead & Release vs Instrumented Separation (`VERIFIED`)

Measured on Gemma-4-E4B (`262,144` vocab = `1.0 MiB` FP32 logits per decode step):

| Cost Component | Measurement Method | Measured Value | Relative Share |
|---|---|---:|---|
| **Pure C ABI / Rust FFI borrow (`LogitsView<'ctx>`)** | 10,000 calls (`enable_timing=false`) | **`0.00042–0.00066 ms`** (`420–663 ns`) | `< 0.001%` of 73 ms token |
| **CUDA `logits_d2h_hw_ms` (1.0 MiB PCIe D2H)** | Separate `ARGUS_DECODE_PROFILE=2` HW event | **`0.326 ms/tok`** (`326,000 ns`) | **`~500×` larger than FFI** |
| **CUDA `lm_head_hw_ms` (vocab projection)** | Separate `ARGUS_DECODE_PROFILE=2` HW event | **`2.036 ms/tok`** | `2.8%` of token |
| **Host `d2h_sync_ms` (CPU wait on GPU stream)** | Separate `ARGUS_DECODE_PROFILE=2` | **`7.189 ms/tok`** | `9.7%` of token |
| **Combined `compute_logits=true` vs `false` delta** | Paired 32-token `--measure-d2h` toggle | **`8.69–12.71 ms/tok`** (matches `2.04 + 0.33 + 7.19 = 9.56 ms`) | Eliminated automatically on non-output prefill tokens |
| **Debug instrumentation (`enable_timing=true`)** | Release vs Instrumented paired pass | `+18.7 ns` C ABI / `+84 ns` Rust on `logits_view`; `decode_tps` `13.60 / 13.50` vs `13.44 / 13.29` (within noise) | Separated from Release runs |

### 2.5 Root-Cause of G0 ~6% Decode Baseline Delta & Qwen4 `35.62s` `r3` Outlier (`VERIFIED`)

1. **~6% Warm Decode Baseline Delta (G0 `19.76` vs `20.50` Gemma-4; `18.52` vs `19.37` Qwen4):**
   - **Proved NOT a G0 or G1 hot-path regression (`VERIFIED`).**
   - In G0 logs, initial cool trials matched or beat pre-G0 (`qwen4_g0_cold_r1 = 21.10 tok/s`, `qwen4_g0_warm_r2 = 19.69 tok/s` vs `19.37` pre-G0; `gemma4_g0_warm_r1 = 20.82`, `gemma4_g0_off_warm_r1 = 20.97` vs `20.50`). As laptop chassis temp climbed (`39°C -> 57°C` Gemma-4, `56.9°C -> 69.6°C` Qwen4), CPU PL1 power throttling reduced sustained host-MoE decode speed.
   - Independently reproduced in G1.5 Gemma-4-E4B: cool `r1` ran `13.70 / 13.14 / 13.44 / 13.29 t/s`; once chassis crossed `57°C` in `r3`, **all four arms** (`subprocess`, `libllama`, `c_abi`, `rust_abi`) dropped identically in lockstep to `9.78 / 9.82 / 9.74 / 9.64 t/s`. On Qwen4-35B-A3B `rust_abi`, single-run warm decode reached **`20.36 tok/s`**.
2. **Qwen4 `r3` `35.62s` Outlier (G1.8):**
   - **Root cause proved via kernel `/proc` + P3 logs (`VERIFIED`):** Between `qwen4_g0_warm_r2_B` (`21.61 s`) and `r3_B` (`35.62 s`), `ram_avail_before` dropped by **`2.12 GiB`** (`27,257 -> 25,137 MiB`) right after `r3_A` swapped in `532.6 MiB`. That triggered `10%` host-MoE page-cache eviction (`residency=90%`, `majflt=287`, `io_read=1,000.9 MiB`, `swap_delta=+445.9 MiB`), adding **`+5.60 s`** to P3 DMA wait (`6,266 -> 11,870 ms`), **`+3.51 s`** to P3 compute (`14,844 -> 18,368 ms`), and **`+5.05 s`** to the 4-token non-P3 tail (`30.57 s -> 35.62 s`), while decode recovered across turns (`8.24 -> 10.66 -> 17.70 -> 19.29 tok/s`).
   - **Policy decision (`G1.8`):** Qwen4 P3 remains opt-in (`ARGUS_AUTO` default unchanged) until tight-RAM and long multi-turn stress tests complete.

---

## 3. G1.6 — Correctness, Stability & Skipped Live-Model Test Audit (`VERIFIED`)

| Test Suite | Result | Verified Scope |
|---|---|---|
| Pure C99 header lint (`gcc -std=c99 -pedantic -Werror`) | **PASS** | `include/argus_engine.h` compiles with zero `llama`/`ggml` headers |
| C++ ABI Suite (`tests/cpp/test_argus_engine_abi.cpp`, linked ONLY `-Iinclude -largus_engine`) | **ALL PASS** (E4B & 26B MoE) | ABI version/`struct_size` mismatch, NULL/invalid/wrong-type handles, partial init failure, 2× load/unload, tokenizer + Gemma-4 chat template, borrowed logits, greedy+seeded stochastic sampling, 3× reset, mid-prefill cancel + callback teardown barrier + bit-exact reuse, concurrent 2-thread independent contexts |
| Rust Workspace (`cargo test --workspace`) | **64/64 PASS** | All 11 POD `size_of` C ABI parity tests, `Send`/`!Sync` compile-time trait checks, `StreamTextFilter` UTF-8 + stop sequences, `argus-core`, `argusd` (`daemon`, `hardening`, `openai_gateway`, `inprocess`), `argus-cli` |
| Live Rust FFI (`native_engine_live`) | **PASS** (Gemma-4-E4B) | `NativeEngine`, `NativeModel`, `NativeContext`, `LogitsView<'ctx>`, `CancelToken` mid-prefill abort + rollback + drop-after-cancel UAF guard, 2-thread concurrent contexts |
| Live HTTP/SSE In-Process (`inprocess_integration`) | **PASS** (Gemma-4-E4B) | Zero `llama-server` spawned, `/health`, `/api/status`, `/v1/models`, `/v1/chat/completions` JSON vs SSE byte-for-byte parity + `include_usage`, `/v1/completions` stop sequences, HTTP disconnect mid-prefill cancel + `/api/chat/stop` + bit-exact post-cancel recovery |
| CLI In-Process (`argus chat --engine inprocess --model ...`) | **PASS** (Gemma-4-E4B) | Zero-flag universal planner -> `libargus_engine` direct execution (`0.14s`, exact `OK-ARGUS`) |
| G0.2 Abort/Rollback (`test_argus_p3_abort_rollback`) | **PASS** (Gemma-4-26B P3 `buf=2`, Tests 1–3; Test 4 is hybrid-recurrent only) | `max_logit_diff=0`, `state_diff_bytes=0 / 124.7 MiB`, `gen_exact=1` across Turn-1, Multi-turn (`pos=640`), Final-layer aborts |
| G0.3 Context Ownership (`test_argus_context_ownership`) | **ALL PASS** (Gemma-4-26B P3 `buf=2`) | Sibling isolation (`diff=0`), concurrent 2-thread P3 (`diff=0`), 4× teardown `0.0 MiB` VRAM leak |
| G0.4 Admission (`test_argus_admission`) & G0.5 Discovery (`test_argus_hardware_discovery`) | **11/11 PASS** & **5/5 PASS** | Dynamic VRAM/RAM/cgroup v2/PSI admission; PCI/UUID multi-backend dedup |
| Python Client (`tests/test_python_client.py`) | **2/2 PASS** | JSON & SSE streaming client |
| **`tests/test_native_libargus.py` Skipped-Test Audit (21 total)** | **11 PASS / 0 FAIL / 10 SKIPPED** | **11 ran & passed:** K1 SIMD/scalar decode attention (2), CUDA split/HEA attention (1), `/props` ARGUS telemetry (1), VoC `preserve_kv` + K-mismatch guard (1), multi-stream fallback (1), `argus_expert_stats` (1), live CUDA `decode_profiler` on Gemma-4-E4B (1), `p3_policy` (1), `adaptive_mtp` (1), `hea_planner` (1). **10 skipped (exact cause):** all 10 require `ARGUS_TEST_QUANT_GGUF` pointing to `Qwen2.5-0.5B-Instruct` GGUF (9 `test_kv_tiers_match_stock` tests hardcode 24-layer×2-KV-head×64-dim `ROW_BYTES`, plus `test_q4_0_kv_rotation` requires a small `<3 GB` quantized model at `-ngl 99`), which is not yet downloaded locally (`NOT TESTED`). |

### Platform Honesty Statement (`G1.8`)
- **CUDA (single RTX 3050 Ti 4 GB) + x86_64 AVX2 CPU:** `VERIFIED`.
- **Multi-GPU (2+ discrete GPUs), Vulkan, ROCm/HIP, Apple Metal:** `NOT TESTED` on live hardware in G1 — no production-ready claim is made for these backends.

---

## 4. G1.10 — Dependency Reduction Report & Remaining `llama.cpp` Map (`VERIFIED`)

### 4.1 Coupling Reduction Achieved in G1

| Boundary | Before G1 | After G1 |
|---|---|---|
| **Public C ABI (`include/argus_engine.h`)** | None (coupled directly to `llama-server` HTTP & `llama.h`) | **0** `llama_*` / `ggml_*` types; pure C99 POD + opaque handles |
| **Shared Library Surface (`libargus_engine.so`)** | N/A | Strictly **35** `argus_*` C symbols (`-fvisibility=hidden`) |
| **Rust Core Engine (`argus-core::engine`)** | Subprocess CLI argv builder + HTTP client only | **0** `llama_*` / `ggml_*` identifiers; RAII over `libargus_engine` |
| **Daemon / CLI Transport (`--engine inprocess`)** | Mandatory `llama-server` child process | **0** `llama-server` processes spawned; direct native abort on SSE disconnect |
| **Sampling Loop** | Inside `llama-server` (`common_sampler`) | Native backend-independent greedy + top-k/top-p/min-p/repeat_penalty inside ARGUS |

### 4.2 Remaining `llama.cpp` Dependencies (Strictly Confined to `engine/src/llama_ref_*.cpp` + `integrations/llama.cpp/argus.patch`)

Static AST/regex scan verified **53 `llama_*` API symbols** and **10 `ggml_*` backend symbols** inside `engine/src/`, plus **`51` patched files (`+3,669 / -188` LOC)** in `integrations/llama.cpp/argus.patch`:

| Subsystem | Remaining `llama.cpp` Symbols / Files | Target Removal Phase |
|---|---|---|
| **Device Discovery & Memory Queries** | `ggml_backend_dev_{count,get,by_type,description,memory,buffer_type}` (10 `ggml_*` symbols) | **G2** (unified ARGUS hardware & admission control plane; keep `libggml` substrate) |
| **GGUF Inspection & Weight Loading** | `llama_model_{load_from_file,free,size,n_layer,n_embd,n_ctx_train,n_expert_used,meta_val_str,is_recurrent,is_hybrid,params,tensor_buft_override}` + `src/llama-model.cpp` | **G2** (ARGUS-owned GGUF loader, tensor residency, mmap/repack & dynamic admission) |
| **Tokenizer & Chat Template** | `llama_tokenize`, `llama_token_to_piece`, `llama_detokenize`, `llama_vocab_{n_tokens,bos,eos,is_eog}`, `llama_model_chat_template`, `llama_chat_apply_template` | **G3** (standalone BPE/SPM tokenizer from GGUF vocab metadata + template engine) |
| **Dense Graph Execution & KV Cache** | `llama_init_from_model`, `llama_free`, `llama_batch_ext_*`, `llama_process`, `llama_get_logits_ith`, `llama_memory_{clear,seq_rm,seq_pos_max}`, `llama_set_abort_callback` | **G3** (`Qwen2.5-0.5B` dense `F16 -> Q4_0 -> Q4_K_M` vertical slice over isolated `libggml`, configurable `16/32/64` paged KV + `AttentionDispatchKey`) |
| **Hybrid / MoE Models & P3 Hooks** | `src/models/{gemma4,qwen4exp,qwen35moe,inkling2-loop}.cpp`, `src/llama-memory-hybrid*.cpp`, `src/llama-memory-recurrent.cpp`, `src/llama-context.cpp` P3 loop | **G4** (port ARGUS P3 + S1/K1/HEA + DeltaNet/QSA/SWA onto ARGUS-owned graph runner; add Radix prefix cache & continuous batching) |
| **Server Subprocess Patches** | `tools/server/{CMakeLists.txt,main.cpp,server-context.{cpp,h},server-schema.cpp,server-task.h,server.cpp}` (7 files in `argus.patch`) | **G4/G5** (retire once `--engine inprocess` passes soak/crash-isolation gates; drop `libllama` from production build in G5 while keeping optional dev/CI differential oracle) |

---

## 5. Updated G2 Migration Plan (Ready for Approval — Not Started)

**G2 Goal:** Establish ARGUS-owned model loading, tensor residency, hardware discovery, and dynamic admission so `engine/` owns the entire control plane before G3 builds the `Qwen2.5-0.5B` native graph runner.

1. **G2.1 — Unified Native GGUF Parser & Tensor Registry (`engine/src/gguf_loader.*`):**
   - Parse GGUF v2/v3 metadata & tensor descriptors natively over `libggml` (`gguf_init_from_file`), owning mmap shards, `madvise`/reclaim (`argus_dynamic_ram`), and per-tensor device/host buffer placement (`n_gpu_layers`, `n_cpu_moe`, `tensor_overrides`) without `llama_model_load_from_file`.
   - Differential-test metadata & tensor byte digests against `argus_core::gguf` and `libllama`.
2. **G2.2 — Unified Control Plane & Single Admission Path:**
   - Consolidate Rust `planner/` + C++ `argus_admission.h` + `argus_backend.h` PCI/UUID discovery so device capabilities, persistent KV reserve, transient P3 arena, and host RAM/cgroup/PSI admission are computed **once** per plan and enforced pre-allocation and pre-execution.
   - Add an in-process crash-isolation evaluation (e.g., optional dedicated worker-process mode over shared-memory / UDS vs direct in-process) before deciding whether to flip default away from `subprocess`.
3. **G2.3 — Tensor Residency & Buffer Ownership Layer (`ArgusBufferPool`):**
   - Own GPU weight buffers, pinned host DMA bounce pool (`ArgusDeviceDmaPool`), and mmap/CPU_REPACK host tensors directly over `libggml-base` + `libggml-cuda`/`cpu`, decoupling `argus_cache/csrc/ggml_layer_prefill.cpp` from `llama_context`.
4. **G2.4 — Prepare G3 Vertical Slice Oracle (`Qwen2.5-0.5B`):**
   - Acquire `Qwen2.5-0.5B-Instruct` GGUFs (`F16`, `Q4_0`, `Q4_K_M`) to unlock the remaining `10` skipped `test_native_libargus.py` KV-tier tests AND establish golden layer-by-layer dumps via `tools/diff_diag/argus_diff_diag` for G3 differential testing.
   - Benchmark physical K/V quant block alignment vs `16/32/64`-token page sizes (`G1.9`) before committing a G3 paged-KV block default.

### G1 → G2 GO/NO-GO Gate Summary
- **GO (`VERIFIED`):** Pure C ABI (`0` backend leaks), `libargus_engine.so` (`35` symbols), safe Rust RAII bindings (`64/64` tests), `--engine inprocess` HTTP/SSE + native abort parity, 100% bit-exact 4-way greedy parity across 36 release trials (E4B, 26B MoE, 35B Hybrid), sub-microsecond FFI overhead (`~0.4–0.7 µs` vs `326 µs` GPU->Host D2H), `0 B` extra steady-state heap alloc, `0.0 MiB` extra VRAM.
- **Preserved Guardrails:** `--engine subprocess` remains default (segfault isolation caveat); Qwen4 P3 stays opt-in in `ARGUS_AUTO` (G1.8 RAM-dip outlier); Multi-GPU/Vulkan/ROCm remain `NOT TESTED`.
