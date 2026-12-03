# Changelog

## 2.3.0 — 2026-12-03

### Strategic Positioning
ARGUS transitions from a MoE-only tool to a **general-purpose, hardware-adaptive inference runtime** for Dense, Sparse MoE, Hybrid Attention+SSM/Recurrent, Pure SSM, Multimodal, and Embedding models on heterogeneous and memory-constrained systems, keeping MoE optimizations as architecture-specific modules.

### Added
- **Composable Model Capabilities & Universal Hardware Discovery (`5a3e8e6`):**
  - Replaced hardcoded model-family lists with metadata + tensor-topology `ModelCapabilities` (`AttentionTopology`, `RecurrentTopology` with exact O(1) F32 state sizing, `ExpertTopology`, `EmbeddingCapability`, `VisionCapability`, `QuantInventory`, `DetectionConfidence`).
  - Added Linux `hw_discovery` detecting physical vs logical cores, hybrid P/E topology, L1/L2/L3 caches, NUMA nodes, extended SIMD ISA, multi-vendor PCIe GPUs (clamped against parent PCIe root port wiring, e.g. RTX 3050 Ti laptop Gen3 ×4 `~3.2 GB/s`; Intel/AMD non-CUDA GPUs honestly classified with `cuda_usable=false`), NVML driver/temp/power, RAM/swap, and Linux PSI with strict D3cold protection.
- **Universal Memory/Placement Planner & Schema v3 Config (`2f52b2e`):**
  - Unified `PlacementPlan` supporting `FullGpu`, `PartialGpu` (`-ngl k`), `CpuOnly`, `HeteroMoe`, and `UnknownUpstreamFit` (`--fit on --fit-target`) for unrecognized upstream GGUF architectures.
  - Added VRAM-aware `mmproj` protection gate (`--no-mmproj-offload` CPU fallback) fixing the `mmproj -> p3buf=1 -> mmap` cascade, plus `--no-vision`, `--device`, `--ngl`, `--tuning-mode`, and `--quality-mode` flags with backward-compatible schema v3 config.
  - Auto-enables `--embeddings --pooling` strictly for dedicated embedding models (`nomic-bert`, `bert`, etc.) and removed legacy forced-embedding side effects during model switches.
- **Universal Auto-Tuner (`argus tune`), `CalibrationStore`, & Multi-Arch CLI/Gateway (`9b69f37`, `3e02ed9`):**
  - Added 10-field composite-key `CalibrationStore` (`~/.argus_runtime/calibration_store.json`) with atomic writes, `.corrupt.<ts>` quarantine recovery, strict `CLI > env > config > calibration > Safe` precedence, and backward compatibility with `p3_profiles.json`.
  - Added `argus tune` (`safe`, `fast`, `comprehensive` modes; quality-preserving `--quality-mode exact` default) with 64 MiB DDR bandwidth micro-probe, RAII ephemeral server teardown, swap-thrash (`>64 MiB`), thermal (`>=83°C` / `+12°C`), noise-limited, and `>=0.85×` prefill-regression safety gates.
  - Architecture-gated OpenAI `/v1/*` gateway: non-MoE models explicitly reject `moe_top_k > 0`, `moe_top_k_layers`, and MoE-only `argus_routing` (`fast`/`balanced`/`deep`/`hourglass`) with HTTP `400` (`unsupported_for_model_architecture`).
  - Multi-arch `argus bench` (`--mode auto|chat|embeddings`, `--check-parity`, swap/thermal/PCIe telemetry), enriched `argus doctor` / `argus inspect` / `argus list`, and capability-aware WebUI (hides MoE K selector on non-MoE models, displays architecture, placement, calibration, and Dense Level-2 `CPU MatMul`).
- **Native Systemd, Singleton Guard, & Pure-Rust Waybar Integration (`fa4fbc1`):**
  - Exclusive OS `flock(LOCK_EX | LOCK_NB)` singleton guard preventing duplicate `argusd` / `llama-server` instances.
  - Native `argus status --waybar` JSON output (5 states: `ready`/`generating`/`loading`/`error`/`stopped`, `500 ms` timeout, D3cold-safe, secret redaction, zero Python/`jq`) plus `argus-waybar-toggle` and `scripts/install_systemd_service.sh`.
- **C++/CUDA Hot-Path Generalization (`0ebde42`):**
  - Generalized `argus_dynamic_ram.cpp` to track host-resident `blk.<il>.*` weights on Dense/Hybrid models.
  - Added opt-in Level-2 Dense `GGML_OP_MUL_MAT` profiling (`cpu_mm_compute_ms`, `cpu_mm_calls_per_tok` verified live: `13.138 ms`, `169.0/tok` on `qwen2.5-0.5b` CPU) and `ARGUS_RS_GPU_OPT` hybrid-ISWA parity.

### Fixed
- **Native CUDA KV-Tier Shutdown Hang / Coredump (`0ebde42`):** Fixed all three root causes — explicit `argus_kv_shutdown()` / `argus_expert_cache_shutdown()` prior to CUDA backend destruction, single `kill(-pid, SIGTERM)` in `supervisor.rs`, and `KillMode=mixed` in `argusd.service` (eliminating double-`SIGTERM` immediate `exit(1)` mid-destructor). Measured shutdown improved from `>25.4 s` / `13.45 s + coredump` to `0.79–1.93 s` with `0` coredumps.
- **WebUI Hotfix (`2bee2af`):** Fixed `activeId` TDZ startup crash in `app.js`, hardened `loadChats()` against corrupted `localStorage`, and added content-hashed `?v=<ver>-<hash>` static asset cache busting in `webui.rs`.
- **Non-CUDA Safety (`0ebde42`):** `ggml_kv_tiers.cpp:cuda_backend()` now returns `nullptr` safely instead of throwing on CPU-only / non-CUDA builds.

### Verified Benchmarks & Honest Decisions ([full ledger](docs/measurements/v230-2026-12-03/SUMMARY.md))
- Measured **only** on RTX 3050 Ti 4 GiB + Intel i5-11300H (4P/8T) + 32 GiB DDR4 across 7 models / 6 architecture classes (`Embedding` `133.0 req/s`, `Pure-Recurrent` RWKV-7 1.5B `103.05 tok/s`, `Small Dense` Qwen2.5-0.5B `239.66` GPU / `56.82` CPU, `Attn+SWA-Dense+Vision` Gemma-4-E4B `39.95 tok/s` matching `--fit` `39.91` with 946 MiB `mmproj` on CPU, `Hybrid-Recurrent-Dense+Vision` UI-Mate-9B `8.23–8.70 tok/s`, and zero-regression `MoE+Vision` Gemma-4-26B `20.79/33.46/45.62` & Qwen3.6-35B `25.94/38.11/48.85 tok/s`).
- **Dense/Hybrid `CPU_REPACK` NO-GO:** Without P3 weight streaming, `--load-mode none --no-host` regressed Dense/Hybrid prefill `-19.1%` to `-60.2%` for `<= +4.5%` decode change; Dense/Hybrid `Safe` default remains `mmap`.
- **Physical P-cores vs SMT GO:** `-t 4` outperformed `-t 8` across all non-MoE architectures (`+11.2%` to `7.1×`).
- **Untested Hardware:** `>=8 GiB` GPUs, AMD ROCm, Intel/AMD Vulkan, Apple Metal, UMA, and Multi-GPU hosts have architectural abstractions only and remain **untested** (no performance claims made).

---

## 2.2.1 — 2026-12-03

### Added
- **P3 Adaptive Prefill (`7ed0825`):**
  - Default-ON `ARGUS_P3_COALESCE=1` (explicitly toggleable OFF via `ARGUS_P3_COALESCE=0` / `--p3-coalesce false`), collapsing redundant multi-ubatch DMA passes while preserving checkpoints, prefix reuse, SWA, multimodal, and KV state restore.
  - Separate hardware-agnostic out-of-box fallback policies (`CPU_REPACK` `min_tokens=512`, `mmap` `min_tokens=256`) with zero hardcoded laptop constants in source code.
  - Fingerprint-keyed K-aware P3 crossover calibration store (`~/.argus_runtime/p3_profiles.json`, `argus-core/src/p3_profiles.rs`) keyed by `(model, quant, hardware, load_mode)`. On RTX 3050 Ti 4 GB + i5-11300H, local calibration yields `1.01×–2.10×` (Gemma 4 26B `Q4_0`) and `1.06×–3.44×` (Qwen 3.6 35B `Q4_K_S`) across all 24 measured prefill points (`430–3,661` tokens, `K=8/4/2`); uncalibrated clean installs retain single-pass coalesced P3 gains (`~1.7×–1.9×` at `>=512` tokens) via safe fallback.
  - Gemma 4 2×2 P3 parity confirmed bit-exact (`0.000000` max logprob diff across 136/136 tokens between `p3_repack` and `p3_mmap`; `100%` factual and SWA multi-turn recall across `coal1`/`coal0`/`p3_off`).
  - `ARGUS_CUDA_GRAPH_EXT` remains default **OFF** (`0`) after Phase 4 proved `-5.29%` `K=2` regression on 4 GB single-stream heterogeneous decode.
- **OpenAI-Compatible Rust Gateway (`/v1/*`, `714fa59`):**
  - Added `/v1/models`, `/v1/models/{model_id}`, `/v1/chat/completions`, `/v1/completions`, and `/v1/embeddings` directly in `argusd` (scoped strictly to the supported subset documented in `docs/openai-compatibility.md`).
  - Full SSE streaming with `stream_options.include_usage`, mid-stream cancellation, `tools`/`tool_choice`, `response_format`, `stop`, `seed`, normalized `usage` accounting, per-request LoRA/K/VoC isolation, and zero silent parameter drops (HTTP `400 unsupported_parameter`).
  - Ephemeral `0600` `<runtime_dir>/backend.key` passed via `--api-key-file` to managed `llama-server`, returning `401 Unauthorized` on direct backend calls so Rust admission control cannot be bypassed.
- **Rust Control Plane Hardening (`d9307dd`):**
  - `(canonical_path, len, mtime)` GGUF metadata cache and `model_sig`/TTL LoRA registry cache in `argusd` with automatic invalidation on file update, `POST /api/loras`, and `POST /api/models/switch`.
  - Typed runtime knobs (`ubatch_size`, `voc_dir`, `cuda_graph_ext`, `decode_profile`, `p3_unrepack_threads`, `dynamic_k_policy`) with strict `CLI > Env > config.json > Default` precedence and explicit validation errors.
  - `argus start --wait [--wait-timeout]` with zombie-reaping early-exit detection, supervisor `ERROR` detection, timeout cleanup, diagnostic log tails, and byte-exact `config.json` rollback.
  - Model-agnostic `mmproj` family-token subset matcher (`model_registry.rs`), rejecting cross-size false matches (e.g. `12B` never matches `26B`).
  - Non-intrusive `benchmarks/quiet.sh` (pauses `0` desktop/IDE processes by default; opt-in `--allow-desktop-pause` strictly guards ancestor PIDs, PGID, SID, shells, and `language_server*`).
- **Permanent Default-OFF Diagnostics (`7ec761e`) & Native Rust `bench`/`profile`/`replay` (`e7e1d84`):**
  - Opt-in `ARGUS_EXPERT_STATS=1`, `ARGUS_EXPERT_TRACE=<path>` (binary `ARGETRC` v1), Level-2 `lm_head`/`logits_d2h`/`sample_ms` counters, `GET /argus/expert-stats`, `POST /argus/reset`, and `argusd` `GET /api/profile`.
  - Native Rust `argus profile`, `argus bench` (TTFT, prefill/decode tok/s, median/p95/IQR, peak VRAM/RAM, P3 sweep, profile saver), and `argus replay` (`2.66×–2.76×` faster than Python with verified parity `max_diff <= 0.02` on archived traces).
- **Verified Hardware & Known Limitations ([full report](docs/measurements/v221-2026-12-03/README.md)):**
  - Decode A/B/A through `argusd`: Qwen 3.6 `25.34 / 38.03 / 47.36 tok/s` (`-1.12% / -0.26% / -2.00%` vs `A_avg`), Gemma 4 `20.92 / 32.91 / 44.85 tok/s` (`-4.30% / -2.11% / -2.58%` with `45.5°C → 60.5°C` cold-start asymmetry); `64K` long-context check verified `100%` S1 GPU KV mirror and `0` OOM on both models.
  - Closed-mode `<1.5%` instrumentation perturbation gate remains `NOISE_LIMITED_CANNOT_PROVE_1_5PCT` on live-desktop thermal drift (`80–81.4°C`, `-8.5% / -11.7%`).
  - `>=8 GiB` GPUs and unified-memory hosts remain untested (no performance claims made).

### Removed
- Retired legacy Python benchmark/audit scripts (`benchmarks/{bench_argus,profile_decode,expert_trace_replay,phase4_*}.py`) and legacy runtime modules (`argus_cache/adapters/`, `argus_cache/voc.py`) after verified Rust parity (`-3,707` net lines). Python (`argus_cache`) is now exclusively the zero-dependency stdlib `ArgusClient` SDK plus canonical `argus_cache/csrc/` C++/CUDA sources.

---

## 2.2.0 — 2026-12-02

### Added
- **Native Rust Control Plane (`rust/crates/{argus-core,argusd,argus-cli}`):**
  - Full control-plane cutover to native Rust (`argusd` ~7.5 MB, `12.2 MiB` idle RSS, `0.30%` idle CPU; `argus` ~4.8 MB) with zero Python required at runtime.
  - Bounded GGUF & NPZ parsers with overflow/traversal guards, adaptive VRAM/RAM planner (`balanced`/`decode`/`prefill`/`coexist`), shape + base-fingerprint Multi-LoRA verification, and process supervisor (exponential backoff, crash recovery, graceful shutdown, orphan cleanup, failed model-switch rollback, `/props` capability negotiation).
  - D3cold-safe multi-GPU hardware telemetry (`sysfs` `0x10de` → dynamic `libnvidia-ml.so.1` NVML → `nvidia-smi` fallback → CPU-only) decoupled from HTTP hot paths with configurable polling (`telemetry_poll_secs`).
  - Axum HTTP/SSE API with localhost-by-default binding, optional Bearer token for remote bind, bounded queue/backpressure, mid-stream cancellation (`/api/chat/stop`), per-request LoRA isolation, and automatic KV invalidation on LoRA switch.
  - Embedded bare Ollama-style WebUI served directly by `argusd` (XSS-hardened Markdown renderer with Node XSS suite, code copy, Markdown export, quota-safe `localStorage` image handling, hardware/profiler drawer).
  - 13 native CLI subcommands (`start`, `stop`, `restart`, `status`, `plan`, `chat`, `web`, `list`, `ps`, `inspect`, `logs`, `doctor`, `version`) with `--json` output and interactive terminal chat (`/k`, `/lora`, `/model`, `/stats`, `/clear`, `/help`).
  - Install/uninstall scripts (`scripts/install_argus.sh`, `scripts/uninstall_argus.sh`), migration guide (`docs/MIGRATION_v2.2.md`), and GitHub Actions Rust CI + `cargo-audit` + `cargo-deny` (`rust/deny.toml`, `.github/workflows/rust.yml`).
- **Thin Zero-Dependency Python SDK (`argus_cache/client.py`):** stdlib-only `ArgusClient` for scripts and integrations (`dependencies = []` in `pyproject.toml`).
- **Phase 3 C++/CUDA Performance Optimizations (A/B Verified on RTX 3050 Ti):**
  - **`Perf-1` Opt-in CUDA Graph Capture (`ARGUS_CUDA_GRAPH_EXT=1`, default `0`):** allows CUDA Graph capture of `libargus` S1 & `tier_append` ops (`+2.3%..+4.8%` at `K=8`, `-2.0%..-2.5%` at `K=2`, `+8..18 MiB` peak VRAM, `100%` parity — kept opt-in).
  - **`Perf-2` `Q4_K_8x8` / `Q4_K_8x4` `CPU_REPACK` + Bit-Exact P3 Un-Repack:** exported `ggml_cpu_repack_q4_k_interleave()`, implemented `argus_unrepack_q4_kx8_strips()` (verified `cos = 1.0000000000`, `max_abs_diff = 0.0` on live Gemma 4 `UD-Q4_K_M` & Qwen 3.6 `Q4_K_S`), and added per-tensor byte-ratio (`>= 80%`) + ISA-safe planner gating (`Qwen 3.6 35B Q4_K_S` `K=8` **`20.30 → 26.75 tok/s`, `+31.8%`**, clean-tree combined **`29.5 / 41.9 / 52.2 tok/s`** and **`917.9 tok/s`** 7K prefill in `2,133 MiB` VRAM).
  - **`Perf-3` P3 2-Thread Parallel Strip Un-Repack:** default `2` threads on 4+ core hosts (`ARGUS_P3_UNREPACK_THREADS=1|2`), improving long-context prefill **`+5.2%`** on Gemma 4 `Q4_0` and **`+2.2%`** on Qwen 3.6 `Q4_K_S` at `0 MiB` extra VRAM (`narrow_pause` empirically regressed `-5.6%..-17.0%` and was pruned).
  - **`Perf-4` Native C++ VoC inside `llama-server` (`argus_cache/csrc/argus_voc.h`):** zero-dependency `.npz`/calibration loader via trusted startup `--argus-voc-dir` / `ARGUS_VOC_DIR`, `/props["argus"]["native_voc"]` advertisement, single-HTTP `"voc": true` chat routing with `99.5%` `K=2` KV reuse (`424/426`), `cache_n=0` clean escalation, and safe fallback on missing/mismatched gates.
  - **`Perf-5` Experimental Intra-Generation Dynamic K (default OFF):** opt-in `"dynamic_k_policy"` (`"post_think"` / `"confidence"`) with hybrid-K KV sentinel (`prompt_moe_top_k = -2`) preventing hybrid-K KV reuse by uniform-K requests.

### Fixed
- **R1–R8 Risk Closure:** SPDX `Apache-2.0` license format, `load_mode="auto"` & `vram_profile` preservation across model switches, per-request LoRA isolation, dynamic `0x10de` PCI D3cold scan (removed hardcoded `0000:01:00.0`), quota-safe WebUI `localStorage` with user notice, XSS-hardened Markdown URL sanitizer, legacy `p3_min_tokens: "auto"` config compatibility, and explicit `std::runtime_error` guard against unsupported concurrent/mismatched multi-context P3 cache use.

### Removed
- Removed obsolete Python control plane (`argus_cache/webui/`, `argus_cache/chat_cli.py`, `scripts/argus_service.py`, `scripts/argus_systemd_llm.py`, `scripts/run_argus_*.sh`, `fastapi`/`uvicorn`/`pydantic` runtime dependencies).

---

## 2.1.0 — 2026-12-02

### Added
- **`P0.5` GPU-Resident Hadamard `Q4_0` KV-Rotation (`llama-kv-cache.cpp`):** keeps `k_rot` / `v_rot` (`5.08 MiB`) on `CUDA0` when ARGUS GPU mirrors are active under `-nkvo`, reducing Gemma 4 26B decode graph splits from **`87 → 62`** (`31` CPU / `31` GPU) and restoring **`30/30`** heterogeneous overlap launches (`ggml-backend.cpp`).
- **`P0.6` `CPU_REPACK` (`Q4_0_8x8` AVX-512 VNNI / AVX2) + `ARGUS_HETERO_OVERLAP` & P3 Compatibility:**
  - Exported `ggml_cpu_repack_is_q4_0_8x8()` (`ggml-cpu.h`, `repack.cpp`), enabled `cpu_moe_decode` overlap for CPU-device repacked buffers (`llama-graph.cpp`), and implemented bit-exact streaming `argus_unrepack_q4_0x8_strips()` (`ggml_cuda_external.h`) verified against live `libggml-cpu` `CPU_REPACK` in `tests/cpp/test_ggml_decode_attention.cpp`.
  - Clean-tree RTX 3050 Ti decode on Gemma 4 26B `Q4_0`: **`22.52 / 35.50 / 48.10 tok/s`** (`K=8/4/2`, `balanced -ncmoe 30`) and **`23.28 / 37.18 / 49.17 tok/s`** (`decode -ncmoe 29`).
- **`P2` Double-Buffered Async P3 DMA (`ARGUS_P3_BUFFERS=auto|1|2`, `ggml_cuda_external.cu`, `ggml_layer_prefill.cpp`):**
  - Dedicated low-priority non-blocking `cudaStream_t dma_stream`, `2 × 2 MiB` pinned bounce ring, background staging worker (streaming `memcpy` or on-the-fly `Q4_0_8x8` un-repack), cooperative Copy-Engine yielding (`argus_expert_cache_dma_pause`) to eliminate single-copy-engine input-copy starvation, and strict on-demand `slot[1]` lease freed immediately in `argus_expert_cache_unload()` (`0 MiB` idle VRAM cost).
  - Clean-tree RTX 3050 Ti prefill at 4,766 tokens: **`450.19 tok/s`** (`mmap`, **`1.33×`**) and **`439.31 tok/s`** (`CPU_REPACK`, **`1.76×`** vs `p3buf=1`, **`+30.0%`** vs `v2.0.1` `mmap p3buf=1`) with **`12/12` greedy parity** across 547 / 2,366 / 4,766 tokens.
  - Exported `p3_buffers_active` and `p3_dma_overlapped_layers` in `GET /props["argus"]`.
- **`P1` Adaptive VRAM & RAM Budget Planner (`argus_cache/adapters/vram_planner.py`):**
  - 4 workload profiles (`balanced`, `decode`, `prefill`, `coexist`), `-nkvo` shared-arena accounting (`max(kv_mib, p3_mib)`), calibrated `+240 MiB` one-time GPU-MoE `MUL_MAT_ID` compute-buffer overhead, and RAM-gated auto `CPU_REPACK` (`--load-mode none --no-host` when `Q4_0` MoE fits with `>= 6 GiB` free RAM headroom).

### Fixed
- **Tied-embedding VRAM underestimation (`llama_server.py`):** `inspect_gguf_layout()` now tracks `has_output_weight` and only subtracts `token_embd` when a distinct `output.weight` exists (fixing a `577.5 MiB` underestimate on Gemma 4 26B).
- **CUDA `MATRIX_ROW_PADDING` allocation safety (`ggml_layer_prefill.cpp`):** `argus_expert_cache_bytes()` and P3 slot allocation now size and advance offsets by `ggml_backend_buft_get_alloc_size()` instead of raw `ggml_nbytes()`, preventing `GGML_ASSERT` / adjacent-tensor tail overlap when `ne0 % 512 != 0`.

---

## 2.0.1 — 2026-12-02

### Added
- **`P0` Zero-Perturbation Decode Roofline Profiler (`ARGUS_DECODE_PROFILE=1|2`):**
  - Non-overlapping host wall-clock decomposition (`graph_build_ms`, `event_sync_ms`, `h2d_copy_ms`, `d2h_copy_ms`, `d2h_sync_ms`, `gpu_pre_submit_ms`, `cpu_split_ms`, `gpu_split_submit_ms`, `final_sync_ms`, `other_host_ms`) + H2D/D2H byte counters in `ggml-backend.cpp` and `llama-context.cpp`.
  - Separate async CUDA hardware event ring (`256` timing-enabled event pairs in `ggml_cuda_external.cu`, resolved post-sync with zero mid-token stalls) reporting `gpu_pre_hw_ms`, `gpu_post_hw_ms`, theoretical **`overlap_upper_bound_ms`** (`min(cpu_split, gpu_pre_hw)`), and **`event_ring_overflows`**.
  - Level-2 (`ARGUS_DECODE_PROFILE=2`) opt-in CPU inner breakdown (`cpu_mmid_prep_ms`, `cpu_mmid_compute_ms`, `cpu_barrier_ms`, `cpu_other_ops_ms`) in `ggml-cpu.c`.
  - Exported under `GET /props["argus"]["profile"]` with `GET /props?reset_profile=1` reset hook and controlled VRAM-guarded benchmark harness (`benchmarks/profile_decode.py`).
- **`P3` Multi-LoRA Specialist Cassette Management (`argus_cache/adapters/lora.py`):**
  - GGUF metadata + base-model tensor name & matrix dimension compatibility verification (`verify_lora_compatibility`), rejecting same-architecture dimension mismatches (e.g., E4B vs 26B).
  - VRAM-gated multi-LoRA planner (`plan_multi_lora_scales`, max 4 adapters, KAT default active `1.0` and standby adapters `0.0` via `--lora-scaled`, config precedence over auto-discovery, zero hardcoded external repo paths — configure via `extra_dirs` / `ARGUS_LORA_DIRS`).
  - Bare WebUI cassette selector (`Base` + loaded adapters), serialized slot lock (`slot_lock`) + per-request `lora_id` isolation, and active cassette provenance in SSE `meta`.

### Fixed
- `llama_kv_cache::state_read_data()` now calls `argus_kv_mirror_refresh()` on restored host KV layers so ARGUS GPU mirrors stay coherent across prompt-cache and checkpoint restores (`--no-kv-offload`).
- `server-context.cpp` now calls `slot.prompt_clear()` (instead of `slot.prompt.clear()`) on LoRA change so KV memory and `prompt_moe_top_k` state clear atomically.
- `voc.py` `/apply-template` now sends `chat_template_kwargs` instead of ignored `extra_context` (raising `preserve_kv` reuse to `664/666`, `99.7%`).
- `argus_service.py` now includes loaded LoRA VRAM footprint in `extra_vram` budget calculations.
- Removed unbacked external numeric claims from `README.md` / `README_TR.md` / `docs/architecture.md`; all reported numbers now trace directly to local `docs/measurements/` or `tests/`.

---

## 2.0.0 — 2026-12-02

### Added
- **Single-pass KV-preserving VoC (`preserve_kv`)** in `llama-server` (`/embeddings`): saves an `end-1` SWA-safe checkpoint and retains slot KV across matching `moe_top_k` requests, eliminating double prefill on easy/aleatoric turns while strictly invalidating cached KV on `K` escalation (zero `K=2 -> K=8` contamination).
- **Per-layer dynamic `moe_top_k_layers`** (`llama_set_argus_moe_top_k_layers`, up to 128 layers) in `llama-graph` and `llama-server` for per-layer active expert schedules (e.g. hourglass `[4, ..., 8, ..., 4]`).
- **Gemma 4 `ARGUS_HETERO_OVERLAP`** in `src/models/gemma4.cpp`: overlaps GPU dense shared MLP (`cur_mlp`) with CPU routed MoE experts (`cur_moe`).
- **Pure-NumPy VoC runtime (`argus_cache/voc.py`)** and **launcher support** (`--lora`, `--no-mmproj-offload` auto VRAM guard, `--embeddings --pooling last`, `--no-warmup`) built around `ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1`.
- **Bare Ollama-style chat WebUI (`argus_cache/webui/`)**: minimal local chat frontend (`index.html`, `app.js`, `styles.css`) with streaming, collapsible `<think>`, routing selector (`Auto VoC` / `K=2` / `K=4` / `K=8` / `Layer Profile`), LoRA toggle, and live VRAM/RAM/K telemetry.
- **Controlled hardware A/B benchmark (`benchmarks/bench_argus.py`)**.

### Fixed
- **P3 layer-major prefill under `--embeddings --pooling last`:** P3 is no longer silently disabled when `llama-server` runs with `--embeddings --pooling last`; `build_pooling` skips intermediate layer passes cleanly.
- **Dynamic RAM Watchdog under standalone `ARGUS_AUTO=1`:** `argus_moe_init_host_experts` now starts the 512 MiB hysteresis watchdog under both `MADV_RANDOM` and `MADV_NORMAL` (restoring `MADV_RANDOM` after warming active pages).
- **Minimal P3 KV mirror re-attach:** `argus_kv_mirrors_attach()` now tracks populated `active_cells` per KV tensor and syncs only `[0, active_cells)` instead of full mirror capacity; `llama_kv_cache::clear` resets the watermark via `argus_kv_mirror_clear()`.

### Removed
- Consolidated repository onto a single `main` branch (`v0.8-dev` merged fast-forward and removed).
- Purged legacy `experiments/` (30K LOC), old `plans/`, pre-v0.8 `benchmarks/` and measurement clutter, the bloated 12K-line Studio/Hermes/Study/OCR/Waybar stack, dead `llama.cpp-v050` split-binary paths, and unused hardcoded `argus_evaluate_moe_cost()` in `argus_hetero.h`.

---

## 1.0.1-moe-topk — 2026-12-02
- Synced `.github/workflows/packaging.yml` `LLAMA_CPP_REV` to `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` and added CI revision drift test in `tests/test_import_hygiene.py`.

## 1.0.0-moe-topk — 2026-12-01
- Unified `llama.cpp-next` (`5bacb7c`) + `libargus` (`argus.patch`), per-request runtime dynamic `moe_top_k`, looped-MoE priority RAM pinning (`inkling2_loop`), `/props` `"argus"` telemetry, and dirty-mirror file-backed slot restore refresh.
