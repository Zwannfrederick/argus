# Changelog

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
