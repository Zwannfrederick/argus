# Changelog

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
