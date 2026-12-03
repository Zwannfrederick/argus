<div align="center">

# ARGUS

**A hardware-adaptive inference runtime for Dense, MoE, and Hybrid models, optimized for heterogeneous and memory-constrained systems.**

Built with a **native Rust control plane**, **C++/CUDA `libargus` kernels** for `llama.cpp`, an **embedded Ollama-style WebUI**, native **Waybar/systemd** integration, and a **zero-dependency Python SDK**.

[![Rust Control Plane CI](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml)
[![Packaging & Patch Build](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/argus-cache.svg)](https://pypi.org/project/argus-cache/)

[Türkçe](README_TR.md) · [Architecture](docs/architecture.md) · [OpenAI Compatibility](docs/openai-compatibility.md) · [Migration Guide (v2.2)](docs/MIGRATION_v2.2.md) · [Multi-Arch Benchmarks (v2.3.0)](docs/measurements/v230-2026-12-03/SUMMARY.md) · [v2.2.1 Ledger](docs/measurements/v221-2026-12-03/README.md) · [Changelog](CHANGELOG.md)

</div>

---

## What is ARGUS?

**ARGUS** is a pure, model-agnostic, hardware-adaptive inference runtime that inspects both the GGUF model topology (Dense, Sparse MoE, Hybrid Attention+SSM/DeltaNet, Pure SSM/RWKV, Multimodal Vision, Embedding, and unknown upstream architectures) and the host hardware topology (physical/logical cores, P/E cores, caches, NUMA, SIMD ISA, multi-vendor PCIe link ceilings, NVML VRAM, RAM/swap, Linux PSI) to choose quality-preserving placement and execution policies automatically:

- **Zero Python required at runtime:** The daemon (`argusd`, ~12 MiB RSS, OS `flock` singleton), CLI (`argus` with native `tune`/`bench`/`profile`/`replay`/`status --waybar`), universal planner, hardware discovery, OpenAI `/v1/*` gateway (scoped to [`docs/openai-compatibility.md`](docs/openai-compatibility.md)), and embedded bare WebUI all ship as native Rust binaries.
- **Architecture-Aware Execution Policies:** Automatically plans `FullGpu`, `PartialGpu` (`-ngl k`), `CpuOnly`, `HeteroMoe` (P3 async PCIe DMA + `CPU_REPACK` + tiered `K1`/`S1` KV mirror), or `UnknownUpstreamFit` (`--fit on --fit-target`) without hardcoded model-family lists. Separates O(1) recurrent state from O(`n_ctx`) KV cache, protects VRAM from `mmproj` cascades via CPU fallback (`--no-mmproj-offload`), and auto-enables `--embeddings --pooling` strictly for dedicated embedding models.
- **Quality-Preserving Auto-Tuner (`argus tune`) & Calibration Store:** Supports `safe` (0s analytical), `fast`, and `comprehensive` calibration with DDR/PCIe probing, swap-thrash rejection, thermal/noise/prefill-regression guards, and 10-field composite-key invalidation (`calibration_store.json` with `.corrupt.<ts>` quarantine recovery).
- **MoE Adaptive Compute & Production Guardrails:** Per-request `moe_top_k`, per-layer schedules, and native C++ **Value-of-Compute (VoC)** remain first-class capabilities on routed MoE models — while explicitly rejected with HTTP 400 (`unsupported_for_model_architecture`) on non-MoE models. Includes GGUF-verified multi-LoRA hot-swap, ephemeral `0600` `backend.key` isolation, clean `<2s` shutdown, and D3cold-safe GPU telemetry.

---

## Performance at a Glance

Verified **only** on a consumer laptop (**RTX 3050 Ti 4 GB VRAM** + **Intel i5-11300H** + **32 GiB DDR4**, `ctx = 32,768`, `KV = q4_0`, end-to-end through Rust `argusd`). Larger GPUs (`>=8 GiB`, e.g. L40S/GB10) and unified-memory systems have architectural abstractions in place but are **untested** — no performance claims are made for them.

### `v2.2.1` Controlled A/B/A Highlights ([full ledger](docs/measurements/v221-2026-12-03/README.md))
- **P3 Adaptive Prefill (`430–3,661` tokens, `K=8/4/2`):**
  - *Out-of-box (uncalibrated clean install, no `p3_profiles.json`):* `ARGUS_P3_COALESCE=1` default ON with safe fallback (`CPU_REPACK` `512` tok, `mmap` `256` tok) eliminates double-pass DMA (`~1.7×–1.9×` faster on `>=512`-token prompts).
  - *With local fingerprint calibration (`~/.argus_runtime/p3_profiles.json`):* **`1.01×–2.10×`** on Gemma 4 26B `Q4_0` and **`1.06×–3.44×`** on Qwen 3.6 35B `Q4_K_S` across all 24/24 measured prefill points.
- **Decode A/B/A (`128`-token prompt, `64`-token gen via `argusd` OpenAI SSE):**
  - Gemma 4 26B `Q4_0`: **`20.92 / 32.91 / 44.85 tok/s`** (`K=8/4/2`, `2,756 MiB` peak VRAM; `-4.30% / -2.11% / -2.58%` vs `A_avg` with `45.5°C → 60.5°C` cold-start asymmetry).
  - Qwen 3.6 35B `Q4_K_S`: **`25.34 / 38.03 / 47.36 tok/s`** (`K=8/4/2`, `2,494 MiB` peak VRAM; `-1.12% / -0.26% / -2.00%` vs `A_avg`).
  - Historical `v2.2.0` single-run peak ceiling (`53ba951`, cold laptop): Gemma 4 `23.4 / 36.9 / 50.0 tok/s` (`882.4 tok/s` 7K prefill), Qwen 3.6 `29.5 / 41.9 / 52.2 tok/s` (`917.9 tok/s` 7K prefill) — see [v2.2.0 ledger](docs/measurements/v220-2026-12-02/README.md).
- **64K Long-Context & Parity:** Both models hold `65,536/65,536` (`100%`) `S1` GPU KV mirror with `0` OOM; Gemma 4 2×2 P3 `repack` vs `mmap` parity is `0.000000` max logprob diff (136/136 tokens).
- **Honest Gate Status:** Closed-mode `<1.5%` instrumentation perturbation gate is `NOISE_LIMITED_CANNOT_PROVE_1_5PCT` on this thermally-constrained live-desktop laptop (`80–81.4°C` drift `-8.5% / -11.7%`).

---

## Architecture

```mermaid
flowchart LR
    UI["Embedded Bare WebUI<br/>(HTML/JS, XSS-safe)"] --> D
    CLI["argus CLI<br/>(16 commands: start/bench/profile/replay/chat)"] --> D
    OAI["OpenAI Clients<br/>(/v1/* scoped compatibility)"] --> D
    SDK["Python SDK<br/>(argus_cache.ArgusClient, stdlib-only)"] --> D

    subgraph Rust["Rust Control Plane (~12 MiB RSS, Zero Python)"]
        D["argusd (Axum HTTP/SSE + /v1/*)<br/>backend.key Isolation · Cache · Queue · Rollback"]
        C["argus-core<br/>GGUF Parser · VRAM/RAM Planner · P3 Profiles · Telemetry"]
        D --- C
    end

    D <-->|"HTTP / SSE (Zero-FFI boundary)"| S

    subgraph Cpp["C++ / CUDA Data Plane (llama-server + libargus)"]
        S["llama-server (5bacb7c + argus.patch)<br/>Native C++ VoC · Dynamic K · Multi-LoRA"]
        K["libargus Kernels<br/>P3 2-Thread Async DMA · Q4_0/Q4_K Un-Repack<br/>K1/S1 Tiered KV · GPU Hadamard · Hetero Overlap"]
        S --- K
    end
```

- **Rust Control Plane** (`rust/crates/{argus-core,argusd,argus-cli}`): Owns model discovery, GGUF inspection, adaptive VRAM/RAM planning, LoRA compatibility verification, process supervision, bounded request queueing, cancellation, hardware telemetry, HTTP/SSE API, and embedded WebUI.
- **C++/CUDA Data Plane** (`argus_cache/csrc` + `integrations/llama.cpp/argus.patch`): Keeps all compute-critical MoE, KV mirror, DMA, and Native VoC kernels inside `llama-server` across a clean process boundary.
- **Thin Python Interface** (`argus_cache/client.py`): Optional zero-dependency stdlib client for scripts, notebooks, and integrations.

---

## Quick Start

### 1. Build the Rust Control Plane & CLI

```bash
git clone https://github.com/Zwannfrederick/argus.git
cd argus
./scripts/install_argus.sh
```

Or build manually with Cargo:

```bash
cargo build --manifest-path rust/Cargo.toml --release
# Produces rust/target/release/argusd (~7.5 MB) and rust/target/release/argus (~4.8 MB)
```

### 2. Build `llama-server` with `libargus`

Apply [`integrations/llama.cpp/argus.patch`](integrations/llama.cpp/argus.patch) onto pinned `llama.cpp` revision `5bacb7c868a2bc98682de15f447fc1ce17c9c49c`:

```bash
git -C /path/to/llama.cpp apply /path/to/argus/integrations/llama.cpp/argus.patch
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=ON -DARGUS_CORE_DIR=/path/to/argus/argus_cache/csrc
cmake --build /path/to/llama.cpp/build-cuda --target llama-server -j"$(nproc)"
```

### 3. Diagnose, Start, and Chat

```bash
argus doctor                  # Check CUDA/NVML, CPU SIMD, RAM/VRAM, backend & config
argus plan --model model.gguf # Inspect exact adaptive VRAM/RAM & P3 plan
argus start --wait            # Start argusd + supervised llama-server with rollback on failure
argus profile --json          # Inspect live Level-1/2 profiler & expert telemetry
argus bench --ks 8,4,2        # Native Rust TTFT/prefill/decode benchmark (zero Python)
argus chat                    # Interactive terminal chat (supports /k, /lora, /model, /stats)
argus web                     # Open embedded bare Ollama-style WebUI (http://127.0.0.1:8090)
```

### Thin Python SDK (Optional)

```bash
pip install argus-cache
```

```python
from argus_cache import ArgusClient

client = ArgusClient("http://127.0.0.1:8090")
print(client.status()["vram"])

for event in client.chat_stream(
    [{"role": "user", "content": "Explain sparse MoE routing in 3 bullet points."}],
    routing="auto",   # "auto" (Native VoC) | "fast" (K=2) | "balanced" (K=4) | "deep" (K=8) | "hourglass"
):
    if event.event == "token":
        print(event.data["text"], end="", flush=True)
```

---

## Core Features

| Area | Capabilities |
|---|---|
| **Adaptive Memory Planner** | 4 VRAM profiles (`balanced`, `decode`, `prefill`, `coexist`), automatic tied-embedding accounting, `-nkvo` shared P3/KV arena, ratio-gated `Q4_0` & `Q4_K` `CPU_REPACK` (`>=80%` repackable MoE bytes + runtime AVX2/AVX-512/NEON check + `>=6 GiB` free RAM guard), and elastic host-RAM watchdog. |
| **Fast PCIe Prefill (P3)** | Layer-major MoE prefill with double-buffered async DMA (`2 × 2 MiB` pinned bounce ring), 2-thread parallel `Q4_0_8x8` / `Q4_K_8x8` / `Q4_K_8x4` un-repacking, cooperative Copy-Engine yielding, and `0 MiB` idle VRAM overhead (`slot[1]` leased on-demand during prefill only). |
| **Dynamic Compute & Native VoC** | Per-request `moe_top_k`, per-layer `moe_top_k_layers`, single-pass native C++ VoC inside `llama-server` (`--argus-voc-dir` / `ARGUS_VOC_DIR`, compatible with [Gemma-4-26B-A4B-QAT-KAT-v1](https://huggingface.co/ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1)), plus experimental opt-in `dynamic_k_policy` (`post_think` / `confidence`, default OFF). |
| **Multi-LoRA & Safety** | GGUF tensor-shape + base-fingerprint compatibility verification, per-request LoRA isolation, automatic KV invalidation on LoRA/K change, bounded request queue & mid-stream cancellation, failed model-switch rollback, and strict localhost-by-default binding. |
| **Hardware Telemetry & CLI** | D3cold-safe multi-GPU `sysfs` → dynamic `libnvidia-ml.so.1` NVML → `nvidia-smi` → CPU-only fallback. 13 native CLI commands (`start`, `stop`, `restart`, `status`, `plan`, `chat`, `web`, `list`, `ps`, `inspect`, `logs`, `doctor`, `version`) with `--json` output. |
| **Bare Ollama-Style WebUI** | Embedded directly inside `argusd` (no separate web server): model/profile/K/LoRA controls, image input, stop & regenerate, XSS-safe Markdown + code copy, Markdown export, compact hardware/profiler drawer, and quota-safe chat history. |

---

## Key Runtime Knobs

| Knob | Default | Purpose |
|---|---|---|
| `ARGUS_AUTO` | `1` | Autonomous mode: `K1`/`S1` tiered KV, `P3` layer-major prefill, heterogeneous CPU/GPU overlap, and elastic RAM watchdog. |
| `ARGUS_P3_COALESCE` | `1` (ON) | Coalesces multi-ubatch P3 DMA passes into single-pass layer-major prefill (`0` disables). |
| `ARGUS_P3_BUFFERS` | `auto` | `1` (sync) or `2` (double-buffered async DMA with on-demand `slot[1]`). |
| `ARGUS_P3_UNREPACK_THREADS` | `2` (4+ cores) | Parallel CPU strip un-repack threads (`1` or `2`) inside the P3 DMA worker. |
| `ARGUS_VOC_DIR` / `--argus-voc-dir` | unset | Trusted startup directory containing `voc_gate_q40.npz` + `voc_calibration_q40.json` for Native C++ VoC. |
| `ARGUS_CUDA_GRAPH_EXT` | `0` (OFF) | Opt-in CUDA Graph capture for `libargus` S1 & `tier_append` ops (default OFF: `-5.29%` `K=2` regression on 4 GB single-stream hetero decode). |
| `ARGUS_DECODE_PROFILE` | `0` (OFF) | `1`: decode host + async CUDA event breakdown (`argus profile`); `2`: adds CPU `MUL_MAT_ID` + `lm_head`/`logits_d2h`/`sample_ms`. |
| `ARGUS_EXPERT_STATS` / `ARGUS_EXPERT_TRACE` | `0` / unset | Opt-in router-level MoE expert counters (`GET /argus/expert-stats`) and binary `ARGETRC` v1 trace for `argus replay`. |
| Request `dynamic_k_policy` | `""` (OFF) | Experimental opt-in intra-generation K drop (`"post_think"` or `"confidence"`; hybrid-K KV is never reused by uniform-K turns). |

---

## Verification

```bash
# Rust control plane: formatting, clippy, unit/golden/daemon integration tests
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml

# WebUI Markdown XSS suite & Python SDK / golden parity tests
node tests/webui_markdown_xss.test.mjs
pytest -q --ignore=tests/test_native_libargus.py

# Native CUDA kernels, K1/S1/C1, Q4_0/Q4_K un-repack & Native VoC tests
ARGUS_TEST_CUDA=1 ARGUS_LLAMA_CPP_DIR=/path/to/llama.cpp ARGUS_LLAMA_BUILD=build-cuda \
  ARGUS_TEST_GGUF=/path/to/stories15M.gguf ARGUS_TEST_QUANT_GGUF=/path/to/qwen2.5-0.5b.gguf \
  pytest -v tests/test_native_libargus.py
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
