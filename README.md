<div align="center">

<img src="assets/branding/zwaan.png" width="160" alt="Zwaan Inference swan mascot">

# Zwaan Inference

**Hardware-adaptive LLM inference engine built with Rust, C++, and CUDA — native GGUF execution and heterogeneous memory management.**

[![CI](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/zwaan-labs/zwaan-inference?include_prereleases)](https://github.com/zwaan-labs/zwaan-inference/releases)
[![C99 ABI](https://img.shields.io/badge/C%20ABI-v1%20(zero%20libllama)-0a1633.svg)](include/zwaan_engine.h)

[Why Zwaan](#why-zwaan) · [Quick Start](#quick-start) · [Hardware Matrix](#hardware-support-matrix) · [Performance](#performance-highlights) · [Architecture](#architecture) · [Docs](#documentation) · [Roadmap](#roadmap) · [Türkçe](README_TR.md)

</div>

---

> **Transition Notice (ARGUS -> Zwaan Inference):** Formerly developed as **ARGUS**, the project has moved under [Zwaan Labs](https://github.com/zwaan-labs) as **Zwaan Inference**. Legacy `argus` / `argusd` binaries, `ARGUS_*` environment variables, `~/.argus_runtime`, and `argus_cache` Python imports remain supported during the transition. See [Migration from ARGUS](docs/development/migration-from-argus.md).

## Why Zwaan?

Consumer GPUs (4–8 GB VRAM) sit awkwardly between small models that fit easily and large MoE or long-context models that stall over PCIe or crash with OOM. Zwaan focuses on three concrete engineering problems:

- **Dynamic hardware-aware execution planning:** Inspects GGUF metadata, physical GPU topology (PCI bus deduplication across CUDA/Vulkan), host RAM, swap, cgroup limits, and Linux PSI before allocating memory — rejecting impossible plans with explicit budget reasons instead of crashing mid-load.
- **Native execution control:** Owns its public C99 ABI ([`include/zwaan_engine.h`](include/zwaan_engine.h)), GGUF loader, buffer pool, KV cache, BPE tokenizer, and execution lifecycle over a swappable GGML compute substrate — running native models with zero `libllama` dependency.
- **Heterogeneous low-VRAM memory optimizations:** Layer-major double-buffered MoE prefill (P3), dynamic host RAM residency control, and tiered host/GPU KV placement for large models on constrained GPUs.

## Quick Start

### 1. Build the Rust CLI & Daemon (`zwaan`, `zwaand`)

```bash
git clone https://github.com/zwaan-labs/zwaan-inference.git
cd zwaan-inference
cargo build --manifest-path rust/Cargo.toml --release --bins
```

Or install into `~/.local/bin` (add `--with-legacy-aliases` for `argus`/`argusd` symlinks):

```bash
./scripts/install_zwaan.sh
```

### 2. Inspect a GGUF Model & Preview Hardware Placement

```bash
zwaan plan --model /path/to/model.gguf
```

### 3. Run Native In-Process Inference (Zero `libllama`, Qwen2 Dense)

Build `libzwaan_native_{core,runtime,engine}.so` (see [Building from Source](docs/installation/building-from-source.md)), then run:

```bash
zwaan chat --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

### 4. Start the OpenAI-Compatible Daemon (`zwaand`)

```bash
zwaan start --model /path/to/model.gguf --num-ctx auto
```

Or connect from Python with zero third-party runtime dependencies:

```python
from zwaan import ZwaanClient

client = ZwaanClient("http://127.0.0.1:8090")
for ev in client.chat_stream([{"role": "user", "content": "Explain KV cache paging in 3 sentences."}]):
    if ev.event == "token":
        print(ev.data["text"], end="", flush=True)
```

## Supported Architectures

| Architecture / Family | Native Engine (`libzwaan_native_engine`) | Reference Adapter (`llama.cpp` transition) | Notes |
| --- | --- | --- | --- |
| **Qwen2 Dense** (`F16`, `Q4_0`, `Q4_K_M`) | **Supported (`VERIFIED`)** | Supported | First native vertical slice; bit-exact verified on `Qwen2.5-0.5B-Instruct` |
| **Gemma 4 Dense / MoE** (`26B`, `E4B`) | Planned (G4+) | **Supported (`VERIFIED`)** | Includes P3 layer-major prefill and S1/K1 KV tiers |
| **Qwen4 Hybrid MoE** (`35B-A3B`, DeltaNet + QSA + PLE) | Planned (G4+) | **Supported (`VERIFIED`)** | Lazy PLE tables + QSA GPU indexer; Qwen4 auto-P3 opt-in |
| **Dense / MoE / SSM / Embedding GGUFs** | Planned (G4+) | Supported | Broad GGUF coverage via temporary reference backend |

> Native execution never silently falls back to the reference backend. Unsupported architectures return `ZWAAN_STATUS_UNSUPPORTED` with an explicit diagnostic message.

## Hardware Support Matrix

| Hardware / Backend | Status | Verification Scope |
| --- | --- | --- |
| **NVIDIA CUDA (RTX 3050 Ti 4 GB, SM 8.6)** | **Supported (`VERIFIED`)** | Primary dev/test GPU; native Qwen2 + reference Gemma-4 / Qwen4 |
| **NVIDIA CUDA (T4 / L4 / A100)** | **Supported (`VERIFIED`)** | Verified via reference backend & Colab profiling runs |
| **CPU x86_64 (Linux, AVX2)** | **Supported (`VERIFIED`)** | Native GGUF loader, tokenizer, Qwen2 CPU execution, Rust CI |
| **Intel Integrated GPU (Vulkan UMA)** | **Experimental (`VERIFIED` discovery)** | UMA classification & PCI dedup verified; P3/S1 RAM->RAM copies disabled |
| **AMD ROCm / HIP** | **Compile-only (`NOT TESTED` on hardware)** | Compiles via HIP shim; physical MI300X/RDNA validation pending |
| **NVIDIA Blackwell (SM 10.0/12.0)** | **`NOT TESTED`** | No physical hardware access yet |
| **Apple Silicon (Metal)** | **`NOT TESTED`** | Backend enum reserved; macOS/Metal not yet tested |

See [Hardware Compatibility](docs/hardware/compatibility.md) for detailed driver, memory, and regime notes.

## Performance Highlights

Zwaan reports **Native Engine**, **Patched Reference Engine**, and **Vanilla Upstream `llama.cpp`** results strictly separately, keeping warm vs. cold cache regimes distinct. All numbers below are measured on **RTX 3050 Ti Laptop GPU (4 GB VRAM, SM 8.6), 32 GiB RAM, Linux x86_64**.

### 1. Native Engine vs. Vanilla Upstream `llama.cpp` (`1579b02`) — `Qwen2.5-0.5B-Instruct` (`VERIFIED`)

Matched 3-arm comparison (`ngl=99`, `F16` KV, `256` prompt / `64` decode tokens, 3 trials/arm). Raw data: [`p0_baseline_matched.json`](docs/measurements/g3p-perf-sprint/p0_baseline_matched.json).

| Workload (Cache State) | Metric | Vanilla `llama.cpp` | Patched Reference | Zwaan Native (`0` `libllama`) |
| --- | --- | ---: | ---: | ---: |
| `Q4_0` `256p/64d` (warm) | Model load (median) | `1,509.7 ms` | `1,474.4 ms` | **`255.6 ms`** (`5.9×`) |
| `Q4_0` `256p/64d` (warm) | Prefill / Decode | `6,563.9` / `279.6 tok/s` | `6,374.4` / `289.7 tok/s` | **`6,609.5`** / **`284.5 tok/s`** |
| `Q4_K_M` `256p/64d` (warm) | Model load (median) | `1,453.3 ms` | `586.7 ms` | **`310.9 ms`** (`4.7×`) |
| `Q4_K_M` `256p/64d` (warm) | Prefill / Decode | `3,652.7` / `256.8 tok/s` | `3,103.3` / `251.4 tok/s` | `3,192.3` / `247.8 tok/s` |
| `Q4_K_M` `256p/64d` (**cold** disk) | Model load / Prefill | `1,610.3 ms` / `3,001.3 tok/s` | `1,501.6 ms` / `2,393.8 tok/s` | `1,461.7 ms` / `1,188.4 tok/s` |

*Scope disclosure:* These native results apply **only to `Qwen2.5-0.5B-Instruct`** (`801/801` stages and `72/72` KV layers `0.00e+00` bit-exact, `22/22` tokenizer parity; see [`g3-final-report.md`](docs/measurements/g3-native-inference/g3-final-report.md)). Warm load speedups do not transfer 1:1 to cold disk reads, and cold prefill / Q4_K_M optimization is actively under investigation.

### 2. Low-VRAM Heterogeneous MoE Prefill (Patched Reference Engine — Paired Same-Binary A/B, `VERIFIED`)

These results compare **P3 OFF (batch-major) vs. P3 ON (layer-major)** on the **same patched reference binary** — they are **not** a comparison against vanilla upstream `llama.cpp`. Raw ledger: [`g0-paired-verification.md`](docs/measurements/g0-correctness-and-safety/g0-paired-verification.md).

| Model & Config (4 GB VRAM) | Cache State | P3 OFF (Batch-Major) | P3 ON (Layer-Major Auto) | Warm Decode | Peak VRAM | Parity |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Gemma-4-26B` `Q4_0`, `32K Q8_0` KV, `7,466p` | Warm | `115.52 s` (`64.7 tok/s`) | **`10.44 s`** (`715.7 tok/s`, **`11.07×`**) | `19.76–20.97 tok/s` | `2,924 MiB` | `5/5` hash match |
| `Qwen4-35B-A3B` `Q4_K_M`, `16K Q8_0` GPU KV, `7,390p` | Warm | `59.17 s` (`125.0 tok/s`) | **`21.62 s`**\* (`342.0 tok/s`, **`2.74×`**) | `18.52–19.66 tok/s` | `3,594 MiB` | `7/7` hash match |
| `Qwen4-35B-A3B` `Q4_K_M`, `16K Q8_0` GPU KV, `7,390p` | **Cold** | `78.23 s` (`94.5 tok/s`) | **`42.23 s`** (`175.1 tok/s`, **`1.85×`**) | `21.10 tok/s` | `3,594 MiB` | Exact match |

*\*1 of 3 warm Qwen4 P3 trials hit a `35.62 s` outlier due to a desktop swap event (`+445.9 MiB` swap delta); Qwen4 P3 stays opt-in until tight-RAM stress validation completes.*

## Architecture

```mermaid
flowchart TD
    subgraph Consumers["Consumer Interfaces"]
        CLI["zwaan CLI"]
        DAEMON["zwaand Daemon (OpenAI /v1/* + SSE)"]
        PY["zwaan Python SDK (stdlib-only)"]
        CABI["C99 Public ABI (include/zwaan_engine.h)"]
    end

    subgraph ControlPlane["Rust Control Plane (rust/)"]
        HW["Hardware Discovery (PCI dedup, VRAM/RAM/PSI/cgroup)"]
        PLAN["Execution & Memory Planner"]
        FFI["Safe RAII FFI Bridge (Send + !Sync)"]
        HW --> PLAN --> FFI
    end

    subgraph NativeEngine["Zwaan Native Engine (ZERO libllama)"]
        NABI["libzwaan_native_engine.so (35 C ABI symbols)"]
        NRT["libzwaan_native_runtime.so (Graph, KV, Tokenizer)"]
        NCORE["libzwaan_native_core.so (GGUF Loader, BufferPool, Residency)"]
        NABI --> NRT --> NCORE
    end

    subgraph Reference["Temporary Reference Adapter"]
        REF["libzwaan_engine.so / llama-server (Transition Oracle)"]
    end

    subgraph Substrate["Swappable Compute Substrate"]
        GGML["libggml (CUDA / CPU / Vulkan / HIP)"]
    end

    CLI --> ControlPlane
    DAEMON --> ControlPlane
    PY --> DAEMON
    CABI --> NABI
    FFI -->|"--engine-backend native"| NABI
    FFI -.->|"--engine-backend reference"| REF
    NRT --> GGML
    NCORE --> GGML
    REF --> GGML
```

See [Architecture Overview](docs/architecture/overview.md) and [Memory Planning](docs/architecture/memory-planning.md).

## Native vs. Reference Execution

Execution **transport** (`--engine subprocess|inprocess`) and engine **implementation** (`--engine-backend reference|native`) are strictly orthogonal:

| Mode | Flags | `libllama` Used? | Intended Role |
| --- | --- | --- | --- |
| **Native In-Process** | `--engine inprocess --engine-backend native` | **No** (verified by `readelf`/`ldd`/`nm`) | Independent Zwaan runtime (currently Qwen2 dense; expanding in G4+) |
| **Reference In-Process** | `--engine inprocess --engine-backend reference` | Yes (`libzwaan_engine.so`) | Direct C ABI transition path & differential oracle |
| **Reference Subprocess** *(current default)* | `--engine subprocess --engine-backend reference` | Yes (`llama-server`) | Broad architecture coverage while native parity matures |

## Benchmark Methodology

- Cold (dropped page cache) and warm (RAM-resident page cache) trials are always run and reported separately.
- Multi-trial runs report median, range, and outliers (outliers are never silently discarded).
- Numerical correctness (layer-level diff, KV state comparison, output hash, and tokenizer parity) gates every performance claim.
- Details: [Benchmark Methodology](docs/benchmarks/methodology.md) and [`docs/measurements/`](docs/measurements/README.md).

## Installation and Development

See [Building from Source](docs/installation/building-from-source.md) for:
- Native-only builds (`-DZWAAN_BUILD_REFERENCE=OFF`, zero `libllama` required)
- Temporary reference backend builds (`llama.cpp` pinned revision `1579b02545274244eb159d204218d8dfab37baf0`)
- Rust control plane & Python SDK editable installs (`pip install -e .`)
- Running tests: [Testing Guide](docs/development/testing.md)

## Documentation

- [Quickstart Guide](docs/getting-started/quickstart.md) · [Troubleshooting](docs/getting-started/troubleshooting.md)
- [Building from Source](docs/installation/building-from-source.md)
- [Architecture Overview](docs/architecture/overview.md) · [Memory Planning](docs/architecture/memory-planning.md)
- [Public C99 ABI Reference](docs/api/c-abi.md)
- [Hardware Compatibility Matrix](docs/hardware/compatibility.md)
- [Benchmark Methodology](docs/benchmarks/methodology.md)
- [Migration from ARGUS](docs/development/migration-from-argus.md) · [v3.0.0 Release Strategy](docs/roadmap/release-strategy-v3.md)
- [RFC Template](docs/rfc/0000-template.md)

## Roadmap

- **G0–G3 (Completed):** Correctness/safety gates, backend-independent C99 ABI, native GGUF loader & buffer pool, first zero-`libllama` native inference on Qwen2 dense (`F16`/`Q4_0`/`Q4_K_M`).
- **G3-P (In Progress):** Native prefill/decode performance parity against vanilla upstream `llama.cpp` and quantized KV quality (Walsh-Hadamard rotation).
- **G4 (Planned):** Native MoE & hybrid architecture support (Gemma 4, Qwen4) and native P3 layer-major streaming.
- **G5 (Planned):** Full removal of `llama.cpp` from production builds.

*Future Zwaan Labs ecosystem concepts* (not active repositories yet): `Feather` (quantization), `Wing` (hardware kernels), `Beak` (tokenization/sampling), `Nest` (model storage), `Flock` (distributed), `Pond` (benchmarking), `Glide` (serving), `Cygnet` (edge). Components will only be extracted if reuse and maintenance justify separation.

## Contributing

Contributions, hardware reports, and reproducible benchmarks are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [GOVERNANCE.md](GOVERNANCE.md).

Community discussions live on [GitHub Discussions](https://github.com/zwaan-labs/zwaan-inference/discussions):
[Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) ·
[Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) ·
[Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) ·
[Contributor Coordination](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/contributor-coordination) ·
[Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features) ·
[Roadmap](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/roadmap) ·
[Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a).

## Acknowledgements

Zwaan Inference uses [GGML](https://github.com/ggml-org/ggml) as a swappable compute substrate and retains [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) compatibility. [llama.cpp](https://github.com/ggml-org/llama.cpp) serves as our temporary reference implementation and differential correctness oracle during native migration.

## License

Licensed under the [Apache License 2.0](LICENSE).
