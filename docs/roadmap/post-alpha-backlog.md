# Post-Alpha Backlog (`v0.1.0-beta.1` / G4+)

> **Feature Freeze Notice:** All items below are explicitly deferred out of `v0.1.0-alpha.1` to keep the first public Zwaan Inference alpha focused on correctness, packaging, installation reliability, and documentation clarity.

## 1. Native Engine Expansion (G4)
- **Stochastic native sampling:** temperature, `top_k`, `top_p`, `min_p`, repetition penalty, deterministic RNG seeding in `libzwaan_native_runtime`.
- **Multi-architecture native graphs:** Gemma 4 dense/MoE (`26B`, `E4B`), Qwen4 hybrid (`35B-A3B` DeltaNet + QSA + PLE), Llama/Mistral dense families.
- **Native P3 layer-major streaming & S1/K1 KV tiers:** port verified low-VRAM MoE streaming directly into `libzwaan_native_runtime` without `libllama`.
- **First-call prefill latency:** reduce single-shot cuBLAS/VMM warmup (`~4–14 ms`) and evaluate optional `token_embd` pre-touch for cold-disk prefill.
- **`Q4_0` KV cache quality research:** investigate small-model (`0.5B`) quantization drift beyond Walsh-Hadamard rotation before considering non-experimental promotion.

## 2. Packaging & Platform Distribution
- **Multi-arch CUDA wheel distribution:** host Linux `x86_64` CUDA (`SM 75;80;86;89`, CUDA 12.x) wheels via GitHub Releases / PEP 503 `--find-links` index (multi-arch `libggml-cuda.so` exceeds PyPI's default 100 MiB per-file limit).
- **GGML multi-variant CPU dispatch (`GGML_CPU_ALL_VARIANTS=ON`):** evaluate shipping SSE4.2 fallback alongside AVX2/AVX-512 plugins in the Linux `x86_64` PyPI wheel for older pre-Haswell CPUs.
- **Rust crate & package rename migration (`COMPLETED` on `refactor/zwaan-namespace-migration`):** renamed `argus-core` -> `zwaan-core`, `argus-cli` -> `zwaan-cli`, `argusd` -> `zwaand`, migrated native C++ files/namespaces to `zwaan_*`, and inverted `argus_*` C ABI compatibility into opt-in `argus_abi_compat.cpp`.
- **Additional OS/architecture targets:** Linux ARM64 (`aarch64`), Apple Silicon (macOS Metal), Windows MSVC (CPU + CUDA), and physical AMD ROCm/HIP MI300X/RDNA validation.

## 3. Native CLI / Benchmark Ergonomics
- **Native in-process benchmark mode in `zwaan bench --share`:** run anonymized hardware + `Qwen2.5` native benchmarks directly via `libzwaan_native_engine.so` without requiring `llama-server`.
- **Qwen4 P3 tight-RAM swap-pressure stress validation:** close the `1/3` warm swap-outlier risk on the legacy reference path before changing Qwen4 P3 default.
- **Full `llama.cpp` removal (G5):** retire temporary `libzwaan_engine.so` / `integrations/llama.cpp/argus.patch` once G4 native parity covers all supported families.
