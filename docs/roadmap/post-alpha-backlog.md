# Post-Alpha Backlog (`v0.1.0-beta.1` / G4+)

> **Feature Freeze Notice:** All items below are explicitly deferred out of `v0.1.0-alpha.1` to keep the first public Zwaan Inference alpha focused on correctness, packaging, installation reliability, and documentation clarity.

## 1. Native Engine Expansion (Z1 Completed in `alpha.3`; Z2+ / G4 Deferred)
- **Stochastic native sampling (`COMPLETED` in `v0.1.0-alpha.3` / Z1.0):** `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, independent per-sequence PCG32 RNG (`zwaan_seq_set_seed`), EOS/`stop_tokens` (`zwaan_sample_next_ex`), and streaming-safe UTF-8/`stop_sequences` filtering.
- **Native multi-sequence batched execution (`COMPLETED` in `v0.1.0-alpha.3` / Z1.1):** single-graph `zwaan_eval_batch`, explicit `(seq_id, pos)` KV ownership, transactional rollback, and `zwaan_seq_{create,destroy,reset}`.
- **Heterogeneous paged KV cache (`COMPLETED` in `v0.1.0-alpha.4` / Z2, opt-in):** generation-safe `BlockHandle`, `exec_pins`, exact `PrefixIdentity`, default tenant isolation (`"__private_seq_"` prefix reserved), full/partial-block COW, direct slab-row scatter (NOT block-table paged attention), explicit seq-to-seq `zwaan_seq_fork_prefix` (automatic cross-request prefix caching internal-only), strictly synchronous C ABI `zwaan_kv_migrate_seq` (`Gpu<->Host`), empirical Z2.4 boundary sweep with real-byte-flip controls, and additive C ABI v1 (`46` symbols) / SDK. Continuous batching remains deferred to **Z3**; contiguous `NativeKvCache` remains default.
- **Multi-architecture native graphs (Z4+ / G4):** Gemma 4 dense/MoE (`26B`, `E4B`), Qwen4 hybrid (`35B-A3B` DeltaNet + QSA + PLE), Llama/Mistral dense families.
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

## Permanent Legacy Retirement Policy

See [`docs/architecture/zwaan-legacy-retirement-policy.md`](../architecture/zwaan-legacy-retirement-policy.md) for the accepted maintainer architectural directive:

- **Zero new ARGUS compatibility:** Never add new `ARGUS_*` env fallbacks, shims, aliases, or identifiers; all new code uses canonical `zwaan_*` / `ZWAAN_*` exclusively.
- **Transitional retirement:** Existing ARGUS ABI shims, env/path/protocol fallbacks, `argus_cache/csrc`, `integrations/llama.cpp/argus.patch`, and `llama_ref_*` reference adapters are temporary and must be removed once dependencies are checked, independent reproducible correctness oracles replace reference validation, and regression/hardware gates pass.
- **Final target:** One canonical Zwaan C ABI, one independent native execution engine sharing infrastructure across model architectures, GGUF + GGML preserved, zero ARGUS compatibility layers, and zero `llama.cpp` runtime dependencies.

## Sprint 01 execution order

The [Sprint 00 audit](../development/sprint-00-audit.md) supersedes the pre-release assumptions about the current branch, package availability and verified hardware. The G4/G5 backlog above remains the migration plan. This sprint prioritizes correctness and evidence.

| Order | Work and dependency | Acceptance |
| --- | --- | --- |
| 1 | **P0 Z0** shared validation entry point over the existing C ABI and SDK, after Sprint 00 | Run clean CPU PyPI and candidate wheels plus a native-only build. JSON has source/artifact identity, hardware and outcomes. Hosted CI and Colab CLI use the same checks. Missing CUDA and failed remote jobs do not pass the GPU gate. |
| 2 | **P0 Z0.1** native Qwen2 retained KV, then reference hybrid regression | Compare identical logical prompt IDs, observed prefix boundaries, greedy IDs and numerical distributions. Demonstrate rejection of stale prefix state. Run F16 and Q8_0 independently, keep Q4_0 experimental. Add hybrid restart, bidirectional migration and quality only behind their corresponding capability gates. |
| 3 | **P0 Z0 benchmark** after parity is green | Extend the existing matched benchmark tooling with 200/2,000/8,000 prompt tokens, repeated trials, model/filesystem/KV state, prefill share, output-limit rate, and peak memory. Add concurrent cases as Z1 unlocks them. |
| 4 | **P0 Z1** native request execution | Per-request sampling reproducible at fixed seed and configuration. Independent state, lifecycle and logits remain correct across interleaved sequences, cancellation, rollback and context reuse. |
| 5 | **P1 Z2/Z3** after Z1 establishes ownership | Block accounting, COW and cancellation-safe reclamation pass in isolation. Migration and admission pass pressure and isolation tests. Empirical token-by-token cache reuse boundary discovery (nominal allocator granularity separated from actual reusable state; `F16`/`Q8_0` cold/warm cross-tier parity, first-divergence reporting, deliberate invalid-boundary fault injection, hybrid/recurrent boundary validation — never hardcode the externally reported `784`-token boundary; [Benny Labs feedback](https://huggingface.co/posts/bennylabs/641899361820795)). Scheduling reports fairness and goodput versus serial baseline at 1/4/8/16/32 clients within memory budget. |
| 6 | **P1 Z4/Z5/Z6** research in parallel with validation and bounded implementation after the relevant gates | Model metadata and differential vectors before new graphs (plus empirical recurrent/hybrid cache reuse boundary checks). Explainable `Z5` planner dry-run uses multi-threaded L3-exceeding DDR bandwidth curves, workload bytes accessed, cache residency, tensor reuse, and measurement uncertainty rather than raw single-thread BW or hardcoded ceilings. `Z6` dispatches execution-verified ISAs (`SIGILL` safety), evaluates `AVX2`/`AVX-512`/`VNNI`/`VBMI` & shared activation quant vs upstream GGML, physical-core scaling/affinity curves, and isolated PGO/LTO without creating a second CPU runtime. |
| 7 | **Z7 operational readiness**, then deeper **Z8/Z9** and ported MoE research as evidence allows | Soak tests cover backpressure, timeout, cancellation, isolation and metrics. `Z8` evaluates native ternary/BitNet formats, packed ternary weights, GGUF tokenizer/template macro correctness, and multi-chunk perplexity gates (`[REJECTED]`: implicit lossy LM-head requantization without explicit authorization & new quality proof; see [Project Zero Audit](../research/project-zero-cpu-inference.md)). Engine comparisons follow matched-SHA/alternating/cold-vs-warm reproducibility ([Nootxlm feedback](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039/6); external protocol & run sheet pending). |

[Z0.1 CUDA investigation](../development/z01-cuda-numerics.md) records the measured scope and next gate. Keep model expansion behind the correctness investigation.

## 4. Research Backlog & External Community Feedback (`Z2–Z8`, Do Not Implement During `alpha.3`)

- **`Z5` — Adaptive Execution Planner:**
  - Multi-threaded sustained DRAM bandwidth probing over working sets exceeding the relevant CPU cache hierarchy (`L3`+), plus thread-count scaling curves and model-specific bandwidth/execution cost estimation accounting for actual bytes accessed, cache residency, tensor reuse, and measurement uncertainty rather than hardcoded ceilings.
  - Investigate the measured discrepancy on Intel `i5-11300H` between Zwaan's single-thread `64 MiB` `measure_ddr_bandwidth_gbs()` (`19.9 GB/s`) and Project Zero's multi-threaded L3-exceeding `bw_probe.c` (`38.1–38.7 GB/s`), alongside empirical `62.1 tok/s` `Q4_K_M` (`469 MiB`) native CPU streaming.
- **`Z6` — CPU Kernel Dispatch & Execution Optimization (Preserve GGML Foundation):**
  - Execution-verified runtime ISA detection (`SIGILL`-guarded capability checks where hypervisors advertise unusable `CPUID` bits) and safe handling of unsupported instructions.
  - Evaluate `AVX2`, `AVX-512`, `VNNI`, `VBMI`, shared activation quantization, physical-core/affinity scaling, and isolated PGO/LTO against upstream `ggml-cpu` without introducing a second CPU runtime or hardcoding CPU models/thread counts.
- **`Z8` — Formats, Quantization & Quality Gates:**
  - Research native ternary/BitNet formats and packed ternary weights, GGUF metadata and tokenizer/chat-template macro correctness, and multi-chunk perplexity + task-quality regression gates ([Project Zero Audit](../research/project-zero-cpu-inference.md)).
  - **Rejected without separate authorization & quality evidence:** implicit or default lossy runtime LM-head requantization (`int4`/`int8`).
- **Community Attribution & Pending External Inputs:**
  - **Benny Labs (`Z2`/`Z4` correctness):** [Hugging Face post](https://huggingface.co/posts/bennylabs/641899361820795) — empirical token-by-token KV reuse boundary discovery, nominal allocator vs actual reusable state separation, `F16`/`Q8_0` cross-tier parity, first-divergence token/logit reporting, deliberate invalid-boundary fault injection, and hybrid/recurrent state validation (never hardcode `784`).
  - **Nootxlm (reproducible comparisons):** [Hugging Face thread](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039/6) — SHA256-pinned model/prompt fixtures, matched parameters, alternating execution order, controlled thermals, reboot-cold vs warm separation, sustained decode + idle-relative peak RSS/VRAM, and token-level first-divergence comparisons. *External protocol & run sheet recorded as pending input.*
  - **Shifu (CPU research):** [`shifulegend/project-zero`](https://github.com/shifulegend/project-zero) (`ebb87b1`, MIT) — source-level comparative CPU research; exploratory `i5-11300H` probes remain preliminary (`NOT` publication-ready superiority claims).
