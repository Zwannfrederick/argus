# Benchmark Methodology

Zwaan applies strict evidence rules before citing any latency, throughput, or memory improvement.

## Core Principles

1. **Separate Execution Tracks:**
   - **Zwaan Native Engine** (`libzwaan_native_engine.so`, zero `libllama`)
   - **Patched Reference Engine** (`libzwaan_engine.so` / patched `llama-server`)
   - **Vanilla Upstream `llama.cpp`** (unpatched pinned revision)
   Never present a patched-internal A/B test as a vanilla upstream comparison.
2. **Matched vs. Best-Supported Configurations:**
   - *Matched:* identical model SHA256, prompt token IDs, KV dtype, context, `ngl`, threads, batch/ubatch, and sampling.
   - *Best-supported:* each engine uses its strongest verified configuration under the same hardware and quality gate.
3. **Cold vs. Warm Isolation:**
   - Always measure cold page-cache (after file eviction) and warm RAM-resident runs separately.
   - Never divide a cold baseline by a warm candidate.
4. **Statistical Honesty:**
   - Run at least 3 paired or ABBA-balanced trials per arm.
   - Report median, min, max, stdev/CV, and **disclose every outlier** (e.g., thermal throttling or desktop swap events).
5. **Correctness Gates Performance:**
   - Logits parity, greedy output hash, KV state comparison, and tokenizer parity must pass before recording a speedup.
6. **Epistemic Tagging:**
   - Every reported result is tagged `VERIFIED` (measured directly with raw JSON/log artifact), `INFERRED`, `HYPOTHESIS`, or `NOT TESTED`.

## Raw Evidence Ledger

All historical ARGUS and current Zwaan measurement artifacts live under [`docs/measurements/`](../measurements/README.md). Historical JSON logs are preserved unmodified for reproducibility.
