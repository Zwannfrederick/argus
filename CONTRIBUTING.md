# Contributing to Zwaan Inference

Thank you for your interest in contributing to Zwaan Inference. This repository prioritizes small, measurable, well-tested changes over speculative abstractions.

## Engineering Principles

- **Minimum intervention and abstraction:** Solve the concrete problem cleanly; avoid wrapper layers, plugin frameworks, or hardcoded model/GPU name heuristics.
- **Correctness and resource safety first:** Never trade numerical integrity, memory safety, or cancellation rollback for speed.
- **Measure before optimizing:** Performance PRs must include reproducible before/after benchmarks, separating cold vs. warm runs and disclosing outliers.
- **Preserve native independence:** Do not introduce new `llama_*` or `ggml_*` types into `include/zwaan_engine.h` or link `libllama` into `libzwaan_native_*`.

## Getting Started

1. Fork `zwaan-labs/zwaan-inference` and create a descriptive branch from `main`.
2. Build and test locally (see [Testing Guide](docs/development/testing.md)):
   ```bash
   cargo test --manifest-path rust/Cargo.toml --workspace
   python3 -m pytest -q tests/test_import_hygiene.py tests/test_python_client.py tests/test_pr_policy.py
   cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o /tmp/test_zwaan_c99_abi && /tmp/test_zwaan_c99_abi
   ```
3. Keep commits atomic using [Conventional Commits](https://www.conventionalcommits.org/) (`feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `chore`, `ci`).

## Pull Request Policy & Review Expectations

- **Focused PRs:** Aim to keep meaningful code changes concise (guidance triggers at >500 meaningful lines; >1,000 lines should usually be split unless justified).
- **Concurrent PR guidance (never auto-closed):** To keep review throughput healthy for a small maintainer team, new contributors are asked to keep up to **2** active open PRs (returning merged contributors: up to **3**; PRs marked `status: blocked` or `status: on hold` are excluded). Exceeding this limit adds a gentle `status: over-pr-limit` label and a single explanatory comment — PRs are never automatically closed.
- **AI-assisted contributions:** AI tools are welcome, provided you fully understand every line you submit, ran the tests yourself, and disclose material AI assistance in the PR checklist. Unverified or spam PRs will be closed.
- **Architecture & ABI changes:** Open an Architecture RFC issue ([`docs/rfc/0000-template.md`](docs/rfc/0000-template.md)) before changing `include/zwaan_engine.h`, adding dependencies, or introducing major subsystems.

## Hardware & Benchmark Reports

Even without writing code, hardware reports on GPUs/CPUs we do not own directly are highly valuable. Run `zwaan bench --hardware-only --markdown` and open a **Hardware Compatibility Report** issue.
