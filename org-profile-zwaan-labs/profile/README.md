<div align="center">

<img src="https://raw.githubusercontent.com/zwaan-labs/.github/main/assets/branding/zwaan.png" width="144" alt="Zwaan Labs swan mascot">

# Zwaan Labs

**Open-source AI systems, inference engines, and hardware-aware computing.**

</div>

---

## Mission

Develop efficient, accessible, and hardware-aware AI systems through open-source engineering.

## Current Projects

- **[zwaan-inference](https://github.com/zwaan-labs/zwaan-inference)** — Hardware-adaptive LLM inference engine built with Rust, C++, and CUDA (formerly ARGUS). Current stable releases are in the `v2.x` line; the native zero-`libllama` `v3.0` engine architecture (C99 ABI, native GGUF loader, and native Qwen2 runtime) is in **active development** (not yet released).

*(Future ecosystem concepts are documented in the project roadmap and will only become standalone repositories when real reuse and maintenance justify separation.)*

## Technical Focus

- **Hardware-aware runtime planning:** Dynamic discovery across discrete GPUs, integrated UMA devices, CPU topology, cgroup limits, and Linux memory pressure.
- **Native execution independence:** Backend-independent C99 ABI, GGUF compatibility, and swappable compute substrates without locking execution policy to a third-party runtime.
- **Reproducible systems benchmarking:** Strict separation of cold vs. warm runs, paired differential correctness gates, and transparent outlier reporting.

## Contributing & Hardware Benchmarking

Zwaan Labs is an independent, founder-maintained open-source effort — contributions, code reviews, and real-world hardware reports are welcome:

- Read [CONTRIBUTING.md](https://github.com/zwaan-labs/.github/blob/main/CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](https://github.com/zwaan-labs/.github/blob/main/CODE_OF_CONDUCT.md).
- Share anonymized hardware profiles and benchmark results in [zwaan-inference Issues](https://github.com/zwaan-labs/zwaan-inference/issues) or [Discussions](https://github.com/zwaan-labs/zwaan-inference/discussions).

## Community & Security

- **Repository:** [github.com/zwaan-labs/zwaan-inference](https://github.com/zwaan-labs/zwaan-inference)
- **Discussions:** [github.com/zwaan-labs/zwaan-inference/discussions](https://github.com/zwaan-labs/zwaan-inference/discussions)
- **Security:** See [SECURITY.md](https://github.com/zwaan-labs/.github/blob/main/SECURITY.md) — never report vulnerabilities via public issues.
