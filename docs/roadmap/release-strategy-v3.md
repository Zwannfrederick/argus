# Zwaan Inference Release & Packaging Strategy (`0.1.0-alpha.1` -> `1.0.0`)

> **Status:** Proposed engineering roadmap. **No `v0.1.0-alpha.1` tag, GitHub Release, PyPI upload, or crates.io publish has been executed yet.**

## 1. Versioning & History Continuity (`ARGUS 2.6.0` -> `Zwaan 0.1.0-alpha.1`)

- Zwaan Inference follows **Semantic Versioning 2.0.0** on its own independent product line starting at **`0.1.0-alpha.1`** (Git tag `v0.1.0-alpha.1`, Rust `0.1.0-alpha.1`, PyPI `0.1.0a1`).
- All existing `v0.5.0`–`v2.6.0` tags and GitHub Releases from the ARGUS era remain preserved unchanged (never deleted or rewritten).
- Binary C ABI compatibility (`ZWAAN_ENGINE_ABI_VERSION = 1u`, SONAME `1.0.0`) is strictly decoupled from product release versions.

### Staged Pre-Release Progression

| Stage | Tag | Gate Criteria |
|---|---|---|
| **Alpha 1** | `v0.1.0-alpha.1` | `oss/zwaan-foundation` + `G3-P` merged into `main`; repo renamed `zwaan-labs/zwaan-inference`; Fast PR CI + Native Independence + `manylinux_2_28` Native Wheel CI green; `zwaan`/`zwaand` binaries + `zwaan_engine.h` + `zwaan` Python package tested |
| **Beta 1** | `v0.1.0-beta.1` | G4 multi-architecture native runtime (`Gemma-4`, `Qwen4-35B`, stochastic sampling) differential-verified; hardware smoke tests across CUDA + CPU + Vulkan; migration docs verified by clean-room install |
| **RC 1** | `v0.1.0-rc.1` | ABI freeze (`ZWAAN_ENGINE_ABI_VERSION = 1`), zero P0/P1 regressions, full security & license audit (`cargo audit`, `cargo deny`), release checklist dry-run |
| **GA** | `v0.1.0` / `v1.0.0` | Production release with checksums, SBOM, migration guide, and signed tags |

---

## 2. Planned Release Artifacts & Honest Platform Boundaries

| Artifact | Supported Platforms (`VERIFIED`) | Unsupported / Pending (`NOT TESTED`) |
|---|---|---|
| Source tarball + `SHA256SUMS` | All POSIX platforms | — |
| Linux `x86_64` native wheel (`zwaan-inference`, `manylinux_2_28_x86_64`, CPU AVX2, `ZERO libllama`) | Linux `x86_64` glibc `>= 2.28` (`NativeEngine` + `ZwaanClient` + `zwaan`/`zwaand` + `libzwaan_native_*` + `libggml` MIT) | Windows, macOS, Linux ARM64, ROCm, Metal (unsupported for prebuilt native binaries; sdist installs pure-Python `ZwaanClient` SDK only) |
| Linux `x86_64` CUDA native wheel (`--variant cuda`) | Linux `x86_64` NVIDIA CUDA (built locally or via GitHub Releases; links user's CUDA runtime without redistributing NVIDIA proprietary libs) | AMD ROCm/HIP physical hardware, Apple Metal, NVIDIA Blackwell, Windows MSVC (`NOT TESTED`) |
| Python sdist (`zwaan-inference`) | Python `>= 3.10`, zero runtime dependencies (`ZwaanClient` HTTP/SSE SDK) | — |
| SPDX / CycloneDX SBOM | Generated from `rust/Cargo.lock` + `pyproject.toml` where tooling available | — |
| Release Notes & Migration Guide | `CHANGELOG.md` + `docs/development/migration-from-argus.md` | — |

**Strict honesty rule:** Release assets will NEVER advertise prebuilt binaries for macOS, Windows, ROCm, or ARM64 until CI builds and tests those targets.

---

## 3. Package Registry Ownership & Trusted Publishing Checklist

Live HTTP availability probes executed on `2026-12-17` (`VERIFIED`):

| Registry | Target Name | Probe Status (2026-12-17) | Notes |
|---|---|---|---|
| **PyPI** | `zwaan-inference` | Pending Trusted Publisher configured (`2026-12-17`) | OIDC workflow `.github/workflows/publish-pypi.yml` + environment `pypi` |
| **PyPI** | `zwaan-inference-cuda` | HTTP `404` (available — pending Trusted Publisher setup) | Disjoint CUDA 12 plugin wheel via `.github/workflows/publish-pypi.yml` + distinct environment `pypi-cuda` (`nvidia-cuda-runtime-cu12` / `nvidia-cublas-cu12` external runtime deps) |
| **PyPI** | `argus-cache` | Legacy ARGUS v2.x package (not maintained under Zwaan `0.1.0+`) | No `argus_cache` backward-compatibility shim shipped in `zwaan-inference` |
| **crates.io** | `zwaan-core`, `zwaan-cli`, `zwaand` | HTTP `404` (available) | Verify availability again immediately prior to first `cargo publish` |

### PyPI Trusted Publishing (OIDC — Zero Long-Lived Tokens)
PyPI requires unique `(owner, repository, workflow, environment)` tuples per Pending Trusted Publisher, so each distribution publishes from its own isolated job and GitHub Environment:
1. Register Pending Trusted Publishers on PyPI for **both** distributions:
   - **`zwaan-inference`** (already configured): Owner `zwaan-labs`, Repo `zwaan-inference`, Workflow `publish-pypi.yml`, Environment **`pypi`**
   - **`zwaan-inference-cuda`** (register before enabling PyPI `[cuda]` extra): Owner `zwaan-labs`, Repo `zwaan-inference`, Workflow `publish-pypi.yml`, Environment **`pypi-cuda`**
2. Create both GitHub Deployment Environments (`pypi` and `pypi-cuda`) under Repository Settings -> Environments. Zero long-lived API tokens (`PYPI_API_TOKEN` is never configured or referenced).
3. Publishing triggers on `release: types: [published]` after cross-ecosystem version parity (`Python` / `Rust` / `CMake` / `C ABI` / `[cuda]` extra), `twine check --strict`, `manylinux_2_28` glibc verification, and clean-venv dual-package overlap/uninstall checks pass. Each publish job downloads and uploads strictly its own distribution artifacts (`pypi-dist-cpu` vs. `pypi-dist-cuda`).

---

## 4. Artifact Integrity & Checksums

Every release workflow will emit:
- `SHA256SUMS` covering all uploaded tarballs, shared libraries, wheels, and sdists.
- GitHub Artifact Attestations (`actions/attest-build-provenance`, pinned by SHA) when publishing official `v3.0.0` tags.
- `cargo audit` + `cargo deny` pass gate before tag promotion.
