# Zwaan Inference v3.0.0 Release & Packaging Strategy

> **Status:** Proposed engineering roadmap. **No `v3.0.0` tag, GitHub Release, PyPI upload, or crates.io publish has been executed yet.**

## 1. Versioning & History Continuity

- Zwaan Inference follows **Semantic Versioning 2.0.0**.
- All existing `v0.7.0`–`v2.6.0` tags and GitHub Releases from the ARGUS era remain preserved unchanged.
- The Zwaan rebranding, canonical `zwaan_engine.h` C ABI, and first `libllama`-independent native runtime justify a clean major version bump to **`v3.0.0`**.

### Staged Pre-Release Progression

| Stage | Tag | Gate Criteria |
|---|---|---|
| **Alpha 1** | `v3.0.0-alpha.1` | `oss/zwaan-foundation` + `G3-P` merged into `main`; repo renamed `zwaan-labs/zwaan-inference`; Fast PR CI + Native Independence CI green; `zwaan`/`zwaand` binaries + `zwaan_engine.h` + `zwaan` Python SDK tested |
| **Beta 1** | `v3.0.0-beta.1` | G4 multi-architecture native runtime (`Gemma-4`, `Qwen4-35B`, stochastic sampling) differential-verified; hardware smoke tests across CUDA + CPU + Vulkan; migration docs verified by clean-room install |
| **RC 1** | `v3.0.0-rc.1` | ABI freeze (`ZWAAN_ENGINE_ABI_VERSION = 1`), zero P0/P1 regressions, full security & license audit (`cargo audit`, `cargo deny`), release checklist dry-run |
| **GA** | `v3.0.0` | Production release with checksums, SBOM, migration guide, and signed tags |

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
| **PyPI** | `argus-cache` | Legacy v2.x package (not maintained in v3.0) | No `argus_cache` backward-compatibility shim shipped in `zwaan-inference` |
| **crates.io** | `zwaan-core`, `zwaan-cli`, `zwaand` | HTTP `404` (available) | Verify availability again immediately prior to first `cargo publish` |

### PyPI Trusted Publishing (OIDC — Zero Long-Lived Tokens)
1. Pending Publisher configured on PyPI for project **`zwaan-inference`**:
   - Owner: `zwaan-labs`
   - Repository: `zwaan-inference`
   - Workflow filename: `publish-pypi.yml` (`.github/workflows/publish-pypi.yml`)
   - Environment: `pypi` (protected GitHub deployment environment with maintainer approval)
2. Zero long-lived API tokens (`PYPI_API_TOKEN` is never configured or referenced).
3. Publishing triggers on `release: types: [published]` after tag-to-PEP-440 version check, `twine check --strict`, and clean-venv install verification pass.

---

## 4. Artifact Integrity & Checksums

Every release workflow will emit:
- `SHA256SUMS` covering all uploaded tarballs, shared libraries, wheels, and sdists.
- GitHub Artifact Attestations (`actions/attest-build-provenance`, pinned by SHA) when publishing official `v3.0.0` tags.
- `cargo audit` + `cargo deny` pass gate before tag promotion.
