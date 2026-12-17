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
| Linux `x86_64` native Rust binaries (`zwaan`, `zwaand`, legacy aliases `argus`, `argusd`) | Linux `x86_64` glibc | Windows, macOS, Linux ARM64 (not claimed until built & tested in CI) |
| Native C++ shared libraries (`libzwaan_native_{core,runtime,engine}.so`) | Linux `x86_64` CPU (CI-verified); Linux `x86_64` CUDA SM 8.6 (locally verified) | ROCm/HIP physical hardware, Apple Metal, Windows MSVC (NOT shipped as binaries until verified) |
| Python sdist & pure-Python wheel (`zwaan-inference`) | Python `>= 3.10`, platform-independent pure stdlib client | — |
| SPDX / CycloneDX SBOM | Generated from `rust/Cargo.lock` + `pyproject.toml` where tooling available | — |
| Release Notes & Migration Guide | `CHANGELOG.md` + `docs/development/migration-from-argus.md` | — |

**Strict honesty rule:** Release assets will NEVER advertise prebuilt binaries for macOS, Windows, ROCm, or ARM64 until CI builds and tests those targets.

---

## 3. Package Registry Ownership & Trusted Publishing Checklist

Live HTTP availability probes executed on `2026-12-17` (`VERIFIED`):

| Registry | Target Name | Probe Status (2026-12-17) | Notes |
|---|---|---|---|
| **PyPI** | `zwaan-inference` | HTTP `404` (available) | Not reserved until first maintainer upload or PyPI Trusted Publishing setup |
| **PyPI** | `argus-cache` | HTTP `200` (existing legacy) | Publish final `v2.6.x` / transition notice pointing users to `pip install zwaan-inference` |
| **crates.io** | `zwaan-core`, `zwaan-cli`, `zwaand` | HTTP `404` (available) | Verify availability again immediately prior to first `cargo publish` |

### PyPI Trusted Publishing Migration (OIDC — Zero Long-Lived Tokens)
1. Configure a Pending Publisher on PyPI for project **`zwaan-inference`**:
   - Owner: `zwaan-labs`
   - Repository: `zwaan-inference`
   - Workflow filename: `release.yml` (to be added prior to `v3.0.0-alpha.1`)
   - Environment: `pypi-release` (protected deployment environment with maintainer approval)
2. Retire any legacy token-based `PYPI_API_TOKEN` flow (note: never store tokens in repository files).
3. On legacy `argus-cache`, publish one final compatibility release or deprecation notice on PyPI directing new users to `zwaan-inference` while leaving `argus-cache` installable for pinned `v2.x` scripts.

---

## 4. Artifact Integrity & Checksums

Every release workflow will emit:
- `SHA256SUMS` covering all uploaded tarballs, shared libraries, wheels, and sdists.
- GitHub Artifact Attestations (`actions/attest-build-provenance`, pinned by SHA) when publishing official `v3.0.0` tags.
- `cargo audit` + `cargo deny` pass gate before tag promotion.
