# Zwaan Namespace Migration & Remaining ARGUS Inventory

**Branch:** `refactor/zwaan-namespace-migration`
**Scope:** Complete source-level migration of active namespaces, build targets, crates, C/C++ symbols, runtime identifiers, CLI/daemon/OpenAI interfaces, Dockerfiles, scripts, CI workflows, and active documentation from `ARGUS`/`Argus`/`argus` to `Zwaan`/`zwaan`.

> **Preservation & Exclusion Boundaries:**
> - Historical benchmark logs and JSON artifacts under `docs/measurements/**`, historical `CHANGELOG.md` entries, `LICENSE`, `THIRD_PARTY_LICENSES.txt`, and `docs/releases/v0.1.0-alpha.1.md` are preserved unmodified.
> - Python SDK class names (`NativeEngine`, `NativeModel`, `NativeContext`, `NativeEngineError`, `ZwaanClient`, `ZwaanClientError`) remain unchanged per project API naming policy.
> - `integrations/llama.cpp/argus.patch` is preserved unmodified per repository contract.

---

## 1. Migrated Components

| Layer | Migrated Artifacts & Symbols |
| --- | --- |
| **Native C99 ABI (`include/`, `engine/`)** | Inverted ABI ownership: `engine/src/zwaan_native_abi_{lifecycle,exec}.cpp` and `llama_ref_{lifecycle,exec}.cpp` implement all 35 canonical `zwaan_*` symbols directly (`implementation_name = "zwaan_native"` / `"llama_ref_engine"`, `zwaan_status_name` returning `"ZWAAN_STATUS_*"`). Legacy `argus_*` compatibility moved to opt-in `engine/src/argus_abi_compat.cpp` (`-DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF` by default). |
| **Engine Decoupling (`engine/include_internal/`, `engine/src/`)** | Ported `zwaan_admission.h` and `zwaan_backend.h` into `engine/include_internal/`; removed `argus_cache/csrc` include paths from `zwaan_native_{core,runtime,abi}_objs`. Renamed `engine/include_internal/argus_*.h` and `engine/src/argus_*.{h,cpp}` to `zwaan_*.{h,cpp}`; migrated `namespace argus::native` -> `zwaan::native`, `ArgusBufferPool` -> `ZwaanBufferPool`, `ArgusTokenizer` -> `ZwaanTokenizer`, KV tensor names (`zwaan_k_cache-*`, `zwaan_v_cache-*`, `zwaan_kv_rot_{k,v}`), and `[ZWAAN]` log prefixes. |
| **Rust Workspace (`rust/`)** | Renamed workspace crates and directories: `argus-core` -> `zwaan-core`, `argus-cli` -> `zwaan-cli`, `argusd` -> `zwaand`; updated all `zwaan_core::` imports, `ZwaanError`, `ZwaanConfig`, `ZwaanEngineSymbols`, C ABI FFI (`zwaan_engine.h` / `auto_policy`), `zwaand.lock`, CLI `ZWAAN_API_TOKEN` / `ZWAAN_ENGINE_BACKEND` env precedence (with `ARGUS_*` fallback), and `zwaan bench --share` report metadata (`zwaan.hardware_report.v1`, `zwaan_version`, `zwaan_runtime`). |
| **Gateway HTTP / OpenAI API (`zwaand`)** | `GET /` emits `"engine": "zwaan"`; `GET /health` reports `"inprocess://libzwaan_engine"`; `GET /api/status` & `/api/profile` emit `"zwaan"`; OpenAI endpoints emit `"owned_by": "zwaan"` and `"chatcmpl-zwaan-*"` IDs; `/v1/chat/completions` and `/v1/completions` accept `"zwaan_routing"` (primary) alongside `"argus_routing"` (compatibility alias). |
| **C++ Tests, Tools & Benchmarks (`tests/cpp/`, `tools/`, `benchmarks/`)** | Renamed native C++ tests to `tests/cpp/test_zwaan_*.cpp` and `tools/diff_diag/zwaan_g3_native_diff.cpp`; updated native differential/independence/benchmark scripts (`run_g3_*.py`, `verify_g312_independence.py`, `benchmarks/*.py`). |
| **Docker, Scripts & CI (`docker/`, `scripts/`, `.github/`)** | Updated all 4 Dockerfiles (`WORKDIR /src/zwaan`, `/opt/zwaan/bin`, `zwaan`/`zwaand`, `ZWAAN_*`); renamed `argus_ctl.sh` -> `zwaan_ctl.sh`, `uninstall_argus.sh` -> `uninstall_zwaan.sh`, retired obsolete `install_argus.sh` & `argusd.service` (superseded by `install_zwaan.sh` & `zwaand.service`); updated `.github/labeler.yml` and `.github/workflows/{ci,nightly}.yml`. |

---

## 2. Inventory of Remaining `ARGUS` / `Argus` / `argus` References

Every remaining tracked path and code reference falls into one of four justified categories:

### A. Explicit Compatibility Interfaces & Transitional Fallbacks (Minimal, Documented)
- `include/argus_engine.h` & `engine/src/argus_abi_compat.cpp`: Deprecated C ABI v1 compatibility header and forwarding shim compiled only when `-DZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON`.
- `zwaan/native.py`, `engine/include_internal/zwaan_backend.h`, `engine/src/zwaan_qwen2_runner.cpp`: Primary `ZWAAN_*` env vars with documented `ARGUS_*` fallback (`ARGUS_NATIVE_ENGINE_LIB`, `ARGUS_DEVICE_PCI_BUS_ID`, `ARGUS_KV_ROT_DISABLE`, `ARGUS_NATIVE_GPU_ARGMAX`).
- `rust/crates/zwaan-core/src/{config,engine/ffi,engine/types,command/binary}.rs`, `rust/crates/zwaan-cli/src/main.rs`, `rust/crates/zwaand/src/{main,openai,openai_validate}.rs`, `scripts/*.sh`:
  - `ZWAAN_*` env vars primary with `ARGUS_*` fallback (`ARGUS_API_TOKEN`, `ARGUS_ENGINE_BACKEND`, `ARGUS_RUNTIME_DIR`, `ARGUS_LLAMA_SERVER`, etc.).
  - `~/.config/zwaan` primary with read-only legacy `~/.argus_runtime` fallback (`config.rs`).
  - `ZwaanEngineSymbols` resolves canonical `zwaan_*` symbols / `libzwaan_*` first, falling back to `argus_*` / `libargus_*` for legacy builds; `EngineImplementation::parse` accepts `"argus_native"` alias.
  - OpenAI `/v1/*` accepts `"argus_routing"` as a documented alias for `"zwaan_routing"`.
- `scripts/install_zwaan.sh` (`--with-legacy-aliases`) & `scripts/uninstall_zwaan.sh` & `scripts/install_systemd_service.sh`: Legacy symlink/systemd cleanup support.
- `tests/test_import_hygiene.py` & `.github/workflows/{ci,publish-pypi}.yml`: Explicit negative guard assertions ensuring legacy `argus_cache` Python module and `argus_*` symbols do not reappear.
- `tools/packaging/build_native_wheel.py`: ELF audit rejecting any `libargus` symbol/dependency inside wheels.
- `tools/github/{migrate_repository.py,config/repository.json}`: Repository migration utility (`zwaan-labs/argus` -> `zwaan-labs/zwaan-inference`).

### B. Coupled Reference Transition Adapter (`llama.cpp` `1579b02` + `argus.patch`)
- `integrations/llama.cpp/{argus.patch,README.md}` and `argus_cache/csrc/**` (24 files): Upstream `llama.cpp` patch contract (`-DARGUS_CORE_DIR=argus_cache/csrc`, `GET /props["argus"]`, `GET /argus/expert-stats`, `POST /argus/reset`, `argus_voc`, `ARGUS_AUTO`). Required while optional `ZWAAN_BUILD_REFERENCE=ON` / `llama-server` transition support remains active; zero compile/link dependency from `engine/` native targets.
- `engine/src/llama_ref_{internal.h,lifecycle.cpp,exec.cpp}` & `rust/crates/zwaan-core/src/command/{binary,mod}.rs`, `rust/crates/zwaand/src/{supervisor,chat_proxy,api_ops}.rs`: Reference `libllama` bridge and subprocess `llama-server` wire protocol (`llama_argus_*`, `ARGUS_AUTO` marker scan, `argus_build_fingerprint.json`, `GET /props["argus"]`).
- `tests/test_native_libargus.py`, `tests/cpp/test_{argus_*,ggml_*,llama_*}.cpp` (reference-patch C++ tests), `tools/diff_diag/{argus_diff_diag,argus_g3_ref_tokenize,argus_g3_ref_trace}.cpp`, `tools/bench/g1_fourway_native.cpp`, `scripts/{compare_kv_tiers,p3_local_qwen4_verify}.py`: Reference-backend test/oracle harnesses against `llama.cpp` + `argus.patch`.

### C. Historical Records Preserved Verbatim
- `CHANGELOG.md`, `docs/measurements/**`, `docs/releases/v0.1.0-alpha.1.md`, `docs/MIGRATION_v2.2.md`, `docs/PERF_RESEARCH_BACKLOG.md`, `docs/development/migration-from-argus.md`, historical roadmap/planning notes (`docs/plans/**`, `docs/roadmap/release-strategy-v3.md`, `docs/launch/PUBLIC_LAUNCH_DRAFTS.md`, `org-profile-zwaan-labs/profile/README.md`).
