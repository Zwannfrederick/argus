# Rust Contributor Tasks & *This Week in Rust* Eligibility Report

> **Status:** Prepared locally for maintainer review. **No external GitHub Issues or external `this-week-in-rust` PRs have been opened.**

---

## 1. *This Week in Rust* Call for Participation — Eligibility Audit (`2026-12-17`)

Verified against live `rust-lang/this-week-in-rust` documentation and editorial announcements:

- **`CFP - Projects` was officially discontinued in Issue #680 (published December 2, 2026; `rust-lang/this-week-in-rust#9074`)** because reviewing and curating individual project task PRs became unsustainable for the volunteer editors.
- **Implication for Zwaan Inference:** Do **not** submit a `CFP - Projects` pull request to `rust-lang/this-week-in-rust` — that section no longer accepts project issues.
- **Active *This Week in Rust* channels that remain eligible:**
  1. **`Updates from Rust Community`** — Accepts public, non-paywalled, human-authored technical engineering posts (e.g., an architecture deep dive on building a Rust control plane + zero-`libllama` C99 ABI / GGML inference runtime, or a `v0.1.0-alpha.1` release post once tagged). Unedited LLM-generated posts are discouraged.
  2. **`Crate of the Week`** — Eligible once `zwaan-core` / `zwaan-cli` / `zwaand` are renamed and published to `crates.io`.
  3. **`CFP - Events`** — Only for Rust-focused conferences/talks (not applicable to repo tasks).
- **Where to publish the 4 tasks below instead:** Open them directly on `zwaan-labs/zwaan-inference` GitHub Issues (`good first issue` / `help wanted`) and link them from [Discussions — Contributor Coordination](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/contributor-coordination). Zwaan Inference already meets all open-source contributor readiness baselines (OSI-approved `Apache-2.0` license, public issue tracker, `CONTRIBUTING.md`, `AI_POLICY.md`, `AGENTS.md`, difficulty labels).

---

## 2. Concrete, Independent Rust Contributor Tasks

Every task below addresses a verified gap in the current Rust workspace (`rust/crates/`).

### Task 1: Align CLI `clap` Environment Variables to `ZWAAN_*` Precedence (with Legacy `ARGUS_*` Fallback)

- **Problem:** `rust/crates/argus-core/src/config.rs` already resolves `ZWAAN_*` ahead of legacy `ARGUS_*` variables, but `clap` argument attributes in `rust/crates/argus-cli/src/cli.rs` (lines `103`, `197`, `210`, `302`, `308`) still bind directly to `env = "ARGUS_ENGINE_BACKEND"` and `env = "ARGUS_API_TOKEN"`. Users setting `ZWAAN_ENGINE_BACKEND=native` or `ZWAAN_API_TOKEN=...` on CLI subcommands (`start`, `chat`, `bench`, `profile`) currently have those env vars ignored by `clap`.
- **Motivation:** Consistent `ZWAAN_*` > `ARGUS_*` precedence across both config loading and CLI flags removes a surprising UX paper-cut during the ARGUS -> Zwaan migration.
- **Relevant files:**
  - `rust/crates/argus-cli/src/cli.rs`
  - `rust/crates/argus-cli/src/main.rs`
  - `rust/crates/argus-core/src/config.rs` (reference `zwaan_or_argus_env` helper pattern)
- **Expected behavior:** For every CLI flag currently backed by an `ARGUS_*` env var, resolve explicit CLI flag > `ZWAAN_*` env var > legacy `ARGUS_*` env var > config file default. Update help doc comments to name `ZWAAN_*` first.
- **Acceptance criteria:**
  - Setting `ZWAAN_ENGINE_BACKEND=native` works identically to `--engine-backend native` on `zwaan start` and `zwaan chat`.
  - Setting both `ZWAAN_API_TOKEN` and `ARGUS_API_TOKEN` selects `ZWAAN_API_TOKEN`.
  - Setting only legacy `ARGUS_*` continues to work unchanged.
  - Unit tests cover flag > `ZWAAN_*` > `ARGUS_*` precedence.
- **Testing instructions:**
  ```bash
  cargo test --manifest-path rust/Cargo.toml -p argus-cli
  cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
  ```
- **Difficulty:** `easy`
- **Suggested labels:** `good first issue`, `area: rust-cli`, `priority: medium`

---

### Task 2: Add Native Engine & CUDA Plugin Diagnostics to `zwaan doctor`

- **Problem:** `rust/crates/argus-cli/src/doctor.rs` (lines `175–196`) only checks for a legacy `llama-server` subprocess binary (`backend_binary`) and sets `all_ok = false` when `llama-server` is absent. On Linux `x86_64` native wheel installs (`pip install zwaan-inference`, which intentionally ship **zero `llama-server`** and **zero `libllama`**), `zwaan doctor` reports failure even when `libzwaan_native_engine.so.1` is healthy and ready to run.
- **Motivation:** `zwaan doctor --json` is the primary first-line diagnostic command in our quickstart and troubleshooting guides. It should inspect the native engine (`libzwaan_native_engine.so`, discovered devices, backend name `cpu` vs `cuda`) independently from the optional legacy `llama-server` adapter.
- **Relevant files:**
  - `rust/crates/argus-cli/src/doctor.rs`
  - `rust/crates/argus-core/src/engine/mod.rs` (`NativeEngine::open_with_implementation`)
  - `rust/crates/argus-core/src/engine/ffi.rs`
- **Expected behavior:** Add a `native_engine` `DoctorCheck` that probes `libzwaan_native_engine` discovery/capabilities/devices safely (without crashing if absent or waking a sleeping D3cold GPU when `allow_wake == false`), and mark `llama-server` as `warn` (optional reference backend) rather than hard `fail` when the native engine check succeeds.
- **Acceptance criteria:**
  - `zwaan doctor --json` includes a structured `native_engine` check reporting found status, `implementation_name`, `backend_name`, and discovered device count.
  - On a native-only wheel installation (no `llama-server` on `PATH`), `doctor.ok` is `true` when `native_engine` passes.
  - Respects D3cold isolation (`allow_wake == false` does not invoke `nvidia-smi` or wake suspended GPUs unnecessarily).
  - Unit tests cover native-only, reference-only, and neither-available states.
- **Testing instructions:**
  ```bash
  cargo test --manifest-path rust/Cargo.toml --workspace
  cargo build --manifest-path rust/Cargo.toml --release --bins
  ./rust/target/release/zwaan doctor --json
  ```
- **Difficulty:** `easy` / `medium`
- **Suggested labels:** `good first issue`, `help wanted`, `area: rust-cli`, `area: hardware-discovery`

---

### Task 3: Support Native In-Process Model Benchmarks in `zwaan bench --share`

- **Problem:** `rust/crates/argus-cli/src/bench_report/mod.rs` (lines `187–260`) supports `--hardware-only` offline probes and HTTP benchmarks against a running daemon or ephemeral `llama-server` subprocess (`TempServerGuard`). Users who install the Linux `x86_64` native wheel (zero `llama-server`) cannot run `zwaan bench --share --model <qwen2.gguf> --markdown` directly through `libzwaan_native_engine.so`.
- **Motivation:** Enables zero-friction, strictly local, zero-telemetry community benchmark submissions on diverse CPUs and NVIDIA GPUs directly from `pip install zwaan-inference` installations.
- **Relevant files:**
  - `rust/crates/argus-cli/src/bench_report/mod.rs`
  - `rust/crates/argus-cli/src/bench_report/sanitize.rs`
  - `rust/crates/argus-cli/src/cli.rs` (`Commands::Bench`)
  - `rust/crates/argus-core/src/engine/mod.rs` (`NativeEngine`)
- **Expected behavior:** Add `--engine inprocess --engine-backend native` support to `zwaan bench --share --model <path.gguf>` measuring cold/warm load latency, prefill `tok/s`, decode `tok/s`, TTFT, and peak RSS/VRAM through `argus_core::engine::NativeEngine`, rendered through the existing PII-stripping `sanitize.rs` pipeline (`zwaan.hardware_report.v1`).
- **Acceptance criteria:**
  - Runs end-to-end against a supported Qwen2 GGUF with zero `llama-server` binary on disk.
  - Explicitly labels execution as `zwaan_native` (never conflating native and `llama_ref` results) and returns a clear diagnostic error on unsupported native architectures.
  - Preserves 100% offline/no-upload behavior and passes all existing PII-sanitization tests in `sanitize.rs`.
- **Testing instructions:**
  ```bash
  cargo test --manifest-path rust/Cargo.toml -p argus-cli
  ```
- **Difficulty:** `medium`
- **Suggested labels:** `help wanted`, `area: rust-cli`, `area: benchmarks`

---

### Task 4: Rename Workspace Crates (`argus-core`, `argus-cli`, `argusd`) to `zwaan-*` Prior to `crates.io` Publication

- **Problem:** While the compiled binaries are already canonical `zwaan` and `zwaand`, the Cargo package names in `rust/Cargo.toml` and `rust/crates/{argus-core,argus-cli,argusd}/Cargo.toml` still use legacy `argus-*` names (`151` internal `argus_core::` imports across the workspace). This blocks publishing clean `zwaan-core`, `zwaan-cli`, and `zwaand` crates on `crates.io`.
- **Motivation:** Completes the Rust crate namespace transition before `crates.io` publication without mixing a mechanical rename into runtime/engine feature PRs.
- **Relevant files:**
  - `rust/Cargo.toml`, `rust/Cargo.lock`
  - `rust/crates/argus-core/`, `rust/crates/argus-cli/`, `rust/crates/argusd/`
  - `.github/workflows/ci.yml` (check any `-p argusd` / package references)
  - `docs/development/migration-from-argus.md`
- **Expected behavior:** Rename Cargo packages and directories to `zwaan-core`, `zwaan-cli`, and `zwaand`, update internal `use zwaan_core::...` imports, preserve exact binary names (`zwaan`, `zwaand`), and keep all runtime behavior and `ZWAAN_*`/`ARGUS_*` compatibility unchanged.
- **Acceptance criteria:**
  - `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` pass cleanly.
  - `cargo metadata` reports `zwaan-core`, `zwaan-cli`, and `zwaand` at the workspace version.
  - No legacy `argus-core`/`argus-cli`/`argusd` package names remain in `rust/Cargo.toml` or CI workflows; no behavioral changes mixed into the rename commit.
- **Testing instructions:**
  ```bash
  cargo fmt --manifest-path rust/Cargo.toml --all -- --check
  cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
  cargo test --manifest-path rust/Cargo.toml --workspace
  ```
- **Difficulty:** `medium` (mechanical, well-scoped)
- **Suggested labels:** `help wanted`, `area: rust-core`, `area: packaging`
