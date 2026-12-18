# ADR: Permanent Legacy Retirement Policy (`ARGUS` & Temporary `llama.cpp` Reference Backend)

- **Status:** Accepted (Persistent Architectural Directive, `2026-12-18`)
- **Scope:** Future Zwaan Inference development (`v0.1.0-alpha+`)
- **Execution timing:** Governed by explicit dependency and correctness gates; do **not** interrupt active sprint milestones to perform unscheduled removals.

## Maintainer Decision

Zwaan is an independent inference engine, **not** a permanent continuation or compatibility wrapper of ARGUS.

- There are currently no known external legacy ARGUS consumers requiring long-term backward compatibility.
- The project is in early alpha (`0.1.0-alpha.x`); maintaining unnecessary legacy compatibility layers solely for hypothetical users is not a strategic objective.

## Retirement Policy

1. **No new legacy compatibility:** Do not introduce any new `ARGUS_*` environment fallbacks, ABI shims, executable aliases, protocol aliases, or runtime identifiers. All new development must exclusively use canonical Zwaan namespaces and interfaces.
2. **Temporary ARGUS surfaces:** Legacy ARGUS ABI shims (`engine/src/argus_abi_compat.cpp`), `ARGUS_*` environment variable fallbacks, legacy config/cache path fallbacks, `"argus_routing"` JSON aliases, and legacy runtime identifiers are strictly transitional and must be removed once internal dependencies and any external consumers are checked.
3. **Temporary `llama.cpp` reference backend:** `integrations/llama.cpp/argus.patch`, `argus_cache/csrc/`, `engine/src/llama_ref_*.cpp`, and associated reference adapters/build targets exist solely as a temporary migration and correctness-validation mechanism. Retire them completely once native architecture coverage and independent correctness oracles satisfy project requirements.
4. **Independent oracles before reference removal:** Replace reference-dependent validation with independent, reproducible correctness oracles (deterministic differential snapshots, mathematical/analytical operators, native fixtures) before removing the reference backend.
5. **Preserve GGUF and GGML:** Retiring `llama.cpp` and ARGUS compatibility never implies removing GGUF format support or GGML compute kernel support.
6. **Evidence, history, and attribution:** Historical ARGUS benchmark reports and migration documents may be pruned from active documentation once superseded by native Zwaan evidence. Never rewrite Git history or published release tags; keep historical records in Git history/archives, and preserve all legally required third-party attributions and license notices.

## Final Architectural Target

- Zero ARGUS compatibility layers.
- Zero `llama.cpp` runtime dependencies.
- Zero legacy ARGUS runtime identifiers.
- One canonical Zwaan C ABI (`include/zwaan_engine.h`, `zwaan_*`).
- One independent native execution engine with shared execution infrastructure across supported model architectures.
- GGUF and GGML preserved as first-class supported foundations.
- Minimal middleware and minimal abstraction overhead.

## Removal Gate Checklist (Mandatory Before Removing Any Legacy Component)

Before deleting a legacy shim, fallback, patch, or reference module:

1. Identify all remaining internal and external dependencies.
2. Confirm its removal does not break required native functionality.
3. Replace any required reference-dependent correctness validation with an independent oracle.
4. Run relevant unit, regression, and physical hardware tests and capture evidence.
5. Document the removal and its justification in commit/changelog notes.

## Related Documents

- [Post-Alpha Backlog & Roadmap](../roadmap/post-alpha-backlog.md)
- [ARGUS -> Zwaan Namespace Audit](../development/zwaan-namespace-audit.md)
- [Migration from ARGUS](../development/migration-from-argus.md)
