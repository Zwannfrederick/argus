# Z2.0 Architecture — Heterogeneous Paged KV Cache, Ownership, Reuse & Migration

- **Status:** Active Z2 implementation specification (`sprint/z2-paged-kv`, base `2597cb2a`)
- **Scope:** Dense native Qwen2 engine (`libzwaan_native_{core,runtime,engine}.so`, zero `libllama`). Contiguous `NativeKvCache` remains intact and default as the verified differential oracle.

## 1. Separated Concepts

| Concept | Definition | Never Conflated With |
| --- | --- | --- |
| Logical position (`pos`) | Token offset `0, 1, 2, ...` inside a sequence's own logical context | Physical slab row index |
| Logical block size (`block_size`, `B`) | Runtime-configured tokens per KV block (e.g., `16`, `32`, `64`; never hardcoded globally) | Attention kernel tile size or GGML tensor padding |
| Physical slab slot (`tier`, `slot`) | Fixed-capacity row range `[slot * B, (slot + 1) * B)` in a tier's per-layer K/V tensors | Sequence ownership |
| Attention tile / GGML pad | Backend kernel alignment (`kKvPadQuantum = 256` active read length rounding in contiguous oracle; unpadded exact slots in paged mode where supported) | Model-state reuse boundary |
| Empirical reuse boundary | Observed token-by-token prefix length at which reused state matches cold execution within tolerance | Nominal `B` or external reports (never hardcode `784`) |

## 2. Ownership & Handle Safety

- **Logical handle:** `BlockHandle { uint32_t id; uint32_t generation; }`. `generation == 0` is invalid; every allocate/reclaim bumps `generation` (wrapping skips `0`). Every lookup validates `id < blocks_.size()`, `generation == blocks_[id].generation`, and `state != Free`.
- **State machine:**
  - `Free`: unowned, zero `ref_count`, zero `exec_pins`, not present in any sequence table or prefix index.
  - `PrivateWritable`: `ref_count == 1`, owned by a single sequence, mutable at positions `[0, B)`.
  - `SharedImmutable`: `ref_count >= 1` (or `0` while retained only in the evictable LRU prefix cache with `prefix_key` bound), content immutable. Appending inside a shared partial block (`valid_tokens < B`) MUST trigger copy-on-write (`COW`) rather than mutating the shared slot.
  - `Migrating`: single authoritative `tier` remains unchanged until destination transfer completes and completion event finishes (`migration_in_flight == true`). Reads requiring the destination tier are rejected until completion; failure or cancel releases the destination slot and restores the previous valid state.
- **Execution lifetime pins (`exec_pins`):** Incremented for every physical block referenced by a queued compute graph or transfer; decremented only after backend stream/event completion (`ggml_backend_sched_synchronize` / `ggml_backend_event_synchronize`). Eviction, reclaim, and demotion strictly reject any block with `exec_pins > 0`.
- **Checked arithmetic:** All byte/slot calculations use overflow-safe `size_t` / `uint64_t` multiplication checks. `ref_count` checks overflow (`UINT32_MAX`) and underflow (`0`) explicitly.

## 3. Prefix Identity, Isolation & Copy-on-Write

- **`PrefixIdentity`:** Includes `isolation_domain`, `model_sha256` (or explicit fallback tag if caller omits SHA), `model_revision`, `arch_kind`, `rope_config`, `adapter_id`, `exec_config`, `type_k`, `type_v`, `block_size`, `pos_start`, and exact cumulative `token_ids[0 .. pos_start + valid_tokens)`.
- **No text equality, no hash-only reuse:** Buckets store a 64-bit hash for indexing and MUST verify full field-by-field `operator==` on lookup so hash collisions never allow cross-prefix contamination.
- **Tenant / isolation default:** When `isolation_domain` is empty, cross-request/cross-sequence sharing is **disabled by default** (each sequence receives a private unique domain). Callers must opt into a shared explicit domain to enable cross-sequence prefix cache reuse.
- **COW protocol (full & partial blocks):**
  1. Allocate fresh `PrivateWritable` block in the same tier (deterministic alloc failure leaves original shared block and sequence untouched).
  2. Copy `[0, valid_tokens)` K and V bytes across all `n_layers` from `src` slot to `dst` slot (copy failure releases `dst`, leaves `src` intact).
  3. Atomically swap the sequence's block-table entry to `dst` and decrement `src.ref_count` (never frees `src` while other readers remain).

## 4. Heterogeneous Residency & Migration (`KvTier::Gpu` <-> `KvTier::Host`)

- Two explicit physical slab pools backed by `ZwaanBufferPool` (`ContextMutableGpu`, `ContextMutableHost`) with identical `type_k` / `type_v` representation (zero silent precision conversion, zero silent context truncation):
  - **Tier `Gpu`:** allocated on dynamically discovered `gpu_device` (no hardcoded device indices/names/VRAM sizes) with explicit `gpu_blocks` budget.
  - **Tier `Host`:** allocated on CPU host memory (optionally using pinned host staging via `ggml_backend_dev_host_buffer_type` when supported) with explicit `host_blocks` budget.
- **Direct paged execution (no contiguous reconstruction):**
  - `Qwen2Runner` writes new K/V directly to `physical_slot = slot * B + (pos % B)` via `ggml_set_rows` using `inp_kv_idxs`.
  - `inp_mask` restricts every query row strictly to the physical slots belonging to that sequence's logical positions `[0 .. pos]`.
  - Any active-batch block residing on `Host` is explicitly promoted to `Gpu` (evicting unpinned `ref_count == 0` blocks or demoting idle unpinned GPU blocks if needed, failing cleanly with `OutOfMemory` if the active working set exceeds `gpu_blocks`) before graph launch.

## 5. Minimal Additive Public C ABI v1 Contract

Keep `ZWAAN_ENGINE_ABI_VERSION = 1u`, SONAME `1.0.0`, and all `41` existing `zwaan_*` symbols/struct layouts completely unchanged. Add opt-in paged KV APIs only (zero `llama_*` / `ggml_*` types):

- `zwaan_paged_kv_params_t` + `zwaan_paged_kv_default_params()`
- `zwaan_context_create_paged(model, ctx_params, paged_params, out_ctx)`
- `zwaan_seq_fork_prefix(ctx, src_seq_id, dst_seq_id, prefix_len, out_reused_tokens)`
- `zwaan_paged_kv_stats_t` + `zwaan_kv_get_paged_stats(ctx, out_stats)`
- `zwaan_kv_migrate_seq(ctx, seq_id, target_tier)` (`0 = host`, `1 = gpu`)

## 6. Deferred / Non-Goals

- Contiguous `NativeKvCache` remains the default until Z2 correctness, memory-safety, and performance gates pass.
- No `Z3` continuous batching scheduler, no `Z4` native Gemma4/Qwen4 hybrid graphs, no `Z5`–`Z9`, no `ARGUS_*` shims, and `Q4_0` KV stays strictly `EXPERIMENTAL`.
