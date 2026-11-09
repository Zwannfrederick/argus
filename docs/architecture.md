# ARGUS Architecture (v0.7.0)

*Türkçe: [architecture_TR.md](architecture_TR.md)*

ARGUS is a KV-cache manager. It decides where every KV page lives (GPU, pinned
RAM, pageable RAM, disk), under hard budgets, and serves attention reads from
wherever the page is — without changing the model's arithmetic. It is a control
layer for cache memory, not a quantization algorithm.

It has two integration paths that share this principle but not code:

| path | store | status in v0.7 |
|---|---|---|
| **llama.cpp** (patched `libllama` / `ggml-cuda`) | C++/CUDA disk store in `argus_cache/csrc/ggml_*` | The product path. CPU and CUDA attention, bit-exact with its own reference |

Every behavioural claim below ends with the test that fails if it stops being true,
and every number links to the recorded run it came from.

How to build, configure and run it: [README](../README.md). Why each design
choice was made, with measurements: [`plans/argus-v0.7.0.md`](../plans/argus-v0.7.0.md).

---

## 1. Map

```text
┌───────────────────────── llama.cpp path ─────────────────────────┐
│ llama.cpp (host-kv.patch + cuda-kv.patch)                        │
│   KV buffer type │ set_rows │ attention op │ state save/restore  │
│        │             │           │                               │
│        v             v           v                               │
│ ggml_disk_buffer.cpp   store lifetime, GGML buffer, host I/O     │
│ ggml_disk_gpu.cpp      GPU residency, appends, write-back, moves │
│ ggml_kv_policy.cpp     placement decisions within budgets        │
│ ggml_cuda_attention.cu CUDA kernels + dispatch                   │
│ ggml_paged_attention.cpp  CPU block attention                    │
│ ggml_host_buffer.cpp   mapped host KV (no disk store)            │
│        │                                                         │
│   tiers: GPU │ pinned │ pageable RAM │ O_DIRECT disk (2 slots)   │
└──────────────────────────────────────────────────────────────────┘

```

---

## 2. The llama.cpp path

### 2.1 Where ARGUS hooks into llama.cpp

Two patches against one pinned llama.cpp revision
([`integrations/llama.cpp/`](../integrations/llama.cpp/README.md)):

| hook | patch | what ARGUS takes over |
|---|---|---|
| KV buffer type (`llama_kv_cache` constructor) | host-kv | With `ARGUS_KV_DIR` set, K/V tensors are allocated in ARGUS's buffer type: the disk store, or the mapped host buffer |
| `cpy_k` / `cpy_v` | host-kv | New rows go through `argus_ggml_disk_set_rows` instead of GGML's `set_rows` |
| attention graph | host-kv | `argus_ggml_paged_attention` replaces flash attention over ARGUS tensors |
| state `write_tensor` / `read_tensor` | host-kv | Save / restore stream disk tensors through a 4 KiB staging block, never a full-size copy |
| CUDA custom op | cuda-kv | `ggml_backend_cuda_register_custom_op`: one external op (marker + compute + buffer type) that the CUDA backend accepts on device 0 and never captures in a CUDA graph |
| load-time fallback | host-kv | Models ARGUS cannot serve keep llama.cpp's own KV (§2.9) |

All ARGUS CUDA operations (attention, set_rows) share one registered marker and
are told apart by a kind tag stored in the op parameters.

Evidence: [host ownership run](measurements/v050-llama-host-ownership-2026-09-15.json) (logit difference 0), end-to-end server tests in [`tests/test_native_llama_paged.py`](../tests/test_native_llama_paged.py).

### 2.2 The store

One store per K or V tensor buffer, carved into **4 KiB pages**.

- **Backing file.** Created in `ARGUS_KV_DIR` and unlinked immediately, opened
  `O_DIRECT`: KV never outlives the process and never goes through the page cache.
- **Two slots per page.** A write goes to the inactive slot, is read back and
  checksum-verified (CRC32C by default), and only then becomes active. The
  previous slot stays valid until the new one verifies. That is why direct disk
  mode reserves 2x the KV size.
- **Page descriptor.** `content_revision` (changes on writes), `placement_revision`
  (changes on moves), checksum, active slot, codec, access history, and — on CUDA
  builds — the resident copy plus `dirty` / `digest_pending` flags.
- **Two revision axes.** A verified, byte-preserving move does not invalidate
  readers; a write does.
- **Budgets are owned by the store.** Metadata (`ARGUS_KV_RESIDENT_BYTES`), host
  scratch (`ARGUS_KV_STAGING_BYTES`), GPU (`ARGUS_KV_GPU_BYTES`), pinned
  (`ARGUS_KV_PINNED_BYTES`), RAM (`ARGUS_KV_RAM_BYTES`). Exceeding one is an
  explicit error or a refused move — never silent growth.
- **Locks.** `mutex` guards descriptors and residency; `io_mutex` guards disk-slot
  I/O. The active slot changes only with both held (in that order), so the
  write-back flusher can write a slot without blocking attention.

Shared internals: `ggml_disk_store.h` (namespace `argus_disk`, not an API).

Evidence: slot publication (a failed write never changes the published slot) and corruption refusal in [`tests/cpp/test_ggml_disk_buffer.cpp`](../tests/cpp/test_ggml_disk_buffer.cpp); [`test_direct_disk_pages_preserve_data_and_enforce_budgets`](../tests/test_native_llama_paged.py).

### 2.3 Tiers and the placement policy

```text
GPU  ──  pinned RAM  ──  pageable RAM  ──  disk (verified slot, always the truth
 fastest                                   for published content)
```

With `ARGUS_KV_POLICY=on`, `ggml_kv_policy.cpp` runs around every attention call:

- **prepare** gathers the pages the call will read;
- **observe** records accesses (a 32-cell history per page) and moves pages:
  pages read at least twice are promoted toward the GPU, then pinned, then RAM;
  colder pages are demoted to their verified disk copy when a tier is full.
- Promotion keeps the attention scratch headroom free
  (`argus_kv_policy_headroom`), so it never churns against the call's own scratch.
- The policy proposes; the store verifies, refuses and counts
  (`policy_promotions`, `policy_demotions`, `policy_rejected`).

`move_page` copies, verifies, swaps the descriptor and only then frees the old
copy. A dirty page is flushed before it is demoted.

Evidence: [`test_cuda_policy_off_on_preserves_outputs_and_budgets`, `test_cuda_mixed_resident_path_preserves_policy_semantics`](../tests/test_native_llama_paged.py); both policy fixes measured in [E6](measurements/v070-e6-policy-logic-2026-09-25.md).

### 2.4 Write path (appends)

`set_rows_compute` tries three routes, in order:

1. **Device-resolved** (GPU control, every page already on the GPU): the encode
   kernel reads row indices on the device through the store's page-address table.
   An out-of-range row sets a pinned error flag that the next append refuses.
2. **Host-resolved GPU append** (policy on, CUDA, F16, rows inside one page): the
   touched pages get a GPU copy — updated in place, uploaded, or zeroed — and are
   marked **dirty**. Only taken when the GPU budget holds the pages, the row table
   and the policy's headroom.
3. **Host append** (policy off, or anything the above cannot hold): the reference
   path, written through the disk slots.

F32→F16 conversion on the GPU uses round-to-nearest-even, byte-identical to GGML's
CPU `from_float`.

Evidence: [`check_gpu_set_rows`](../tests/cpp/test_ggml_cuda_mechanism.cpp) compares every GPU-encoded row with GGML's `from_float` and checks out-of-range refusal; timings in [E7a](measurements/v070-e7a-gpu-set-rows-2026-09-25.md) and [E8](measurements/v070-e8-2026-09-26/).

### 2.5 Write-back

Each disk-backed store that received a GPU append owns a **Flusher** thread
(`ggml_disk_gpu.cpp`). For each dirty page it:

1. snapshots the GPU copy under `mutex`;
2. writes the inactive slot, reads it back and verifies it under `io_mutex` only;
3. publishes the slot under both locks — unless the page changed meanwhile, in
   which case it stays dirty for the next round.

Host readers of a GPU-written page compute its pending digest; a demotion flushes
the page synchronously first, and `argus_disk_flush` drains a store on demand.

Evidence: [`check_gpu_write_back`](../tests/cpp/test_ggml_cuda_mechanism.cpp); [E7b](measurements/v070-e7b-write-back-2026-09-25.md) records the regression that the separate I/O lock fixed (attention 1.53 → 5.94 s while the flusher held the store lock).

### 2.6 Read path (attention)

CUDA dispatch, first route that accepts wins:

| route | when | waits? |
|---|---|---|
| `table_attention` | GPU-control store with a page table | no |
| `policy_table_attention` | policy store whose table exists and every written K/V page is on the GPU | no |
| `try_resident` (borrow) | pages are borrowed where they live; cold pages copied into per-call scratch | yes, for the kernel |
| staged | the reference: tiles staged through host memory, transfer overlapped with compute | yes |

Kernels (`ARGUS_KV_ATTENTION_PATH`): `cells-v2` is the default (lane-per-cell
D = 64, coalesced K loads, `half2` V loads) and serves prefill and single-token
decode; `cells-kc`, `cells-mlp`, `cells`, `batched`, `direct` and `staged` are
kept as references. **Every path is bit-exact with `staged`.**

Evidence: [`tests/cpp/test_ggml_cuda_mechanism.cpp`](../tests/cpp/test_ggml_cuda_mechanism.cpp) runs `direct`, `batched`, `cells`, `cells-mlp`, `cells-kc` and `cells-v2` against `staged` for prefill, decode and mixed residency and requires equal float vectors; the 4K runs record hash `a152ed56` for every ARGUS mode ([final baseline](measurements/v070-e10-2026-09-26/final-baseline.json)).

The CPU path (`ggml_paged_attention.cpp`) computes exact causal attention one
cell block at a time, merging blocks with log-sum-exp; cold blocks go back to
storage after they are read.

### 2.7 Page lifetime with queued GPU work

Wait-free reads mean kernels can still be queued when the host moves a page.
The invariants that keep that safe (derivation: [E10](../plans/argus-v0.7.0.md)):

- **Stream-ordered publication.** A policy page-table entry changes only through
  `publish_entry`, a one-thread kernel on the attention stream, after every change
  of a page's GPU residency (promotion, demotion, append attach, failed host
  in-place write). Kernels queued earlier keep the entry they saw.
- **The table exists only if everything fits.** Every page, the table and the
  scratch headroom must fit the GPU budget together, so the table never displaces
  a page and placement decisions are those of the borrowing path.
- **Frees wait for queued work.** Replaced GPU pages are freed with `cudaFree`,
  which on the tested driver waits for all queued device work. A stream-ordered
  allocator (`cudaFreeAsync`) would remove that device-wide wait; not implemented.
- **Host writes wait for readers.** A host in-place write to a GPU page waits for
  the table's `read_event`; host reads of GPU-control pages wait for `write_event`.
- **No generations, epochs or refcounts.** `clear` and teardown free pages and the
  table the same way.

Evidence: [`check_policy_table`](../tests/cpp/test_ggml_cuda_mechanism.cpp) queues kernels behind a 512 MiB device copy, moves pages meanwhile and requires results equal to `staged`; [`cudafree-sync-probe.cu`](measurements/v070-e10-2026-09-26/cudafree-sync-probe.cu) measures `cudaFree` waiting (about 12 ms behind a 1 GiB copy).

### 2.8 Modes

| mode | store | attention |
|---|---|---|
| Mapped host KV | `ggml_host_buffer.cpp`, file-backed mapping | llama.cpp's own |
| CPU block attention | mapped | ARGUS CPU |
| Direct disk KV | disk store | ARGUS CPU |
| CUDA, policy off | disk store, every read from disk | ARGUS CUDA (reference) |
| **CUDA, policy on** | disk store + tiers | ARGUS CUDA — the product mode |
| GPU control | GPU-authoritative, no disk | ARGUS CUDA — diagnostic ceiling |

Settings for each: [README § Pick a mode](../README.md#2-pick-a-mode).

### 2.9 Failure semantics

- **Unsupported models fall back at load.** MLA, attention sinks, KQ bias,
  soft-capping, ALiBi, Grok attention or several KV streams (`-np > 1` without a
  unified cache): llama.cpp keeps its own KV and logs
  `ARGUS KV disabled (<feature> is unsupported)`.
- **Misconfiguration refuses to start** (missing `-nkvo`, disk KV without `-fa on`,
  unknown setting values).
- **Budgets refuse, they do not grow.** A move that does not fit is rejected and
  counted; an append that does not fit on the GPU takes the host path.
- **Corruption is detected, not tolerated.** A slot that fails its checksum is
  never published; reads of an unverifiable page fail loudly.
- **Crash.** The backing file is unlinked; nothing persists. Within the process a
  dirty page's disk slot trails its GPU copy until flushed.

Evidence: [`test_unsupported_model_falls_back_to_stock_kv_at_load`](../tests/test_native_llama_paged.py); corruption refusal in [`tests/cpp/test_ggml_disk_buffer.cpp`](../tests/cpp/test_ggml_disk_buffer.cpp).

### 2.10 Source map

| file | lines | responsibility |
|---|---:|---|
| `ggml_disk_store.h` | 107 | Store and page structs, shared internals |
| `ggml_disk_buffer.{h,cpp}` | 103 + 783 | Store lifetime, GGML buffer interface, host reads/writes, slots, stats |
| `ggml_disk_gpu.cpp` | 707 | GPU residency, appends, flusher, `move_page`, policy page table |
| `ggml_cuda_attention.{h,cu}` | 115 + 1010 | Kernels, set_rows/attention dispatch, events |
| `ggml_kv_policy.{h,cpp}` | 14 + 131 | Placement policy |
| `ggml_paged_attention.cpp` | 427 | CPU block attention |
| `ggml_host_buffer.{h,cpp}` | 26 + 297 | Mapped host KV |
| `ggml_profile.h` | 152 | CPU scopes and CUDA event profiling |
| `integrations/llama.cpp/*.patch` | 259 + 144 | llama.cpp hooks |

Observability (`ARGUS_KV_STATS_PATH`, `ARGUS_KV_PROFILE`):
[README § Observability](../README.md#5-observability).

### 2.11 v0.8: KV tiers over llama.cpp's own KV (`v08-kv.patch`)

v0.8 does not build a new store. llama.cpp's own KV cache with `-nkvo` is the bottom tier
(RAM, the truth); ARGUS decides where each part of it is *also* held and where each part
of attention is *computed*. Nothing needs `ARGUS_KV_DIR`.

```text
                   host RAM (pinned)  — every cell of every layer: the truth
                   ├── cells [0, G)   ──write-through──►  device mirror (VRAM)
                   └── cells [G, n)
decode (≤ 16 tokens)      GPU kernel over [0, G)  ─┐
                          K1 on the CPU over [G, n) ┴─► log-sum-exp merge ─► output
prefill (larger batches)  one PCIe copy of the host view ─► stock CUDA flash attention (P2)
fixed-size state          recurrent state, sliding window: stay in VRAM (never placed)
```

| mechanism | setting | source |
|---|---|---|
| K1: CPU decode attention reading each KV head once for all its query heads | `ARGUS_KV_CPU_ATTENTION=k1` | `ggml_decode_attention.{h,cpp}`, `ggml_decode_simd.h` |
| Mirrors: first G cells of each layer in VRAM, sized after compute buffers | `ARGUS_KV_VRAM_BYTES=<bytes>\|auto`, `ARGUS_KV_VRAM_MARGIN` | `ggml_kv_tiers.{h,cpp}` |
| S1: GPU partials over the mirror, merged with K1 | automatic with mirrors | `ggml_split_attention.{h,cu}` |
| P2: prefill attention on the GPU over host KV | `ARGUS_KV_PREFILL=gpu` | `ggml_kv_tiers.cpp`, graph hook |
| Fixed-size state on the GPU under `-nkvo` | automatic when ARGUS manages KV | `llama-memory-hybrid.cpp`, `llama-kv-cache-iswa.cpp` hooks |

- **Mirror invariant.** A mirror's rows [0, G) equal its host rows whenever a graph reads
  them. Appends write both; K shift, state restore and `clear` refresh the mirror.
- **Appends.** Decode batches: one GPU kernel converts the new rows to F16 (round to
  nearest even, byte-identical to GGML's CPU) and writes the pinned host rows through
  their device mapping and the mirror rows. Prefill batches: llama.cpp's `set_rows` plus
  the mirror's, because GGML copies a host view for GPU attention when a split starts —
  before an append queued in the same split would run.
- **Ordering.** The mirror is read later on the same CUDA stream; K1 reads host cells in a
  CPU split, after GGML has synchronized the GPU for its inputs.
- **Placement of nodes.** The GPU nodes are assigned to CUDA and the K1 nodes to the CPU
  explicitly: GGML's CPU backend accepts any custom op, so the scheduler would otherwise
  spread the CPU from K1 to its GPU neighbours.
- **Exactness.** K1, the GPU kernel and the merge accumulate in F32; every path is within
  fp32 rounding of a float64 reference ([`test_ggml_decode_attention.cpp`](../tests/cpp/test_ggml_decode_attention.cpp),
  [`test_ggml_split_attention.cpp`](../tests/cpp/test_ggml_split_attention.cpp)), and K1 is bit-identical
  at any thread count.
- **Observability.** One stderr line each for the mirror size and the first use of each
  decode path, whatever llama.cpp's log level; the long-context harness refuses a run
  whose requested path was not observed.

Measurements: [K1](measurements/v080-k1-2026-09-27/README.md), [M1](measurements/v080-m1-2026-09-27/README.md).

---

## 4. Measurements

- **v0.7 (llama.cpp, 4K, Qwen2.5-0.5B, RTX 3050 Ti Laptop):** stock 1.336 s;
  GPU control 1.719 s (1.29x), decode 55.6 tok/s; policy on 1.821 s (1.36x),
  decode 48.2 tok/s; stock decode 37.5 tok/s. Methodology and caveats:
  [README § v0.7 results](../README.md#v07-results).
- **Per-experiment records** (E1–E10): [`plans/argus-v0.7.0.md`](../plans/argus-v0.7.0.md)
  and [`docs/measurements/`](measurements/README.md).

## 5. Testing

```bash
# Python suite
pytest tests/ -q

# Native llama.cpp + CUDA suite
ARGUS_LLAMA_CPP_DIR=/path/to/llama.cpp ARGUS_LLAMA_BUILD=build ARGUS_TEST_CUDA=1 \
ARGUS_TEST_GGUF=/path/to/stories15M.gguf pytest tests/test_native_llama_paged.py -q
```

- `tests/cpp/test_ggml_cuda_mechanism.cpp` — GPU set_rows parity and refusal,
  write-back, scratch headroom, and an adversarial policy-table test that queues
  kernels behind a 512 MiB copy while pages move.
- `tests/cpp/test_llama_paged_attention.cpp` — ARGUS against stock llama.cpp on a
  real model, including crop and state save / restore.
- `tests/test_native_llama_paged.py` — end-to-end `llama-server` runs per mode,
  including the load-time fallback.
- `tests/test_plugin_system.py` — registration, removal, capability filtering,
  tier replacement and native-codec propagation.
