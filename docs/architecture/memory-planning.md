# Memory Planning and Admission

Zwaan separates **control-plane planning** (Rust) from **pre-execution native admission checks** (C++). Neither layer relies on hardcoded GPU names, fixed `128 MiB` VRAM margins, or fixed `20 GiB` RAM constants.

## Separate Resource Budgets

Every execution plan budgets these memory classes distinctly to prevent double-counting:

- **GPU weights** (resident quantized tensors offloaded to discrete VRAM)
- **Persistent KV cache** (GPU or host-tiered, typed by `f16`/`q8_0`/`q4_0`)
- **Recurrent & sparse indexer states** (for hybrid architectures such as DeltaNet/QSA)
- **Temporary execution arena** (compute workspace + P3 single/double-buffered layer staging)
- **File-backed mmap residency vs. anonymous RSS** (never charging mapped file size as anonymous RAM twice)
- **OS, desktop compositor, and cgroup safety floor**

## Dynamic Admission Signals (Linux)

- Free & total device VRAM via runtime/driver queries (deduplicated by canonical PCI bus ID so a GPU exposed by both CUDA and Vulkan is never counted twice)
- Host `MemAvailable`, reclaimable page cache, and swap state from `/proc/meminfo`
- Container limits from cgroup v2 (`memory.max`, `memory.current`)
- Kernel memory stall pressure from Linux PSI (`/proc/pressure/memory`)

## Fallback & Safety Contracts

1. Every candidate execution tier (double-buffered P3 -> single-buffered P3 -> batch-major -> reduced context) must pass its own VRAM and host RAM admission check before allocation.
2. Allocation failure or mid-prefill cancellation drains outstanding async DMA, rolls back KV/recurrent watermarks, or explicitly marks the context invalid (`zwaan_context_is_invalid() == true`) so inference never continues on corrupted state.
