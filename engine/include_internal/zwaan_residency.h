#pragma once
// Zwaan Native mmap & Residency Policy Controller (G2.5).
//
// Zero llama.cpp dependencies, zero global singletons.
// Separates four physical memory domains cleanly (never double-counting resident pages
// and never applying MADV_DONTNEED to anonymous RAM):
//   1. FileBackedLazy       — cold mmap tensors, PLE/N-gram tables (MADV_RANDOM, demand-paged)
//   2. FileBackedStreaming  — mmap MoE expert working-set (MADV_SEQUENTIAL / MADV_NORMAL, reclaimable)
//   3. AnonRepacked         — CPU_REPACK or non-mmap anonymous host weights (never MADV_DONTNEED)
//   4. MutableRuntime       — KV cache, recurrent state, pinned staging, activations (non-reclaimable)

#include "zwaan_admission.h"
#include "zwaan_gguf_loader.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace zwaan::native {

enum class TensorMemoryDomain : uint8_t {
    FileBackedLazy      = 0,
    FileBackedStreaming = 1,
    AnonRepacked        = 2,
    MutableRuntime      = 3,
    DeviceOffloaded     = 4,
};

enum class AccessPatternAdvice : uint8_t {
    Normal     = 0,
    Random     = 1,
    Sequential = 2,
    DontNeed   = 3,
};

struct ProcessMemoryProbe {
    uint64_t rss_bytes       = 0;
    uint64_t pss_bytes       = 0;
    uint64_t rss_anon_bytes  = 0;
    uint64_t rss_file_bytes  = 0;
    uint64_t swap_bytes      = 0;
    uint64_t minor_faults    = 0;
    uint64_t major_faults    = 0;
};

struct ResidencySnapshot {
    // Non-overlapping physical accounting across memory domains (bytes).
    uint64_t file_mapped_virtual_bytes   = 0; // Virtual mmap footprint (NOT physical RAM!)
    uint64_t file_lazy_total_bytes       = 0; // e.g. PLE/N-gram tables & cold tensors
    uint64_t file_streaming_total_bytes  = 0; // Host MoE working-set mapped from GGUF
    uint64_t file_resident_bytes         = 0; // Actual OS page-cache resident bytes measured via mincore()
    uint64_t anon_repacked_bytes         = 0; // CPU_REPACK / non-mmap anonymous weights
    uint64_t mutable_runtime_bytes       = 0; // KV / recurrent / staging / pinned
    uint64_t device_offloaded_bytes      = 0; // Weights copied to discrete GPU
    uint64_t reclaimed_file_bytes        = 0; // Cumulative clean file-backed pages reclaimed via madvise/fadvise

    double   moe_residency_fraction      = 0.0; // [0.0, 1.0] measured via mincore() on FileBackedStreaming tensors
    ZwaanPressureLevel pressure_level    = ZWAAN_PRESSURE_NORMAL;
    ProcessMemoryProbe proc_mem          = {};
};

struct TensorResidencyPolicy {
    size_t              tensor_index = 0;
    TensorMemoryDomain  domain       = TensorMemoryDomain::FileBackedLazy;
    AccessPatternAdvice advice       = AccessPatternAdvice::Normal;
    int32_t             layer_index  = -1;
};

// Probe current Linux process RSS, PSS (from /proc/self/smaps_rollup), RssAnon/RssFile, swap, and page faults.
ProcessMemoryProbe probe_process_memory();

// Pure capability-based classification of a model tensor's residency domain & access advice.
// Uses structural tensor roles (PLE tables, MoE experts, GPU offload set, repack flag) — zero hardcoded model names.
TensorMemoryDomain classify_tensor_domain(
    const TensorDesc & desc,
    bool               is_file_mapped,
    bool               is_gpu_offloaded,
    bool               is_repacked_anon);

AccessPatternAdvice select_access_advice(
    TensorMemoryDomain domain,
    bool               prefer_sequential_streaming,
    ZwaanPressureLevel pressure);

// Model-scoped residency controller (explicit owner, zero global singleton).
class ResidencyController {
public:
    explicit ResidencyController(const NativeGgufModel & model);

    // Build domain classification from placement info without double-counting any tensor.
    void configure_placement(
        const std::unordered_set<std::string> & gpu_offloaded_tensors,
        const std::unordered_set<std::string> & repacked_anon_tensors,
        uint64_t                                mutable_runtime_bytes,
        bool                                    prefer_sequential_streaming = false);

    // Apply POSIX madvise hints according to each tensor's domain & live host memory pressure.
    // Strictly skips AnonRepacked / MutableRuntime / DeviceOffloaded tensors for file-reclaim operations.
    size_t apply_advice_policy(const ZwaanHostMemorySnapshot & host_mem);

    // Release process PTEs (MADV_DONTNEED) for DeviceOffloaded tensors already copied to VRAM.
    // Only evicts global OS page cache (POSIX_FADV_DONTNEED) when `evict_os_page_cache` is true
    // (e.g., under elevated/critical RAM pressure), preserving warm page-cache reloads otherwise.
    uint64_t reclaim_offloaded_file_pages(bool evict_os_page_cache = false);

    // Under elevated/critical host RAM, PSI, or swap pressure, shed clean file-backed streaming
    // (MoE) layers starting from highest layer index until `target_reclaim_bytes` are yielded.
    // Never touches AnonRepacked or MutableRuntime memory.
    uint64_t reclaim_streaming_under_pressure(uint64_t target_reclaim_bytes);

    // Query live mincore() residency across a specific layer's FileBackedStreaming tensors.
    double probe_layer_residency(int32_t layer_index) const;

    // Full non-double-counted residency + kernel memory pressure snapshot.
    ResidencySnapshot snapshot(const ZwaanHostMemorySnapshot & host_mem) const;

    const std::vector<TensorResidencyPolicy> & policies() const { return policies_; }

private:
    const NativeGgufModel &            model_;
    std::vector<TensorResidencyPolicy> policies_;
    uint64_t                           mutable_runtime_bytes_ = 0;
    uint64_t                           reclaimed_file_bytes_  = 0;
    bool                               prefer_seq_streaming_  = false;
};

} // namespace zwaan::native
