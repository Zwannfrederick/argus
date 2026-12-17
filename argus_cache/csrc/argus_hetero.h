// ARGUS Heterogeneous Execution Scheduler, Hardware-Aware Runtime Profiler,
// Cost-Based Workload Partitioner, and Adaptive RAM/VRAM Memory Pressure Controller.
#pragma once

#include "argus_admission.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __linux__
#include <unistd.h>
#endif

struct ArgusHardwareProfile {
    int    cpu_logical_cores = 1;
    bool   cpu_avx2          = false;
    bool   cpu_avx512        = false;
    bool   cpu_fma           = false;

    size_t ram_total_bytes   = 0;
    size_t ram_avail_bytes   = 0;
    size_t swap_total_bytes  = 0;
    size_t swap_free_bytes   = 0;
    size_t proc_rss_bytes    = 0;
    size_t proc_vmswap_bytes = 0;

    ArgusHostMemorySnapshot host_mem = {};

    bool   has_gpu           = false;
    size_t vram_total_bytes  = 0;
    size_t vram_free_bytes   = 0;

    ArgusPressureLevel ram_pressure  = ARGUS_PRESSURE_NORMAL;
    ArgusPressureLevel vram_pressure = ARGUS_PRESSURE_NORMAL;
};

inline ArgusHardwareProfile argus_probe_hardware(size_t free_vram = 0, size_t total_vram = 0) {
    ArgusHardwareProfile prof{};
#ifdef __linux__
    const long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs > 0) { prof.cpu_logical_cores = static_cast<int>(nprocs); }
#if defined(__x86_64__) || defined(_M_X64)
    prof.cpu_avx2   = __builtin_cpu_supports("avx2");
    prof.cpu_avx512 = __builtin_cpu_supports("avx512f");
    prof.cpu_fma    = __builtin_cpu_supports("fma");
#endif
#endif
    prof.host_mem          = argus_probe_host_memory();
    prof.ram_total_bytes   = prof.host_mem.mem_total_bytes;
    prof.ram_avail_bytes   = prof.host_mem.effective_available_bytes();
    prof.swap_total_bytes  = prof.host_mem.swap_total_bytes;
    prof.swap_free_bytes   = prof.host_mem.swap_free_bytes;
    prof.proc_rss_bytes    = prof.host_mem.proc_rss_bytes;
    prof.proc_vmswap_bytes = prof.host_mem.proc_vmswap_bytes;
    prof.ram_pressure      = prof.host_mem.pressure_level();

    prof.vram_free_bytes  = free_vram;
    prof.vram_total_bytes = total_vram;
    prof.has_gpu          = total_vram > 0;

    if (prof.has_gpu) {
        const size_t floor_1 = argus_dynamic_vram_floor(free_vram, total_vram, 256, 1, 0, false);
        if (prof.vram_free_bytes < floor_1) {
            prof.vram_pressure = ARGUS_PRESSURE_CRITICAL;
        } else if (prof.vram_free_bytes < floor_1 * 3) {
            prof.vram_pressure = ARGUS_PRESSURE_ELEVATED;
        }
    }
    return prof;
}

// Select micro-batch size (`n_ubatch`) dynamically before compute buffer reservation by bounding
// estimated mask + activation scratch against live free VRAM (no hardcoded GPU VRAM tiers).
inline uint32_t argus_hetero_select_ubatch(
        uint32_t requested_ubatch,
        uint32_t n_ctx,
        size_t free_vram_before_reserve,
        size_t total_vram,
        bool ubatch_explicitly_forced = false) {
    if (ubatch_explicitly_forced || total_vram == 0 || free_vram_before_reserve == 0) {
        return requested_ubatch;
    }
    const ArgusHardwareProfile prof = argus_probe_hardware(free_vram_before_reserve, total_vram);
    uint32_t target = requested_ubatch;

    // Reserve at most 12% of pre-reserve free VRAM for the micro-batch attention mask
    // (`n_ctx * ubatch * sizeof(fp16)`) plus per-token activation workspace (~200 KiB/tok),
    // leaving >=88% for KV cache, transient P3 staging, and driver headroom across any GPU size.
    const size_t workspace_cap = (free_vram_before_reserve / 100) * 12;
    constexpr size_t kEstActBytesPerTok = size_t(200) << 10;
    while (target > 64) {
        const size_t kq_mask_bytes = static_cast<size_t>(n_ctx) * static_cast<size_t>(target) * sizeof(uint16_t);
        const size_t est_workspace = kq_mask_bytes + static_cast<size_t>(target) * kEstActBytesPerTok;
        if (est_workspace <= workspace_cap) {
            break;
        }
        target /= 2;
    }
    if (prof.ram_pressure == ARGUS_PRESSURE_CRITICAL && target > 256) {
        target = 256;
    } else if (prof.ram_pressure == ARGUS_PRESSURE_ELEVATED && target > 512) {
        target = 512;
    }
    return std::max<uint32_t>(32u, std::min(requested_ubatch, target));
}

// Compute the phase-shared VRAM arena budget after GGML compute buffers are already reserved,
// keeping persistent KV reserve separate from transient P3 staging headroom.
inline size_t argus_plan_hetero_vram_budget(
        size_t free_vram,
        size_t shared_expert_bytes,
        size_t full_kv_bytes,
        size_t configured_margin,
        bool margin_explicit,
        size_t total_vram = 0,
        size_t buft_alignment = 256) {
    return argus_plan_separated_vram_budget(
        free_vram, total_vram, shared_expert_bytes, full_kv_bytes,
        buft_alignment, configured_margin, margin_explicit);
}

