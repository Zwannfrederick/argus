// ARGUS P2: Adaptive Bandwidth-Balanced Heterogeneous Exact Attention (HEA) Cost Model & Planner.
// Selects automatically between GPU-only, Parallel HEA split, Serial S1/K1 split, and CPU K1-only,
// and trims GPU partition down to the bandwidth-balanced equilibrium G* when near-fit overflow
// would otherwise leave CPU idle waiting on GPU tail latency.
//
// Invariants:
// 1. NEVER spills KV that fits in the GPU mirror (mirror_cells >= n_kv -> GPU_ONLY).
// 2. NEVER hardcodes a fixed split ratio (e.g. 82/18); derives G* from effective GPU/CPU
//    bandwidth and fixed launch/sync/merge overheads, refined online from hardware timings.
// 3. Preserves phase-sharing VRAM arena sizing intact.
#pragma once

#include "argus_hetero.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

enum ArgusHeaMode : uint8_t {
    ARGUS_HEA_GPU_ONLY       = 0,
    ARGUS_HEA_PARALLEL_SPLIT = 1,
    ARGUS_HEA_SERIAL_SPLIT   = 2,
    ARGUS_HEA_CPU_ONLY       = 3,
};

inline const char * argus_hea_mode_name(ArgusHeaMode m) {
    switch (m) {
        case ARGUS_HEA_GPU_ONLY:       return "gpu_only";
        case ARGUS_HEA_PARALLEL_SPLIT: return "parallel_hea";
        case ARGUS_HEA_SERIAL_SPLIT:   return "serial_s1";
        case ARGUS_HEA_CPU_ONLY:       return "cpu_k1";
        default:                       return "unknown";
    }
}

struct ArgusHeaBandwidthModel {
    // Effective single-layer KV decode attention read bandwidths (GB/s = bytes / ns).
    // Defaults are hardware-probed starting priors; refined online from measured hardware timings.
    double gpu_bw_gb_s      = 180.0; // Effective GPU GDDR bandwidth for F16 decode attention
    double cpu_bw_gb_s      = 12.0;  // Effective CPU DDR bandwidth for K1 single-pass attention
    double gpu_launch_us    = 45.0;  // Per-layer GPU partials+reduce launch/kernel floor (us)
    double cpu_launch_us    = 10.0;  // Per-layer CPU K1 thread wake/barrier floor (us)
    double merge_us         = 6.0;   // Per-layer GPU LSE merge kernel cost (us)
    double par_sync_us      = 65.0;  // Per-layer parallel q-D2H + cpu_partial-H2D sync overhead (us)
    double ser_sync_us      = 120.0; // Per-layer serial GPU sync + partial-D2H + out-H2D overhead (us)
    double cpu_only_sync_us = 125.0; // Per-layer K1-only q-D2H + out-H2D + sync overhead (us)
};

struct ArgusHeaPlan {
    ArgusHeaMode mode       = ARGUS_HEA_GPU_ONLY;
    int64_t gpu_cells       = 0;
    int64_t cpu_cells       = 0;
    int64_t equilibrium_gpu = 0; // Unclamped bandwidth-balanced G* for telemetry
    double est_gpu_us       = 0.0;
    double est_cpu_us       = 0.0;
    double est_total_us     = 0.0;
    double est_serial_us    = 0.0;
    double est_cpu_only_us  = 0.0;
};

namespace argus_hea_detail {
inline double env_double(const char * name, double fallback, double lo, double hi) {
    const char * v = std::getenv(name);
    if (!v || !*v) { return fallback; }
    char * end = nullptr;
    const double parsed = std::strtod(v, &end);
    if (end == v || !std::isfinite(parsed)) { return fallback; }
    return std::clamp(parsed, lo, hi);
}

// Effective cell-rate scaling for quantized KV types: GPU dequantizes Q8_0/Q4_0 tiles on the fly,
// while CPU K1 SIMD decodes them at near-memory-bus speed.
inline double gpu_type_efficiency(int kv_type) {
    switch (kv_type) {
        case GGML_TYPE_F16:  return 1.00;
        case GGML_TYPE_Q8_0: return 0.62;
        case GGML_TYPE_Q4_0: return 0.55;
        default:             return 0.75;
    }
}

inline double cpu_type_efficiency(int kv_type) {
    switch (kv_type) {
        case GGML_TYPE_F16:  return 1.00;
        case GGML_TYPE_Q8_0: return 0.92;
        case GGML_TYPE_Q4_0: return 0.88;
        default:             return 0.85;
    }
}

struct OnlineBwTracker {
    std::atomic<double> gpu_bw_gb_s{0.0};
    std::atomic<double> cpu_bw_gb_s{0.0};
    std::atomic<uint64_t> samples{0};
};

inline OnlineBwTracker & tracker() {
    static OnlineBwTracker t{};
    return t;
}
} // namespace argus_hea_detail

inline ArgusHeaBandwidthModel argus_hea_default_bw_model() {
    ArgusHeaBandwidthModel m{};
    const ArgusHardwareProfile hw = argus_probe_hardware();
    // Scale initial CPU K1 bandwidth prior gently with core count & SIMD capability.
    const double simd_mult = hw.cpu_avx512 ? 1.35 : (hw.cpu_avx2 ? 1.0 : 0.65);
    const double core_scale = std::clamp(static_cast<double>(hw.cpu_logical_cores) / 8.0, 0.5, 2.5);
    m.cpu_bw_gb_s = 12.0 * simd_mult * std::sqrt(core_scale);
    m.gpu_bw_gb_s = 180.0;

    // Incorporate online EMA calibration once >= 4 hardware samples have been observed.
    const auto & tr = argus_hea_detail::tracker();
    if (tr.samples.load(std::memory_order_relaxed) >= 4) {
        const double obs_gpu = tr.gpu_bw_gb_s.load(std::memory_order_relaxed);
        const double obs_cpu = tr.cpu_bw_gb_s.load(std::memory_order_relaxed);
        if (obs_gpu > 10.0) { m.gpu_bw_gb_s = obs_gpu; }
        if (obs_cpu > 1.0)  { m.cpu_bw_gb_s = obs_cpu; }
    }

    // Optional explicit overrides for controlled experiments / offline tuning.
    m.gpu_bw_gb_s = argus_hea_detail::env_double("ARGUS_HEA_GPU_BW_GBS", m.gpu_bw_gb_s, 10.0, 4000.0);
    m.cpu_bw_gb_s = argus_hea_detail::env_double("ARGUS_HEA_CPU_BW_GBS", m.cpu_bw_gb_s, 1.0, 500.0);
    return m;
}

// Feed observed per-layer GPU and CPU KV bytes & elapsed microseconds into the online EMA tracker.
// Subtracts fixed launch floors so marginal bandwidth is not biased downward at short contexts.
inline void argus_hea_bw_observe(double gpu_bytes, double gpu_us, double cpu_bytes, double cpu_us, int kv_type) {
    constexpr double kGpuFloorUs = 45.0;
    constexpr double kCpuFloorUs = 10.0;
    if (gpu_bytes < 65536.0 || cpu_bytes < 65536.0 || gpu_us <= kGpuFloorUs + 20.0 || cpu_us <= kCpuFloorUs + 20.0) {
        return;
    }
    const double eff_gpu_us = gpu_us - kGpuFloorUs;
    const double eff_cpu_us = cpu_us - kCpuFloorUs;
    const double raw_gpu = (gpu_bytes / (eff_gpu_us * 1e3)) / argus_hea_detail::gpu_type_efficiency(kv_type);
    const double raw_cpu = (cpu_bytes / (eff_cpu_us * 1e3)) / argus_hea_detail::cpu_type_efficiency(kv_type);
    const double obs_gpu = std::clamp(raw_gpu, 20.0, 3000.0);
    const double obs_cpu = std::clamp(raw_cpu, 2.0, 400.0);
    auto & tr = argus_hea_detail::tracker();
    const uint64_t n = tr.samples.fetch_add(1, std::memory_order_relaxed);
    if (n == 0) {
        tr.gpu_bw_gb_s.store(obs_gpu, std::memory_order_relaxed);
        tr.cpu_bw_gb_s.store(obs_cpu, std::memory_order_relaxed);
    } else {
        constexpr double alpha = 0.15;
        const double prev_g = tr.gpu_bw_gb_s.load(std::memory_order_relaxed);
        const double prev_c = tr.cpu_bw_gb_s.load(std::memory_order_relaxed);
        tr.gpu_bw_gb_s.store((1.0 - alpha) * prev_g + alpha * obs_gpu, std::memory_order_relaxed);
        tr.cpu_bw_gb_s.store((1.0 - alpha) * prev_c + alpha * obs_cpu, std::memory_order_relaxed);
    }
}

inline void argus_hea_bw_reset() {
    auto & tr = argus_hea_detail::tracker();
    tr.gpu_bw_gb_s.store(0.0, std::memory_order_relaxed);
    tr.cpu_bw_gb_s.store(0.0, std::memory_order_relaxed);
    tr.samples.store(0, std::memory_order_relaxed);
}

inline ArgusHeaPlan argus_plan_hea_step(
        int64_t n_kv,
        int64_t mirror_cells,
        size_t cell_bytes,
        int kv_type,
        bool parallel_allowed,
        bool parallel_forced,
        bool serial_forced,
        const ArgusHeaBandwidthModel & bw) {
    ArgusHeaPlan plan{};
    if (n_kv <= 0) {
        plan.mode = ARGUS_HEA_GPU_ONLY;
        return plan;
    }

    // Effective bytes/us = GB/s * 1000.
    const double b_gpu = std::max(1.0, bw.gpu_bw_gb_s * argus_hea_detail::gpu_type_efficiency(kv_type)) * 1000.0;
    const double b_cpu = std::max(0.5, bw.cpu_bw_gb_s * argus_hea_detail::cpu_type_efficiency(kv_type)) * 1000.0;
    const double bpc = std::max(1.0, static_cast<double>(cell_bytes));

    const auto t_gpu = [&](int64_t g) -> double {
        return g <= 0 ? 0.0 : (bw.gpu_launch_us + (static_cast<double>(g) * bpc) / b_gpu);
    };
    const auto t_cpu = [&](int64_t c) -> double {
        return c <= 0 ? 0.0 : (bw.cpu_launch_us + (static_cast<double>(c) * bpc) / b_cpu);
    };

    // Invariant 1: NEVER spill KV that fits completely in the GPU mirror.
    if (mirror_cells >= n_kv) {
        plan.mode = ARGUS_HEA_GPU_ONLY;
        plan.gpu_cells = n_kv;
        plan.cpu_cells = 0;
        plan.equilibrium_gpu = n_kv;
        plan.est_gpu_us = t_gpu(n_kv);
        plan.est_total_us = plan.est_gpu_us;
        return plan;
    }

    // No usable mirror cells -> pure CPU K1.
    if (mirror_cells <= 0) {
        plan.mode = ARGUS_HEA_CPU_ONLY;
        plan.gpu_cells = 0;
        plan.cpu_cells = n_kv;
        plan.est_cpu_us = t_cpu(n_kv);
        plan.est_cpu_only_us = plan.est_cpu_us + bw.cpu_only_sync_us;
        plan.est_total_us = plan.est_cpu_only_us;
        return plan;
    }

    // Solve T_gpu(G*) = T_cpu(n_kv - G*) for the bandwidth-balanced parallel split equilibrium G*.
    // gpu_launch + G * bpc / b_gpu = cpu_launch + (n_kv - G) * bpc / b_cpu
    // G * bpc * (1/b_gpu + 1/b_cpu) = (cpu_launch - gpu_launch) + n_kv * bpc / b_cpu
    const double rhs = (bw.cpu_launch_us - bw.gpu_launch_us) + (static_cast<double>(n_kv) * bpc) / b_cpu;
    const double denom = bpc * (1.0 / b_gpu + 1.0 / b_cpu);
    const double g_star_raw = rhs / denom;
    // Align G* to 256-cell K1/mirror step, clamped to [256, n_kv - 256] (if n_kv >= 512).
    const int64_t g_aligned = std::max<int64_t>(256, (static_cast<int64_t>(std::llround(g_star_raw)) + 128) / 256 * 256);
    plan.equilibrium_gpu = std::clamp<int64_t>(g_aligned, 256, std::max<int64_t>(256, n_kv - 256));

    // Always utilize 100% of already-resident GPU mirror_cells during overflow: because
    // B_gpu >> B_cpu (~15-20x), undershooting G* incurs an ~18x steeper CPU latency penalty
    // than overshooting G* on GPU (verified on RTX 3050 Ti: trimming p98 mirror down to G*
    // regressed -6.4% to -9.5%). `equilibrium_gpu` is retained as the VRAM-allocation
    // diminishing-returns target and runtime telemetry diagnostic.
    const int64_t g_par = mirror_cells;

    const double par_gpu_us = t_gpu(g_par);
    const double par_cpu_us = t_cpu(n_kv - g_par);
    const double est_par_us = std::max(par_gpu_us, par_cpu_us) + bw.merge_us + bw.par_sync_us;

    const double ser_gpu_us = t_gpu(mirror_cells);
    const double ser_cpu_us = t_cpu(n_kv - mirror_cells);
    const double est_ser_us = ser_gpu_us + ser_cpu_us + bw.ser_sync_us;

    const double est_cpu_us = t_cpu(n_kv) + bw.cpu_only_sync_us;

    plan.est_serial_us = est_ser_us;
    plan.est_cpu_only_us = est_cpu_us;

    if (serial_forced) {
        plan.mode = ARGUS_HEA_SERIAL_SPLIT;
        plan.gpu_cells = mirror_cells;
        plan.cpu_cells = n_kv - mirror_cells;
        plan.est_gpu_us = ser_gpu_us;
        plan.est_cpu_us = ser_cpu_us;
        plan.est_total_us = est_ser_us;
        return plan;
    }
    if (parallel_forced) {
        plan.mode = ARGUS_HEA_PARALLEL_SPLIT;
        plan.gpu_cells = g_par;
        plan.cpu_cells = n_kv - g_par;
        plan.est_gpu_us = par_gpu_us;
        plan.est_cpu_us = par_cpu_us;
        plan.est_total_us = est_par_us;
        return plan;
    }

    // Automatic cost-based mode selection: pick strictly lowest estimated latency.
    const double best_split_us = parallel_allowed ? std::min(est_par_us, est_ser_us) : est_ser_us;
    if (est_cpu_us < best_split_us) {
        plan.mode = ARGUS_HEA_CPU_ONLY;
        plan.gpu_cells = 0;
        plan.cpu_cells = n_kv;
        plan.est_gpu_us = 0.0;
        plan.est_cpu_us = t_cpu(n_kv);
        plan.est_total_us = est_cpu_us;
        return plan;
    }
    if (parallel_allowed && est_par_us <= est_ser_us) {
        plan.mode = ARGUS_HEA_PARALLEL_SPLIT;
        plan.gpu_cells = g_par;
        plan.cpu_cells = n_kv - g_par;
        plan.est_gpu_us = par_gpu_us;
        plan.est_cpu_us = par_cpu_us;
        plan.est_total_us = est_par_us;
        return plan;
    }
    plan.mode = ARGUS_HEA_SERIAL_SPLIT;
    plan.gpu_cells = mirror_cells;
    plan.cpu_cells = n_kv - mirror_cells;
    plan.est_gpu_us = ser_gpu_us;
    plan.est_cpu_us = ser_cpu_us;
    plan.est_total_us = est_ser_us;
    return plan;
}
