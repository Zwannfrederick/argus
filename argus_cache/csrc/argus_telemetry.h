// Lock-free runtime telemetry counters for libargus (header-only so standalone kernel tests link cleanly).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

struct ArgusTelemetrySnapshot {
    uint64_t kv_mirror_cells = 0;
    uint64_t kv_total_cells = 0;
    uint64_t kv_mirror_bytes = 0;
    uint64_t kv_budget_bytes = 0;
    uint64_t s1_gpu_calls = 0;
    uint64_t s1_split_calls = 0;
    uint64_t s1_parallel_calls = 0;
    uint64_t s1_serial_calls = 0;
    uint64_t hea_last_gpu_cells = 0;
    uint64_t hea_last_total_cells = 0;
    uint64_t hea_last_equilibrium_cells = 0;
    uint8_t  hea_last_mode = 0;
    uint64_t hea_last_cell_bytes = 0;
    int32_t  hea_last_kv_type = 0;
    uint64_t k1_cpu_calls = 0;
    uint64_t p3_calls = 0;
    uint64_t p3_tokens_total = 0;
    uint64_t p3_arena_bytes = 0;
    bool p3_ready = false;
    int32_t p3_buffers_active = 0;
    uint64_t p3_dma_overlapped_layers = 0;
    int32_t ram_pinned_layers = 0;
    int32_t ram_total_layers = 0;
    uint64_t ram_pinned_bytes = 0;
    uint64_t ram_total_bytes = 0;
    uint64_t ram_reclaimed_bytes = 0;
    bool ram_loop_prioritized = false;
    uint32_t active_moe_top_k = 0;
    bool active_moe_top_k_per_layer = false;
    bool mtp_adaptive_enabled = false;
    uint64_t mtp_steps_total = 0;
    uint64_t mtp_steps_bypassed = 0;
    uint64_t mtp_drafted_total = 0;
    uint64_t mtp_accepted_total = 0;
    int32_t mtp_last_n_draft = 0;
    uint64_t mtp_circuit_breaks = 0;
    uint64_t mtp_low_k_blocked = 0;
    uint64_t mtp_last_verify_us = 0;
    uint32_t mtp_last_eff_tok_s_x100 = 0;
};

struct ArgusTelemetryState {
    std::atomic<uint64_t> kv_mirror_cells{0};
    std::atomic<uint64_t> kv_total_cells{0};
    std::atomic<uint64_t> kv_mirror_bytes{0};
    std::atomic<uint64_t> kv_budget_bytes{0};
    std::atomic<uint64_t> s1_gpu_calls{0};
    std::atomic<uint64_t> s1_split_calls{0};
    std::atomic<uint64_t> s1_parallel_calls{0};
    std::atomic<uint64_t> s1_serial_calls{0};
    std::atomic<uint64_t> hea_last_gpu_cells{0};
    std::atomic<uint64_t> hea_last_total_cells{0};
    std::atomic<uint64_t> hea_last_equilibrium_cells{0};
    std::atomic<uint8_t>  hea_last_mode{0};
    std::atomic<uint64_t> hea_last_cell_bytes{0};
    std::atomic<int32_t>  hea_last_kv_type{0};
    std::atomic<uint64_t> k1_cpu_calls{0};
    std::atomic<uint64_t> p3_calls{0};
    std::atomic<uint64_t> p3_tokens_total{0};
    std::atomic<uint64_t> p3_arena_bytes{0};
    std::atomic<bool> p3_ready{false};
    std::atomic<int32_t> p3_buffers_active{0};
    std::atomic<uint64_t> p3_dma_overlapped_layers{0};
    std::atomic<int32_t> ram_pinned_layers{0};
    std::atomic<int32_t> ram_total_layers{0};
    std::atomic<uint64_t> ram_pinned_bytes{0};
    std::atomic<uint64_t> ram_total_bytes{0};
    std::atomic<uint64_t> ram_reclaimed_bytes{0};
    std::atomic<bool> ram_loop_prioritized{false};
    std::atomic<uint32_t> active_moe_top_k{0};
    std::atomic<bool> active_moe_top_k_per_layer{false};
    std::atomic<bool> mtp_adaptive_enabled{false};
    std::atomic<uint64_t> mtp_steps_total{0};
    std::atomic<uint64_t> mtp_steps_bypassed{0};
    std::atomic<uint64_t> mtp_drafted_total{0};
    std::atomic<uint64_t> mtp_accepted_total{0};
    std::atomic<int32_t> mtp_last_n_draft{0};
    std::atomic<uint64_t> mtp_circuit_breaks{0};
    std::atomic<uint64_t> mtp_low_k_blocked{0};
    std::atomic<uint64_t> mtp_last_verify_us{0};
    std::atomic<uint32_t> mtp_last_eff_tok_s_x100{0};
};

inline ArgusTelemetryState & argus_telemetry_state() {
    static ArgusTelemetryState st{};
    return st;
}

inline ArgusTelemetrySnapshot argus_get_telemetry_snapshot() {
    const auto & s = argus_telemetry_state();
    ArgusTelemetrySnapshot out{};
    out.kv_mirror_cells      = s.kv_mirror_cells.load(std::memory_order_relaxed);
    out.kv_total_cells       = s.kv_total_cells.load(std::memory_order_relaxed);
    out.kv_mirror_bytes      = s.kv_mirror_bytes.load(std::memory_order_relaxed);
    out.kv_budget_bytes      = s.kv_budget_bytes.load(std::memory_order_relaxed);
    out.s1_gpu_calls         = s.s1_gpu_calls.load(std::memory_order_relaxed);
    out.s1_split_calls       = s.s1_split_calls.load(std::memory_order_relaxed);
    out.s1_parallel_calls    = s.s1_parallel_calls.load(std::memory_order_relaxed);
    out.s1_serial_calls      = s.s1_serial_calls.load(std::memory_order_relaxed);
    out.hea_last_gpu_cells   = s.hea_last_gpu_cells.load(std::memory_order_relaxed);
    out.hea_last_total_cells = s.hea_last_total_cells.load(std::memory_order_relaxed);
    out.hea_last_equilibrium_cells = s.hea_last_equilibrium_cells.load(std::memory_order_relaxed);
    out.hea_last_mode        = s.hea_last_mode.load(std::memory_order_relaxed);
    out.hea_last_cell_bytes  = s.hea_last_cell_bytes.load(std::memory_order_relaxed);
    out.hea_last_kv_type     = s.hea_last_kv_type.load(std::memory_order_relaxed);
    out.k1_cpu_calls         = s.k1_cpu_calls.load(std::memory_order_relaxed);
    out.p3_calls             = s.p3_calls.load(std::memory_order_relaxed);
    out.p3_tokens_total      = s.p3_tokens_total.load(std::memory_order_relaxed);
    out.p3_arena_bytes       = s.p3_arena_bytes.load(std::memory_order_relaxed);
    out.p3_ready             = s.p3_ready.load(std::memory_order_relaxed);
    out.p3_buffers_active    = s.p3_buffers_active.load(std::memory_order_relaxed);
    out.p3_dma_overlapped_layers = s.p3_dma_overlapped_layers.load(std::memory_order_relaxed);
    out.ram_pinned_layers    = s.ram_pinned_layers.load(std::memory_order_relaxed);
    out.ram_total_layers     = s.ram_total_layers.load(std::memory_order_relaxed);
    out.ram_pinned_bytes     = s.ram_pinned_bytes.load(std::memory_order_relaxed);
    out.ram_total_bytes      = s.ram_total_bytes.load(std::memory_order_relaxed);
    out.ram_reclaimed_bytes  = s.ram_reclaimed_bytes.load(std::memory_order_relaxed);
    out.ram_loop_prioritized = s.ram_loop_prioritized.load(std::memory_order_relaxed);
    out.active_moe_top_k     = s.active_moe_top_k.load(std::memory_order_relaxed);
    out.active_moe_top_k_per_layer = s.active_moe_top_k_per_layer.load(std::memory_order_relaxed);
    out.mtp_adaptive_enabled = s.mtp_adaptive_enabled.load(std::memory_order_relaxed);
    out.mtp_steps_total      = s.mtp_steps_total.load(std::memory_order_relaxed);
    out.mtp_steps_bypassed   = s.mtp_steps_bypassed.load(std::memory_order_relaxed);
    out.mtp_drafted_total    = s.mtp_drafted_total.load(std::memory_order_relaxed);
    out.mtp_accepted_total   = s.mtp_accepted_total.load(std::memory_order_relaxed);
    out.mtp_last_n_draft     = s.mtp_last_n_draft.load(std::memory_order_relaxed);
    out.mtp_circuit_breaks   = s.mtp_circuit_breaks.load(std::memory_order_relaxed);
    out.mtp_low_k_blocked    = s.mtp_low_k_blocked.load(std::memory_order_relaxed);
    out.mtp_last_verify_us   = s.mtp_last_verify_us.load(std::memory_order_relaxed);
    out.mtp_last_eff_tok_s_x100 = s.mtp_last_eff_tok_s_x100.load(std::memory_order_relaxed);
    return out;
}
