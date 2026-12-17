// G0.4 Dynamic VRAM/RAM admission, cgroup v2, Linux PSI, residency anti-double-count,
// cost-vs-benefit buf=2/buf=1/batch-major selection, and fallback validation unit tests.
#include "argus_admission.h"
#include "argus_hetero.h"

#include <cassert>
#include <cmath>
#include <cstdio>

static constexpr size_t MiB = size_t(1) << 20;
static constexpr size_t GiB = size_t(1) << 30;

static ArgusHostMemorySnapshot healthy_host_32g() {
    ArgusHostMemorySnapshot h{};
    h.mem_total_bytes     = 32 * GiB;
    h.mem_available_bytes = 24 * GiB;
    h.file_cached_bytes   = 18 * GiB;
    h.swap_total_bytes    = 4 * GiB;
    h.swap_free_bytes     = 4 * GiB;
    h.proc_rss_bytes      = 2 * GiB;
    h.proc_rss_anon_bytes = 1 * GiB;
    h.proc_rss_file_bytes = 1 * GiB;
    h.psi_available       = true;
    h.psi_some_avg10      = 0.0;
    h.psi_full_avg10      = 0.0;
    return h;
}

int main() {
    // 1. Parser verification: meminfo, proc status (VmSize != RSS != RssAnon != RssFile), PSI, cgroup v2.
    {
        ArgusHostMemorySnapshot s{};
        argus_parse_meminfo_text(
            "MemTotal:       32768000 kB\n"
            "MemAvailable:   24576000 kB\n"
            "Buffers:          524288 kB\n"
            "Cached:         16777216 kB\n"
            "Shmem:            262144 kB\n"
            "SwapTotal:       4194304 kB\n"
            "SwapFree:        4000000 kB\n",
            s);
        assert(s.mem_total_bytes == 32768000ULL << 10);
        assert(s.mem_available_bytes == 24576000ULL << 10);
        assert(s.file_cached_bytes == (16777216ULL + 524288ULL - 262144ULL) << 10);
        assert(s.swap_total_bytes == 4194304ULL << 10);
        assert(s.swap_free_bytes == 4000000ULL << 10);

        argus_parse_proc_status_text(
            "VmSize: 67108864 kB\n"
            "VmRSS:  18874368 kB\n"
            "RssAnon: 2097152 kB\n"
            "RssFile: 16777216 kB\n"
            "VmSwap:        0 kB\n",
            s);
        assert(s.proc_vm_size_bytes == 67108864ULL << 10);
        assert(s.proc_rss_anon_bytes == 2097152ULL << 10);
        assert(s.proc_rss_file_bytes == 16777216ULL << 10);

        argus_parse_psi_memory_text(
            "some avg10=14.25 avg60=3.00 avg300=1.00 total=100\n"
            "full avg10=6.50 avg60=1.50 avg300=0.50 total=50\n",
            s);
        assert(s.psi_available);
        assert(std::fabs(s.psi_some_avg10 - 14.25) < 1e-6);
        assert(std::fabs(s.psi_full_avg10 - 6.50) < 1e-6);
        assert(s.pressure_level() == ARGUS_PRESSURE_ELEVATED);

        // Cgroup v2 stricter cap (8 GiB limit, 6 GiB used, 1 GiB inactive_file => 3 GiB cgroup avail < 24 GiB host)
        argus_parse_cgroup_v2_fields("8589934592\n", "6442450944\n", "anon 5368709120\ninactive_file 1073741824\n", s);
        assert(s.cgroup_limit_bytes == 8 * GiB);
        assert(s.effective_available_bytes() == 3 * GiB);
        // Dynamic OS reserve scales with cgroup limit (6% of 8 GiB = ~491.5 MiB), NOT hardcoded 3 GiB/20 GiB!
        assert(s.dynamic_os_reserve_bytes() >= 480 * MiB && s.dynamic_os_reserve_bytes() <= 512 * MiB);
    }

    // 2. Dynamic VRAM floor scaling (no hardcoded 64/128/144 MiB or 6 GiB profiles)
    {
        const size_t f_4g   = argus_dynamic_vram_floor(1500 * MiB, 3792 * MiB, 256, 1, 256 * MiB, false);
        const size_t f_24g  = argus_dynamic_vram_floor(16000 * MiB, 24576 * MiB, 256, 1, 512 * MiB, false);
        const size_t f_expl = argus_dynamic_vram_floor(1500 * MiB, 3792 * MiB, 256, 1, 192 * MiB, true);
        // 3.5% of 3792 MiB + 2 MiB align ~= 134.7 MiB (allows Qwen4 455 MiB single-buffer cleanly without 128M hack!)
        assert(f_4g >= 120 * MiB && f_4g <= 160 * MiB);
        // 24 GB GPU scales up cleanly without hardcoding GPU names
        assert(f_24g > f_4g && f_24g <= 512 * MiB);
        // Explicit user margin always respected
        assert(f_expl == 192 * MiB);

        // Dynamic ubatch selection: 4 GB tight VRAM caps 32K ubatch to 512; 24 GB keeps 2048!
        assert(argus_hetero_select_ubatch(2048, 32768, 1750 * MiB, 3824 * MiB, false) == 512);
        assert(argus_hetero_select_ubatch(2048, 32768, 16000 * MiB, 24576 * MiB, false) == 2048);
    }

    // 3. Sufficient VRAM & RAM + multi-ubatch -> P3_DOUBLE admitted
    {
        ArgusP3AdmissionInput in{};
        in.free_vram_bytes            = 1580 * MiB;
        in.total_vram_bytes           = 3792 * MiB;
        in.p3_slot_bytes              = 408 * MiB;
        in.slot0_already_backed       = true; // shared KV arena
        in.n_moe_layers               = 30;
        in.n_tokens                   = 7500;
        in.n_ubatch                   = 512;
        in.host_mem                   = healthy_host_32g();
        in.moe_host_total_bytes       = 12 * GiB;
        in.moe_is_file_mapped         = true;
        in.moe_residency_frac         = 1.0;
        in.hidden_state_staging_bytes = 90 * MiB;

        const auto dec = argus_evaluate_p3_admission(in);
        assert(dec.plan == ARGUS_EXEC_PLAN_P3_DOUBLE && dec.admitted_buffers == 2);
        assert(dec.fallback_budget_valid);
    }

    // 4. Qwen4-like 4 GB tight VRAM (`free=620 MiB`, `slot=455 MiB`, GPU KV persistent):
    //    slot0+floor (~590 MiB) fits, slot0+slot1 (~1047 MiB) does NOT -> P3_SINGLE dynamically (no 128M hack!).
    {
        ArgusP3AdmissionInput in{};
        in.free_vram_bytes            = 620 * MiB;
        in.total_vram_bytes           = 3792 * MiB;
        in.p3_slot_bytes              = 455 * MiB;
        in.slot0_already_backed       = false;
        in.n_moe_layers               = 40;
        in.n_tokens                   = 7389;
        in.n_ubatch                   = 512;
        in.host_mem                   = healthy_host_32g();
        in.moe_host_total_bytes       = 17 * GiB;
        in.moe_is_file_mapped         = true;
        in.moe_residency_frac         = 0.98;
        in.hidden_state_staging_bytes = 230 * MiB;

        const auto dec = argus_evaluate_p3_admission(in);
        assert(dec.plan == ARGUS_EXEC_PLAN_P3_SINGLE && dec.admitted_buffers == 1);
        assert(dec.reason == "admitted_p3_single_slot1_vram_tight");
    }

    // 5. Benefit-vs-cost guard: 1 host MoE layer cannot overlap L+1 DMA -> P3_SINGLE even with huge VRAM!
    {
        ArgusP3AdmissionInput in{};
        in.free_vram_bytes      = 16 * GiB;
        in.total_vram_bytes     = 24 * GiB;
        in.p3_slot_bytes        = 455 * MiB;
        in.n_moe_layers         = 1;
        in.n_tokens             = 4096;
        in.n_ubatch             = 512;
        in.host_mem             = healthy_host_32g();

        const auto dec = argus_evaluate_p3_admission(in);
        assert(dec.plan == ARGUS_EXEC_PLAN_P3_SINGLE && dec.admitted_buffers == 1);
        assert(dec.reason == "admitted_p3_single_few_layers");
    }

    // 6. Benefit-vs-cost guard: single small ubatch under tight VRAM -> P3_SINGLE instead of wasting slot1
    {
        ArgusP3AdmissionInput in{};
        in.free_vram_bytes      = 600 * MiB;
        in.total_vram_bytes     = 3792 * MiB;
        in.p3_slot_bytes        = 408 * MiB;
        in.slot0_already_backed = true;
        in.n_moe_layers         = 30;
        in.n_tokens             = 320;
        in.n_ubatch             = 512;
        in.host_mem             = healthy_host_32g();

        const auto dec = argus_evaluate_p3_admission(in);
        assert(dec.plan == ARGUS_EXEC_PLAN_P3_SINGLE && dec.admitted_buffers == 1);
        assert(dec.reason == "admitted_p3_single_low_overlap_benefit");
    }

    // 7. Anti-double-count check: already-allocated CPU_REPACK (17 GiB anon) with 4 GiB MemAvailable left ->
    //    must NOT subtract 17 GiB again! Admits P3_DOUBLE cleanly.
    {
        ArgusP3AdmissionInput in{};
        in.free_vram_bytes            = 2 * GiB;
        in.total_vram_bytes           = 8 * GiB;
        in.p3_slot_bytes              = 408 * MiB;
        in.n_moe_layers               = 30;
        in.n_tokens                   = 4096;
        in.n_ubatch                   = 512;
        in.host_mem                   = healthy_host_32g();
        in.host_mem.mem_available_bytes = 4 * GiB;
        in.host_mem.proc_rss_anon_bytes = 17 * GiB;
        in.moe_host_total_bytes       = 17 * GiB;
        in.moe_is_file_mapped         = false; // already allocated anon (CPU_REPACK)
        in.hidden_state_staging_bytes = 128 * MiB;
        in.temp_unrepack_bytes        = 16 * MiB;

        const auto dec = argus_evaluate_p3_admission(in);
        assert(dec.plan == ARGUS_EXEC_PLAN_P3_DOUBLE && dec.admitted_buffers == 2);
    }

    // 8. Severe Linux PSI thrashing -> rejects P3 staging -> validated batch-major fallback
    {
        ArgusP3AdmissionInput in{};
        in.free_vram_bytes            = 2 * GiB;
        in.total_vram_bytes           = 8 * GiB;
        in.p3_slot_bytes              = 455 * MiB;
        in.n_moe_layers               = 40;
        in.n_tokens                   = 8192;
        in.n_ubatch                   = 512;
        in.host_mem                   = healthy_host_32g();
        in.host_mem.psi_some_avg10    = 55.0;
        in.host_mem.psi_full_avg10    = 28.0;
        in.hidden_state_staging_bytes = 256 * MiB;

        const auto dec = argus_evaluate_p3_admission(in);
        assert(dec.plan == ARGUS_EXEC_PLAN_BATCH_MAJOR && dec.admitted_buffers == 0);
        assert(dec.fallback_budget_valid);
        assert(dec.reason == "fallback_batch_major_psi_pressure");
    }

    // 9. Tight cgroup v2 cap: host has 24 GiB free, cgroup allows only 512 MiB left (os_reserve=491 MiB),
    //    P3 needs 230 MiB hidden staging (doesn't fit cgroup!), batch-major needs 16 MiB (fits cgroup!) -> BATCH_MAJOR.
    {
        ArgusP3AdmissionInput in{};
        in.free_vram_bytes              = 2 * GiB;
        in.total_vram_bytes             = 8 * GiB;
        in.p3_slot_bytes                = 455 * MiB;
        in.n_moe_layers                 = 40;
        in.n_tokens                     = 7389;
        in.n_ubatch                     = 512;
        in.host_mem                     = healthy_host_32g();
        in.host_mem.cgroup_limit_bytes  = 8 * GiB;
        in.host_mem.cgroup_current_bytes = 7680 * MiB; // 512 MiB left
        in.hidden_state_staging_bytes   = 230 * MiB;
        in.batch_major_ram_delta_bytes  = 16 * MiB;

        const auto dec = argus_evaluate_p3_admission(in);
        assert(dec.plan == ARGUS_EXEC_PLAN_BATCH_MAJOR);
        assert(dec.fallback_budget_valid);
    }

    // 10. Both P3 AND batch-major fallback fail VRAM budget (e.g. batch-major needs +380 MiB workspace that exceeds free VRAM)
    //     -> explicit ARGUS_EXEC_PLAN_REJECT with fallback_budget_valid=false!
    {
        ArgusP3AdmissionInput in{};
        in.free_vram_bytes               = 200 * MiB;
        in.total_vram_bytes              = 3792 * MiB;
        in.p3_slot_bytes                 = 455 * MiB;
        in.compute_workspace_p3_bytes    = 136 * MiB;
        in.compute_workspace_batch_bytes = 520 * MiB; // +384 MiB > 200 MiB free!
        in.n_moe_layers                  = 40;
        in.n_tokens                      = 7389;
        in.n_ubatch                      = 512;
        in.host_mem                      = healthy_host_32g();

        const auto dec = argus_evaluate_p3_admission(in);
        assert(dec.plan == ARGUS_EXEC_PLAN_REJECT);
        assert(!dec.fallback_budget_valid);
        assert(dec.reason == "reject_vram_exhausted");
    }

    // 11. Both P3 AND batch-major fail cgroup RAM budget -> explicit ARGUS_EXEC_PLAN_REJECT!
    {
        ArgusP3AdmissionInput in{};
        in.free_vram_bytes               = 2 * GiB;
        in.total_vram_bytes              = 8 * GiB;
        in.p3_slot_bytes                 = 455 * MiB;
        in.n_moe_layers                  = 40;
        in.n_tokens                      = 7389;
        in.n_ubatch                      = 512;
        in.host_mem                      = healthy_host_32g();
        in.host_mem.cgroup_limit_bytes   = 4 * GiB;
        in.host_mem.cgroup_current_bytes = 3968 * MiB; // only 128 MiB left < 256 MiB reserve
        in.hidden_state_staging_bytes    = 230 * MiB;
        in.batch_major_ram_delta_bytes   = 64 * MiB;

        const auto dec = argus_evaluate_p3_admission(in);
        assert(dec.plan == ARGUS_EXEC_PLAN_REJECT);
        assert(!dec.fallback_budget_valid);
        assert(dec.reason == "reject_ram_or_cgroup_exhausted");
    }

    std::printf("test_argus_admission: ALL 11 CASES PASS\n");
    return 0;
}
