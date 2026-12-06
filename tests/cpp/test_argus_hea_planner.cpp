// Unit tests for P2 Adaptive Bandwidth-Balanced HEA Cost Model & Planner (argus_hea_planner.h).
#include "argus_hea_planner.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
void require(bool cond, const std::string & msg) {
    if (!cond) { throw std::runtime_error(msg); }
}
} // namespace

int main() try {
    ArgusHeaBandwidthModel bw{};
    bw.gpu_bw_gb_s = 180.0;
    bw.cpu_bw_gb_s = 12.0;

    // 1. Invariant 1: KV that fits in GPU mirror MUST stay GPU_ONLY (never spill to CPU).
    {
        const auto p = argus_plan_hea_step(16384, 16384, 512, GGML_TYPE_F16, true, false, false, bw);
        require(p.mode == ARGUS_HEA_GPU_ONLY, "full fit must pick GPU_ONLY");
        require(p.gpu_cells == 16384 && p.cpu_cells == 0, "full fit must keep all cells on GPU");
    }

    // 2. Zero mirror -> CPU_ONLY.
    {
        const auto p = argus_plan_hea_step(12288, 0, 512, GGML_TYPE_F16, true, false, false, bw);
        require(p.mode == ARGUS_HEA_CPU_ONLY, "zero mirror must pick CPU_ONLY");
        require(p.gpu_cells == 0 && p.cpu_cells == 12288, "zero mirror keeps all cells on CPU");
    }

    // 3. VRAM-constrained overflow (mirror < G*): uses full mirror_cells in PARALLEL_SPLIT.
    {
        const auto p = argus_plan_hea_step(75264, 45312, 4096, GGML_TYPE_F16, true, false, false, bw);
        require(p.mode == ARGUS_HEA_PARALLEL_SPLIT, "large overflow should pick PARALLEL_SPLIT");
        require(p.gpu_cells == 45312 && p.cpu_cells == 75264 - 45312, "VRAM-constrained overflow uses full mirror");
        require(p.est_total_us < p.est_serial_us, "parallel estimate must beat serial");
    }

    // 4. Near-fit overflow keeps all resident mirror_cells (avoids 18x CPU bandwidth cliff)
    //    while still reporting accurate type-dependent equilibrium G* diagnostics.
    {
        const auto p_f16 = argus_plan_hea_step(12288, 12032, 512, GGML_TYPE_F16, true, false, false, bw);
        const auto p_q4  = argus_plan_hea_step(12288, 12032, 144, GGML_TYPE_Q4_0, true, false, false, bw);
        require(p_f16.mode == ARGUS_HEA_PARALLEL_SPLIT, "F16 p95 picks PARALLEL_SPLIT");
        require(p_f16.gpu_cells == 12032, "never discard resident GPU mirror cells");
        require(p_f16.equilibrium_gpu < 12032 && p_f16.equilibrium_gpu >= 10240, "F16 equilibrium G* near 87.5%");
        require(p_q4.mode == ARGUS_HEA_PARALLEL_SPLIT && p_q4.gpu_cells == 12032, "Q4_0 p95 keeps resident mirror");
        require(p_q4.equilibrium_gpu < p_f16.equilibrium_gpu, "Q4_0 has lower equilibrium G* due to GPU dequant cost");
    }

    // 5. Dynamic bandwidth adaptation (zero hardcoded 82/18 ratio): changing BW shifts G*.
    {
        ArgusHeaBandwidthModel fast_gpu = bw;
        fast_gpu.gpu_bw_gb_s = 600.0;
        ArgusHeaBandwidthModel slow_gpu = bw;
        slow_gpu.gpu_bw_gb_s = 60.0;
        const auto p_fast = argus_plan_hea_step(32768, 32000, 1024, GGML_TYPE_F16, true, false, false, fast_gpu);
        const auto p_slow = argus_plan_hea_step(32768, 32000, 1024, GGML_TYPE_F16, true, false, false, slow_gpu);
        require(p_fast.equilibrium_gpu > p_slow.equilibrium_gpu + 2048, "higher GPU BW must increase G*");
    }

    // 6. Explicit serial override respected.
    {
        const auto p = argus_plan_hea_step(12288, 6400, 512, GGML_TYPE_F16, true, false, true, bw);
        require(p.mode == ARGUS_HEA_SERIAL_SPLIT && p.gpu_cells == 6400, "serial_forced must select SERIAL_SPLIT");
    }

    // 7. Online EMA bandwidth calibration updates default model smoothly.
    {
        argus_hea_bw_reset();
        for (int i = 0; i < 6; ++i) {
            argus_hea_bw_observe(8.0 * 1024.0 * 1024.0, 20.0 * 10.0, 4.0 * 1024.0 * 1024.0, 200.0, GGML_TYPE_F16);
        }
        const auto obs = argus_hea_default_bw_model();
        require(obs.gpu_bw_gb_s > 30.0 && obs.cpu_bw_gb_s > 15.0, "EMA tracker should reflect observed bandwidths");
        argus_hea_bw_reset();
    }

    std::printf("hea_planner_ok\n");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
