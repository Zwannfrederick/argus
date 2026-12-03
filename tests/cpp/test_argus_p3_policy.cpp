#include "argus_config.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static void set_env_var(const char * k, const char * v) {
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
}

static void clear_p3_env() {
    for (const char * k : {
             "ARGUS_AUTO", "ARGUS_PREFILL", "ARGUS_P3_COALESCE",
             "ARGUS_P3_MIN_TOKENS", "ARGUS_P3_MIN_TOKENS_BY_K"}) {
        unsetenv(k);
    }
    argus_reset_config();
}

int main() {
    // 1. ARGUS_P3_COALESCE defaults ON when layer_prefill is active, OFF when batches, explicitly overridable.
    clear_p3_env();
    {
        set_env_var("ARGUS_AUTO", "1");
        const ArgusConfig cfg = argus_get_config();
        assert(cfg.layer_prefill);
        assert(!cfg.p3_coalesce_explicit);
        assert(argus_p3_coalesce_from_config(cfg) == true);
    }
    {
        set_env_var("ARGUS_AUTO", "1");
        set_env_var("ARGUS_P3_COALESCE", "0");
        const ArgusConfig cfg = argus_get_config();
        assert(cfg.p3_coalesce_explicit);
        assert(argus_p3_coalesce_from_config(cfg) == false);
    }
    {
        set_env_var("ARGUS_AUTO", "1");
        set_env_var("ARGUS_P3_COALESCE", "off");
        assert(argus_p3_coalesce_from_config(argus_get_config()) == false);
        set_env_var("ARGUS_P3_COALESCE", "false");
        assert(argus_p3_coalesce_from_config(argus_get_config()) == false);
        set_env_var("ARGUS_P3_COALESCE", "true");
        assert(argus_p3_coalesce_from_config(argus_get_config()) == true);
    }
    {
        clear_p3_env();
        set_env_var("ARGUS_PREFILL", "batches");
        assert(argus_p3_coalesce_from_config(argus_get_config()) == false);
        set_env_var("ARGUS_P3_COALESCE", "1");
        assert(argus_p3_coalesce_from_config(argus_get_config()) == true);
    }

    // 2. Separate CPU_REPACK vs mmap safe fallback policies (no calibration curve).
    clear_p3_env();
    {
        set_env_var("ARGUS_AUTO", "1");
        const ArgusConfig cfg = argus_get_config();
        const char * pol = nullptr;

        // Cold mmap -> 64
        assert(argus_p3_effective_min_tokens(cfg, false, true, 0.20, 8, 8, &pol) == 64u);
        assert(std::string(pol) == "mmap_cold");

        // Warm mmap -> 256 (K8), 512 (K4), 512 (K2)
        assert(argus_p3_effective_min_tokens(cfg, false, true, 0.95, 8, 8, &pol) == 256u);
        assert(std::string(pol) == "fallback_mmap");
        assert(argus_p3_effective_min_tokens(cfg, false, true, 0.95, 4, 8, &pol) == 512u);
        assert(argus_p3_effective_min_tokens(cfg, false, true, 0.95, 2, 8, &pol) == 512u);

        // Uncalibrated CPU_REPACK -> conservative hardware-agnostic 512 / ~736 / 1024
        const uint32_t r8 = argus_p3_effective_min_tokens(cfg, true, false, 1.0, 8, 8, &pol);
        const uint32_t r4 = argus_p3_effective_min_tokens(cfg, true, false, 1.0, 4, 8, &pol);
        const uint32_t r2 = argus_p3_effective_min_tokens(cfg, true, false, 1.0, 2, 8, &pol);
        assert(std::string(pol) == "fallback_repack");
        assert(r8 == 512u);
        assert(r4 > r8 && r4 == 736u);
        assert(r2 > r4 && r2 == 1024u);
    }

    // 3. Calibrated K-curve lookup & piecewise-linear interpolation.
    clear_p3_env();
    {
        set_env_var("ARGUS_AUTO", "1");
        set_env_var("ARGUS_P3_MIN_TOKENS_BY_K", "8:640,2:1400,4:1050");
        const ArgusConfig cfg = argus_get_config();
        const char * pol = nullptr;
        assert(argus_p3_effective_min_tokens(cfg, true, false, 1.0, 8, 8, &pol) == 640u);
        assert(std::string(pol) == "calibrated");
        assert(argus_p3_effective_min_tokens(cfg, true, false, 1.0, 4, 8, &pol) == 1050u);
        assert(argus_p3_effective_min_tokens(cfg, true, false, 1.0, 2, 8, &pol) == 1400u);
        // Interpolated K=6 -> midpoint of (4:1050, 8:640) = 845
        assert(argus_p3_effective_min_tokens(cfg, true, false, 1.0, 6, 8, &pol) == 845u);
        // Default k_active=0 falls back to k_default=8 -> 640
        assert(argus_p3_effective_min_tokens(cfg, true, false, 1.0, 0, 8, &pol) == 640u);
        // Cold mmap still overrides calibrated curve to avoid random disk faults
        assert(argus_p3_effective_min_tokens(cfg, false, true, 0.15, 2, 8, &pol) == 64u);
        assert(std::string(pol) == "mmap_cold");
    }

    // 4. Explicit integer ARGUS_P3_MIN_TOKENS always takes precedence over calibrated curve.
    clear_p3_env();
    {
        set_env_var("ARGUS_AUTO", "1");
        set_env_var("ARGUS_P3_MIN_TOKENS", "128");
        set_env_var("ARGUS_P3_MIN_TOKENS_BY_K", "2:1400,8:640");
        const ArgusConfig cfg = argus_get_config();
        const char * pol = nullptr;
        assert(argus_p3_effective_min_tokens(cfg, true, false, 1.0, 2, 8, &pol) == 128u);
        assert(std::string(pol) == "explicit");
    }

    // 5. Invalid env strings throw cleanly instead of silently ignoring.
    clear_p3_env();
    {
        bool threw = false;
        set_env_var("ARGUS_P3_COALESCE", "maybe");
        try { (void) argus_get_config(); } catch (const std::runtime_error &) { threw = true; }
        assert(threw);
    }
    clear_p3_env();
    {
        bool threw = false;
        set_env_var("ARGUS_P3_MIN_TOKENS_BY_K", "bad_entry");
        try { (void) argus_get_config(); } catch (const std::runtime_error &) { threw = true; }
        assert(threw);
    }

    clear_p3_env();
    std::printf("test_argus_p3_policy: ALL PASS\n");
    return 0;
}
