// libargus unified configuration and autonomous resource planner.
// Replaces scattered environment checks with one coherent configuration struct, programmatic
// override hooks, and an autonomous mode (ARGUS_AUTO=1) that activates K1 CPU decode, S1
// device mirrors, P2 GPU prefill, and P3 layer-major prefill with phase-shared VRAM sizing.
#pragma once

#include "argus_hetero.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct ArgusConfig {
    bool auto_mode = false;          // ARGUS_AUTO=1: zero-config autonomous orchestration
    bool k1_enabled = false;         // ARGUS_KV_CPU_ATTENTION=k1 (or auto_mode)
    int64_t k1_max_tokens = 16;      // ARGUS_K1_MAX_TOKENS
    bool vram_auto = false;          // ARGUS_KV_VRAM_BYTES=auto (or auto_mode)
    size_t vram_bytes = 0;           // Explicit ARGUS_KV_VRAM_BYTES budget
    size_t vram_margin = size_t(256) << 20; // ARGUS_KV_VRAM_MARGIN (256 MiB default)
    bool margin_explicit = false;    // True when ARGUS_KV_VRAM_MARGIN was set by caller
    bool prefill_on_gpu = false;     // ARGUS_KV_PREFILL=gpu (or auto_mode)
    bool layer_prefill = false;      // ARGUS_PREFILL=layers (or auto_mode)
    bool layer_prefill_explicit = false; // True only when ARGUS_PREFILL=layers was explicitly set by caller
    bool p3_coalesce = false;        // ARGUS_P3_COALESCE: defaults ON when layer_prefill is active; explicit 0/off disables
    bool p3_coalesce_explicit = false;
    bool madv_random = false;        // ARGUS_MADV_RANDOM=1: apply POSIX_MADV_RANDOM to host MoE expert tensors
    bool hetero_sched = false;       // ARGUS_HETERO_SCHED=1: adaptive VRAM/ubatch reservation + async split DMA (or auto_mode)
    bool hetero_overlap = false;     // ARGUS_HETERO_OVERLAP=1: parallel GPU shared-expert & CPU routed-expert execution (or auto_mode)
    bool hea_parallel = false;       // ARGUS_HEA_PARALLEL=1: parallel heterogeneous exact attention (GPU || CPU + GPU LSE merge)
    bool hea_parallel_explicit = false;
    int64_t p3_min_tokens = 256;     // ARGUS_P3_MIN_TOKENS: min batch tokens for P3 GPU prefill (integer or "auto")
    bool p3_adaptive = true;         // True when ARGUS_P3_MIN_TOKENS is unset or "auto"
    std::vector<std::pair<int32_t, uint32_t>> p3_min_tokens_by_k; // ARGUS_P3_MIN_TOKENS_BY_K: sorted (k, min_tokens) calibration curve
    int p3_buffers = 0;              // ARGUS_P3_BUFFERS: 0=auto (2 if VRAM permits), 1=single, 2=double-buffered async DMA
    size_t p3_chunk_bytes = size_t(2) << 20; // ARGUS_P3_CHUNK_MIB: 1..16 MiB bounce chunk (default 2 MiB)
    bool p3_log = false;             // ARGUS_P3_LOG=1: log every P3 sub-batch engagement to stderr for benchmarking
    bool adaptive_mtp = false;       // ARGUS_ADAPTIVE_MTP=1: opt-in closed-loop Adaptive MTP draft controller
    int mmap_policy = 0;             // ARGUS_MMAP_POLICY: 0=default(madv_random), 1=normal, 2=sequential
    bool dynamic_ram = true;         // ARGUS_DYNAMIC_RAM=1: elastic host MoE RAM window expanding/shrinking with MemAvailable
    size_t ram_reserve_bytes = size_t(3456) << 20; // ARGUS_RAM_RESERVE_MIB: explicit host RAM reserve (dynamic 6% of RAM when unset)
    bool ram_reserve_explicit = false;
    bool moe_split_opt = true;       // ARGUS_MOE_SPLIT_OPT: default ON (0 disables CPU MoE decode split optimization)
    bool rs_gpu_opt = true;          // ARGUS_RS_GPU_OPT: default ON (0 disables GPU recurrent state opt under -nkvo)
    bool idx_gpu_opt = true;         // ARGUS_IDX_GPU_OPT: default ON (0 disables GPU indexer KV opt under -nkvo)
};

namespace argus_detail {
inline std::mutex & config_mutex() {
    static std::mutex m;
    return m;
}

inline ArgusConfig & override_slot() {
    static ArgusConfig cfg{};
    return cfg;
}

inline bool & has_override_slot() {
    static bool flag = false;
    return flag;
}

inline bool str_eq(const char * a, const char * b) {
    return a && std::strcmp(a, b) == 0;
}

inline size_t parse_bytes(const char * name, const char * text) {
    size_t value = 0;
    const char * end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{}) {
        throw std::invalid_argument(std::string(name) + " must be a byte count");
    }
    if (*parsed.ptr) {
        const char * suffix = parsed.ptr;
        if (str_eq(suffix, "K") || str_eq(suffix, "k") || str_eq(suffix, "KiB")) { value <<= 10; }
        else if (str_eq(suffix, "M") || str_eq(suffix, "m") || str_eq(suffix, "MiB")) { value <<= 20; }
        else if (str_eq(suffix, "G") || str_eq(suffix, "g") || str_eq(suffix, "GiB")) { value <<= 30; }
        else { throw std::invalid_argument(std::string(name) + " must be a byte count"); }
    }
    return value;
}

inline bool parse_auto_flag() {
    const char * text = std::getenv("ARGUS_AUTO");
    if (!text || !*text || str_eq(text, "0") || str_eq(text, "off")) { return false; }
    if (str_eq(text, "1") || str_eq(text, "on")) { return true; }
    throw std::invalid_argument("ARGUS_AUTO must be 0, 1, off, or on");
}

inline std::vector<std::pair<int32_t, uint32_t>> parse_p3_min_tokens_by_k(const char * text) {
    std::vector<std::pair<int32_t, uint32_t>> out;
    if (!text || !*text) { return out; }
    const char * p = text;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') { ++p; }
        if (!*p) { break; }
        const char * colon = std::strchr(p, ':');
        if (!colon || colon == p) {
            throw std::runtime_error("ARGUS_P3_MIN_TOKENS_BY_K entries must have format K:MIN_TOKENS");
        }
        int32_t k = 0;
        const auto pk = std::from_chars(p, colon, k);
        if (pk.ec != std::errc{} || pk.ptr != colon || k <= 0 || k > 512) {
            throw std::runtime_error("ARGUS_P3_MIN_TOKENS_BY_K K must be an integer in 1..512");
        }
        const char * val_start = colon + 1;
        const char * val_end = val_start;
        while (*val_end && *val_end != ',' && *val_end != ' ' && *val_end != '\t') { ++val_end; }
        uint32_t min_tok = 0;
        const auto pv = std::from_chars(val_start, val_end, min_tok);
        if (pv.ec != std::errc{} || pv.ptr != val_end || min_tok == 0 || min_tok > 65536) {
            throw std::runtime_error("ARGUS_P3_MIN_TOKENS_BY_K MIN_TOKENS must be an integer in 1..65536");
        }
        bool updated = false;
        for (auto & kv : out) {
            if (kv.first == k) { kv.second = min_tok; updated = true; break; }
        }
        if (!updated) { out.emplace_back(k, min_tok); }
        p = val_end;
    }
    std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    return out;
}
} // namespace argus_detail

inline void argus_set_config(const ArgusConfig & cfg) {
    std::lock_guard<std::mutex> guard(argus_detail::config_mutex());
    argus_detail::override_slot() = cfg;
    argus_detail::has_override_slot() = true;
}

inline void argus_reset_config() {
    std::lock_guard<std::mutex> guard(argus_detail::config_mutex());
    argus_detail::override_slot() = ArgusConfig{};
    argus_detail::has_override_slot() = false;
}

inline ArgusConfig argus_get_config() {
    using argus_detail::str_eq;
    {
        std::lock_guard<std::mutex> guard(argus_detail::config_mutex());
        if (argus_detail::has_override_slot()) { return argus_detail::override_slot(); }
    }
    ArgusConfig cfg{};
    cfg.auto_mode = argus_detail::parse_auto_flag();

    if (const char * k1 = std::getenv("ARGUS_KV_CPU_ATTENTION"); k1 && *k1) {
        if (str_eq(k1, "k1")) { cfg.k1_enabled = true; }
        else if (str_eq(k1, "stock")) { cfg.k1_enabled = false; }
        else { throw std::runtime_error("ARGUS_KV_CPU_ATTENTION must be stock or k1"); }
    } else {
        cfg.k1_enabled = cfg.auto_mode;
    }

    if (const char * mt = std::getenv("ARGUS_K1_MAX_TOKENS"); mt && *mt) {
        char * end = nullptr;
        const long val = std::strtol(mt, &end, 10);
        if (end == mt || *end || val <= 0) {
            throw std::runtime_error("ARGUS_K1_MAX_TOKENS must be a positive integer");
        }
        cfg.k1_max_tokens = val;
    }

    if (const char * vb = std::getenv("ARGUS_KV_VRAM_BYTES"); vb && *vb) {
        if (str_eq(vb, "auto")) { cfg.vram_auto = true; }
        else { cfg.vram_bytes = argus_detail::parse_bytes("ARGUS_KV_VRAM_BYTES", vb); }
    } else if (cfg.auto_mode) {
        cfg.vram_auto = true;
    }

    if (const char * vm = std::getenv("ARGUS_KV_VRAM_MARGIN"); vm && *vm) {
        cfg.vram_margin = argus_detail::parse_bytes("ARGUS_KV_VRAM_MARGIN", vm);
        cfg.margin_explicit = true;
    }

    if (const char * pf = std::getenv("ARGUS_KV_PREFILL"); pf && *pf) {
        if (str_eq(pf, "gpu")) { cfg.prefill_on_gpu = true; }
        else if (str_eq(pf, "cpu")) { cfg.prefill_on_gpu = false; }
        else { throw std::runtime_error("ARGUS_KV_PREFILL must be cpu or gpu"); }
    } else {
        cfg.prefill_on_gpu = cfg.auto_mode;
    }

    if (const char * lp = std::getenv("ARGUS_PREFILL"); lp && *lp) {
        if (str_eq(lp, "layers")) { cfg.layer_prefill = true; cfg.layer_prefill_explicit = true; }
        else if (str_eq(lp, "batches")) { cfg.layer_prefill = false; cfg.layer_prefill_explicit = false; }
        else { throw std::runtime_error("ARGUS_PREFILL must be batches or layers"); }
    } else {
        cfg.layer_prefill = cfg.auto_mode;
        cfg.layer_prefill_explicit = false;
    }

    if (const char * pc = std::getenv("ARGUS_P3_COALESCE"); pc && *pc) {
        if (str_eq(pc, "1") || str_eq(pc, "on") || str_eq(pc, "true")) {
            cfg.p3_coalesce = true;
            cfg.p3_coalesce_explicit = true;
        } else if (str_eq(pc, "0") || str_eq(pc, "off") || str_eq(pc, "false")) {
            cfg.p3_coalesce = false;
            cfg.p3_coalesce_explicit = true;
        } else {
            throw std::runtime_error("ARGUS_P3_COALESCE must be 0, 1, off, on, false, or true");
        }
    } else {
        cfg.p3_coalesce = cfg.layer_prefill;
        cfg.p3_coalesce_explicit = false;
    }

    // Removed in 1.0 (approximate attention, hot-expert pinning): refuse rather than run exact
    // while the caller believes otherwise.
    for (const char * gone : {"ARGUS_KV_SKIP_EPS", "ARGUS_E1", "ARGUS_MULTIPOLE", "ARGUS_TOP_R", "ARGUS_MOE_CACHE",
                              "ARGUS_HOT_EXPERTS"}) {
        if (const char * v = std::getenv(gone); v && *v) {
            throw std::runtime_error(std::string(gone) + " was removed in ARGUS 1.0; unset it");
        }
    }

    if (const char * mr = std::getenv("ARGUS_MADV_RANDOM"); mr && *mr) {
        if (str_eq(mr, "1") || str_eq(mr, "on")) { cfg.madv_random = true; }
        else if (str_eq(mr, "0") || str_eq(mr, "off")) { cfg.madv_random = false; }
        else { throw std::runtime_error("ARGUS_MADV_RANDOM must be 0, 1, off, or on"); }
    } else {
        // Default to MADV_NORMAL on file-backed mmap so Linux readahead streams
        // sequential prefill and clustered expert faults instead of 4 KB random IO.
        cfg.madv_random = false;
    }

    if (const char * hs = std::getenv("ARGUS_HETERO_SCHED"); hs && *hs) {
        if (str_eq(hs, "1") || str_eq(hs, "on")) { cfg.hetero_sched = true; }
        else if (str_eq(hs, "0") || str_eq(hs, "off")) { cfg.hetero_sched = false; }
        else { throw std::runtime_error("ARGUS_HETERO_SCHED must be 0, 1, off, or on"); }
    } else {
        cfg.hetero_sched = cfg.auto_mode;
    }

    if (const char * ho = std::getenv("ARGUS_HETERO_OVERLAP"); ho && *ho) {
        if (str_eq(ho, "1") || str_eq(ho, "on")) { cfg.hetero_overlap = true; }
        else if (str_eq(ho, "0") || str_eq(ho, "off")) { cfg.hetero_overlap = false; }
        else { throw std::runtime_error("ARGUS_HETERO_OVERLAP must be 0, 1, off, or on"); }
    } else {
        cfg.hetero_overlap = cfg.auto_mode || cfg.hetero_sched;
    }

    if (const char * hp = std::getenv("ARGUS_HEA_PARALLEL"); hp && *hp) {
        if (str_eq(hp, "1") || str_eq(hp, "on") || str_eq(hp, "true")) {
            cfg.hea_parallel = true;
            cfg.hea_parallel_explicit = true;
        } else if (str_eq(hp, "0") || str_eq(hp, "off") || str_eq(hp, "false")) {
            cfg.hea_parallel = false;
            cfg.hea_parallel_explicit = true;
        } else {
            throw std::runtime_error("ARGUS_HEA_PARALLEL must be 0, 1, off, on, false, or true");
        }
    } else {
        cfg.hea_parallel = cfg.hetero_overlap;
        cfg.hea_parallel_explicit = false;
    }

    if (const char * pm = std::getenv("ARGUS_P3_MIN_TOKENS"); pm && *pm) {
        if (str_eq(pm, "auto")) {
            cfg.p3_adaptive = true;
            cfg.p3_min_tokens = 256;
        } else {
            char * end = nullptr;
            const long val = std::strtol(pm, &end, 10);
            if (end == pm || *end || val <= 0) {
                throw std::runtime_error("ARGUS_P3_MIN_TOKENS must be 'auto' or a positive integer");
            }
            cfg.p3_adaptive = false;
            cfg.p3_min_tokens = val;
        }
    }

    if (const char * pmk = std::getenv("ARGUS_P3_MIN_TOKENS_BY_K"); pmk && *pmk) {
        cfg.p3_min_tokens_by_k = argus_detail::parse_p3_min_tokens_by_k(pmk);
    }

    if (const char * pb = std::getenv("ARGUS_P3_BUFFERS"); pb && *pb) {
        if (str_eq(pb, "auto")) { cfg.p3_buffers = 0; }
        else if (str_eq(pb, "1")) { cfg.p3_buffers = 1; }
        else if (str_eq(pb, "2")) { cfg.p3_buffers = 2; }
        else { throw std::runtime_error("ARGUS_P3_BUFFERS must be auto, 1, or 2"); }
    }

    if (const char * pc = std::getenv("ARGUS_P3_CHUNK_MIB"); pc && *pc) {
        char * end = nullptr;
        const long val = std::strtol(pc, &end, 10);
        if (end == pc || *end || val < 1 || val > 16) {
            throw std::runtime_error("ARGUS_P3_CHUNK_MIB must be an integer in 1..16");
        }
        cfg.p3_chunk_bytes = static_cast<size_t>(val) << 20;
    }

    if (const char * pl = std::getenv("ARGUS_P3_LOG"); pl && *pl) {
        if (str_eq(pl, "1") || str_eq(pl, "on")) { cfg.p3_log = true; }
        else if (str_eq(pl, "0") || str_eq(pl, "off")) { cfg.p3_log = false; }
        else { throw std::runtime_error("ARGUS_P3_LOG must be 0, 1, off, or on"); }
    }

    if (const char * am = std::getenv("ARGUS_ADAPTIVE_MTP"); am && *am) {
        if (str_eq(am, "1") || str_eq(am, "on") || str_eq(am, "true")) { cfg.adaptive_mtp = true; }
        else if (str_eq(am, "0") || str_eq(am, "off") || str_eq(am, "false")) { cfg.adaptive_mtp = false; }
        else { throw std::runtime_error("ARGUS_ADAPTIVE_MTP must be 0, 1, off, on, false, or true"); }
    }

    if (const char * pol = std::getenv("ARGUS_MMAP_POLICY"); pol && *pol) {
        if (str_eq(pol, "random"))          { cfg.madv_random = true;  cfg.mmap_policy = 0; }
        else if (str_eq(pol, "normal"))     { cfg.madv_random = false; cfg.mmap_policy = 1; }
        else if (str_eq(pol, "sequential")) { cfg.madv_random = false; cfg.mmap_policy = 2; }
        else { throw std::runtime_error("ARGUS_MMAP_POLICY must be random, normal, or sequential"); }
    }

    if (const char * dr = std::getenv("ARGUS_DYNAMIC_RAM"); dr && *dr) {
        if (str_eq(dr, "1") || str_eq(dr, "on")) { cfg.dynamic_ram = true; }
        else if (str_eq(dr, "0") || str_eq(dr, "off")) { cfg.dynamic_ram = false; }
        else { throw std::runtime_error("ARGUS_DYNAMIC_RAM must be 0, 1, off, or on"); }
    }

    if (const char * rm = std::getenv("ARGUS_RAM_RESERVE_MIB"); rm && *rm) {
        char * end = nullptr;
        const long val = std::strtol(rm, &end, 10);
        if (end == rm || *end || val < 512) {
            throw std::runtime_error("ARGUS_RAM_RESERVE_MIB must be an integer >= 512");
        }
        cfg.ram_reserve_bytes = static_cast<size_t>(val) << 20;
        cfg.ram_reserve_explicit = true;
    }

    if (const char * ms = std::getenv("ARGUS_MOE_SPLIT_OPT"); ms && *ms) {
        cfg.moe_split_opt = !str_eq(ms, "0") && !str_eq(ms, "off") && !str_eq(ms, "false");
    }
    if (const char * rs = std::getenv("ARGUS_RS_GPU_OPT"); rs && *rs) {
        cfg.rs_gpu_opt = !str_eq(rs, "0") && !str_eq(rs, "off") && !str_eq(rs, "false");
    }
    if (const char * ix = std::getenv("ARGUS_IDX_GPU_OPT"); ix && *ix) {
        cfg.idx_gpu_opt = !str_eq(ix, "0") && !str_eq(ix, "off") && !str_eq(ix, "false");
    }

    return cfg;
}

namespace argus_detail {
inline const ArgusConfig * & active_ctx_config_slot() {
    thread_local const ArgusConfig * ptr = nullptr;
    return ptr;
}
} // namespace argus_detail

// Context-scoped zero-overhead config binding: eliminates mutex + getenv() on graph/prefill/decode hot paths.
struct ArgusConfigScope {
    const ArgusConfig * prev;
    explicit ArgusConfigScope(const ArgusConfig * cfg) : prev(argus_detail::active_ctx_config_slot()) {
        argus_detail::active_ctx_config_slot() = cfg;
    }
    ~ArgusConfigScope() { argus_detail::active_ctx_config_slot() = prev; }
    ArgusConfigScope(const ArgusConfigScope &) = delete;
    ArgusConfigScope & operator=(const ArgusConfigScope &) = delete;
};

inline const ArgusConfig * argus_active_config_ptr() {
    return argus_detail::active_ctx_config_slot();
}

inline ArgusConfig argus_active_config() {
    if (const ArgusConfig * p = argus_detail::active_ctx_config_slot()) { return *p; }
    return argus_get_config();
}

inline bool argus_p3_coalesce_from_config(const ArgusConfig & cfg) {
    return cfg.p3_coalesce_explicit ? cfg.p3_coalesce : cfg.layer_prefill;
}

inline uint32_t argus_p3_round_32(double v) {
    return static_cast<uint32_t>(std::llround(v / 32.0)) * 32u;
}

// Compute effective minimum prompt batch tokens required to engage P3 layer-major prefill.
// Separation of policies:
//   1. Explicit integer ARGUS_P3_MIN_TOKENS always takes precedence.
//   2. Cold file-backed mmap (residency < 50%) stays at 64 tokens to prevent random page faults.
//   3. Fingerprint-matched calibration curve (ARGUS_P3_MIN_TOKENS_BY_K) interpolates across K.
//   4. Uncalibrated safe fallbacks separate CPU_REPACK (RAM-resident) vs warm mmap without
//      hardcoding machine-specific thresholds.
inline uint32_t argus_p3_effective_min_tokens(
        const ArgusConfig & cfg,
        bool is_repack,
        bool is_file_mapped,
        double residency,
        int32_t k_active,
        int32_t k_default,
        const char ** policy_out = nullptr) {
    if (!cfg.p3_adaptive) {
        if (policy_out) { *policy_out = "explicit"; }
        return static_cast<uint32_t>(std::clamp<int64_t>(cfg.p3_min_tokens, 1, 65536));
    }
    if (is_file_mapped && !is_repack && residency < 0.50) {
        if (policy_out) { *policy_out = "mmap_cold"; }
        return 64u;
    }
    const int32_t eff_k = (k_active > 0) ? k_active : k_default;
    if (!cfg.p3_min_tokens_by_k.empty()) {
        if (policy_out) { *policy_out = "calibrated"; }
        const auto & curve = cfg.p3_min_tokens_by_k;
        const int32_t qk = (eff_k > 0) ? eff_k : curve.back().first;
        uint32_t raw = curve.back().second;
        if (qk <= curve.front().first) {
            raw = curve.front().second;
        } else if (qk >= curve.back().first) {
            raw = curve.back().second;
        } else {
            for (size_t i = 1; i < curve.size(); ++i) {
                if (qk <= curve[i].first) {
                    const int32_t k0 = curve[i - 1].first;
                    const int32_t k1 = curve[i].first;
                    const double t0 = static_cast<double>(curve[i - 1].second);
                    const double t1 = static_cast<double>(curve[i].second);
                    const double frac = (k1 > k0) ? static_cast<double>(qk - k0) / static_cast<double>(k1 - k0) : 0.0;
                    raw = static_cast<uint32_t>(std::llround(t0 + frac * (t1 - t0)));
                    break;
                }
            }
        }
        return std::clamp<uint32_t>(raw, 64u, 4096u);
    }
    if (is_repack || !is_file_mapped) {
        if (policy_out) { *policy_out = "fallback_repack"; }
        double base = 512.0;
        if (k_active > 0 && k_default > k_active) {
            base *= std::sqrt(static_cast<double>(k_default) / static_cast<double>(k_active));
        }
        return std::clamp<uint32_t>(argus_p3_round_32(base), 256u, 1536u);
    }
    if (policy_out) { *policy_out = "fallback_mmap"; }
    double base = 256.0;
    if (k_active > 0 && k_default > k_active) {
        base *= std::min(2.0, static_cast<double>(k_default) / static_cast<double>(k_active));
    }
    return std::clamp<uint32_t>(argus_p3_round_32(base), 256u, 512u);
}

// Compute the phase-shared VRAM arena budget after GGML compute buffers are already reserved.
inline size_t argus_plan_vram_budget(size_t free_vram, size_t shared_expert_bytes, const ArgusConfig & cfg,
                                     size_t full_kv_bytes = 0, size_t total_vram = 0, size_t buft_alignment = 256) {
    return argus_plan_hetero_vram_budget(free_vram, shared_expert_bytes, full_kv_bytes,
                                         cfg.vram_margin, cfg.margin_explicit, total_vram, buft_alignment);
}

