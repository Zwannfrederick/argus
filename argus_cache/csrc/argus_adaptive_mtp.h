// Opt-in closed-loop Adaptive MTP (Multi-Token Prediction) draft-length controller.
// Default OFF (ARGUS_ADAPTIVE_MTP=0): preserves exact stock fixed draft length unless enabled.
//
// Design (calibrated to Phase II A100/L4 physical Qwen4-35B-A3B measurements):
// - 100% lossless verification: modulates ONLY `n_draft in [0, n_draft_max]` between steps.
// - Single-layer MTP heads (e.g., Qwen4-35B-A3B `n_layer_nextn == 1`) use calibrated `n=1..2`
//   bounds because ARGETRC unique experts per layer grow 8.0 -> 28.9 at n=6 (+2.4x..2.6x step cost).
// - Net-benefit closed loop: tracks acceptance EMA alongside verification duration (`verify_ms`)
//   and effective accepted+target tokens/sec (`eff_tok_s`), stepping down when higher `n_draft`
//   costs more verification latency than its accepted-token gain.
// - Low-K + MTP safety gate: blocks `moe_top_k < K_default` + MTP by default (prevents observed
//   distribution-shift acceptance collapse and early EOS); requires explicit override
//   (`ARGUS_MTP_ALLOW_LOW_K=1` or per-request `argus_mtp_allow_low_k: true`).
#pragma once

#include "argus_telemetry.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

enum ArgusMtpTaskClass : int32_t {
    ARGUS_MTP_TASK_CHAT = 0, // Normal chat / prose: [1, 2] init 1 on 1-layer MTP
    ARGUS_MTP_TASK_CODE = 1, // Code completion: [1, 2] init 2 on 1-layer MTP
    ARGUS_MTP_TASK_JSON = 2, // JSON / tool calling / grammar: [1, 2] init 2 on 1-layer MTP
    ARGUS_MTP_TASK_MATH = 3, // Hard math / deep reasoning / VoC-DEEP: [1, 2] init 1
    ARGUS_MTP_TASK_OFF  = 4, // Explicit disable or low-K guard block
};

struct ArgusMtpTaskBounds {
    int n_min  = 1;
    int n_init = 1;
    int n_max  = 2;
};

inline ArgusMtpTaskBounds argus_mtp_bounds_for_task(
        ArgusMtpTaskClass cls,
        int               server_cap,
        int               mtp_layers = 1) {
    if (server_cap <= 0 || cls == ARGUS_MTP_TASK_OFF) {
        return {0, 0, 0};
    }
    const int layers = std::max(1, mtp_layers);
    ArgusMtpTaskBounds b{};
    if (layers <= 1) {
        // Phase II calibrated 1-layer MTP policy (Qwen4-35B-A3B optimum: n=1..2).
        switch (cls) {
            case ARGUS_MTP_TASK_CODE:
            case ARGUS_MTP_TASK_JSON:
                b = {1, 2, 2};
                break;
            case ARGUS_MTP_TASK_MATH:
            case ARGUS_MTP_TASK_CHAT:
            default:
                b = {1, 1, 2};
                break;
        }
    } else {
        // Multi-layer MTP heads can probe wider windows while still starting conservatively.
        switch (cls) {
            case ARGUS_MTP_TASK_CODE:
            case ARGUS_MTP_TASK_JSON:
                b = {1, 2, std::min(2 * layers, 6)};
                break;
            case ARGUS_MTP_TASK_MATH:
                b = {1, 1, 2};
                break;
            case ARGUS_MTP_TASK_CHAT:
            default:
                b = {1, 2, std::min(layers + 1, 4)};
                break;
        }
    }
    b.n_max  = std::min(b.n_max, server_cap);
    b.n_min  = std::min(b.n_min, b.n_max);
    b.n_init = std::clamp(b.n_init, b.n_min, b.n_max);
    return b;
}

inline ArgusMtpTaskClass argus_mtp_parse_policy(const char * raw) {
    if (!raw || !*raw) { return ARGUS_MTP_TASK_CHAT; }
    if (std::strcmp(raw, "code") == 0) { return ARGUS_MTP_TASK_CODE; }
    if (std::strcmp(raw, "json") == 0 || std::strcmp(raw, "tools") == 0) { return ARGUS_MTP_TASK_JSON; }
    if (std::strcmp(raw, "math") == 0 || std::strcmp(raw, "reasoning") == 0 || std::strcmp(raw, "deep") == 0) {
        return ARGUS_MTP_TASK_MATH;
    }
    if (std::strcmp(raw, "off") == 0 || std::strcmp(raw, "disabled") == 0) { return ARGUS_MTP_TASK_OFF; }
    return ARGUS_MTP_TASK_CHAT;
}

inline const char * argus_mtp_task_name(ArgusMtpTaskClass cls) {
    switch (cls) {
        case ARGUS_MTP_TASK_CODE: return "code";
        case ARGUS_MTP_TASK_JSON: return "json";
        case ARGUS_MTP_TASK_MATH: return "math";
        case ARGUS_MTP_TASK_OFF:  return "off";
        case ARGUS_MTP_TASK_CHAT:
        default:                  return "chat";
    }
}

// Classify task from prompt / grammar / VoC signals (O(min(len, 512)), zero heap allocation).
inline ArgusMtpTaskClass argus_mtp_infer_task(
        const char * prompt_text,
        size_t       prompt_len,
        bool         has_grammar_or_tools,
        bool         thinking_or_voc_deep,
        bool         voc_fast) {
    if (has_grammar_or_tools) {
        return ARGUS_MTP_TASK_JSON;
    }
    if (thinking_or_voc_deep) {
        return ARGUS_MTP_TASK_MATH;
    }
    if (prompt_text && prompt_len > 0) {
        const size_t scan = std::min<size_t>(prompt_len, 512);
        std::string low;
        low.reserve(scan);
        for (size_t i = 0; i < scan; ++i) {
            low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(prompt_text[i]))));
        }
        if (low.find("```") != std::string::npos ||
            low.find("def ") != std::string::npos ||
            low.find("fn ") != std::string::npos ||
            low.find("class ") != std::string::npos ||
            low.find("#include") != std::string::npos ||
            low.find("function ") != std::string::npos ||
            low.find("refactor") != std::string::npos ||
            low.find("implement ") != std::string::npos) {
            return ARGUS_MTP_TASK_CODE;
        }
        if (low.find("json") != std::string::npos ||
            low.find("schema") != std::string::npos ||
            low.find("tool_call") != std::string::npos) {
            return ARGUS_MTP_TASK_JSON;
        }
        if (low.find("prove ") != std::string::npos ||
            low.find("theorem") != std::string::npos ||
            low.find("integral") != std::string::npos ||
            low.find("equation") != std::string::npos ||
            low.find("math") != std::string::npos) {
            return ARGUS_MTP_TASK_MATH;
        }
    }
    if (voc_fast) {
        return ARGUS_MTP_TASK_CODE;
    }
    return ARGUS_MTP_TASK_CHAT;
}

inline bool argus_adaptive_mtp_env_enabled() {
    const char * v = std::getenv("ARGUS_ADAPTIVE_MTP");
    return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0);
}

inline bool argus_mtp_allow_low_k_env() {
    const char * v = std::getenv("ARGUS_MTP_ALLOW_LOW_K");
    return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0);
}

// Block low-K MoE pruning (`active_k < default_k`) combined with MTP by default due to proven
// distribution shift between K-pruned target logits and full-K-trained MTP draft heads.
inline bool argus_mtp_should_block_low_k(
        int  active_k,
        int  default_k,
        bool explicit_allow_override = false) {
    if (explicit_allow_override || argus_mtp_allow_low_k_env()) {
        return false;
    }
    return default_k > 0 && active_k > 0 && active_k < default_k;
}

struct ArgusAdaptiveMtpController {
    static constexpr size_t kMaxTrackedDraft = 8;

    bool               active             = false;
    bool               low_k_blocked      = false;
    int                mtp_layers         = 1;
    ArgusMtpTaskClass  task_class         = ARGUS_MTP_TASK_CHAT;
    ArgusMtpTaskBounds bounds             = {1, 1, 2};
    int                current_n_draft    = 0;
    float              ema_accept_rate    = 0.55f;
    float              ema_verify_ms      = 0.0f;
    float              ema_eff_tok_s      = 0.0f;
    float              ema_acc_tok_s      = 0.0f;
    int                low_accept_streak  = 0;
    int                cooldown_steps     = 0;
    int                probe_interval     = 16;
    bool               probe_in_flight    = false;

    std::array<float, kMaxTrackedDraft> ema_verify_ms_by_n{};
    std::array<float, kMaxTrackedDraft> ema_eff_tok_s_by_n{};
    std::array<float, kMaxTrackedDraft> ema_acc_tok_s_by_n{};
    std::array<int,   kMaxTrackedDraft> samples_by_n{};

    static constexpr float kEmaAlpha          = 0.25f;
    static constexpr float kGrowThreshold     = 0.72f;
    static constexpr float kShrinkThreshold   = 0.35f;
    static constexpr float kBreakThreshold    = 0.20f;
    static constexpr int   kBreakStreak       = 3;
    static constexpr float kNetBenefitMargin  = 0.97f; // require >=97% of lower-n throughput to stay at higher n
    static constexpr float kNetGrowGuard      = 0.98f; // do not re-grow into a measured slower n+1

    void reset(bool enable, ArgusMtpTaskClass cls, int server_cap, int n_mtp_layers = 1) {
        mtp_layers        = std::max(1, n_mtp_layers);
        low_k_blocked     = false;
        active            = enable && server_cap > 0 && cls != ARGUS_MTP_TASK_OFF;
        task_class        = cls;
        bounds            = argus_mtp_bounds_for_task(cls, server_cap, mtp_layers);
        current_n_draft   = active ? bounds.n_init : (cls == ARGUS_MTP_TASK_OFF ? 0 : server_cap);
        ema_accept_rate   = 0.55f;
        ema_verify_ms     = 0.0f;
        ema_eff_tok_s     = 0.0f;
        ema_acc_tok_s     = 0.0f;
        low_accept_streak = 0;
        cooldown_steps    = 0;
        probe_interval    = 16;
        probe_in_flight   = false;
        ema_verify_ms_by_n.fill(0.0f);
        ema_eff_tok_s_by_n.fill(0.0f);
        ema_acc_tok_s_by_n.fill(0.0f);
        samples_by_n.fill(0);
        if (active) {
            auto & tel = argus_telemetry_state();
            tel.mtp_adaptive_enabled.store(true, std::memory_order_relaxed);
            tel.mtp_last_n_draft.store(current_n_draft, std::memory_order_relaxed);
        }
    }

    // Hard safety bypass when target MoE top-K is pruned below default without experimental override.
    void block_low_k() {
        active          = false;
        low_k_blocked   = true;
        task_class      = ARGUS_MTP_TASK_OFF;
        bounds          = {0, 0, 0};
        current_n_draft = 0;
        auto & tel = argus_telemetry_state();
        tel.mtp_low_k_blocked.fetch_add(1, std::memory_order_relaxed);
        tel.mtp_last_n_draft.store(0, std::memory_order_relaxed);
    }

    // Dynamic VoC Gate coupling mid-request (only affects thinking-budget tiers at full K).
    void apply_voc_hint(bool voc_deep, bool voc_fast, int server_cap) {
        if (!active || low_k_blocked) { return; }
        if (voc_deep && task_class != ARGUS_MTP_TASK_JSON) {
            task_class      = ARGUS_MTP_TASK_MATH;
            bounds          = argus_mtp_bounds_for_task(task_class, server_cap, mtp_layers);
            current_n_draft = std::clamp(current_n_draft, bounds.n_min, bounds.n_max);
        } else if (voc_fast && task_class == ARGUS_MTP_TASK_CHAT) {
            const int fast_cap = (mtp_layers <= 1) ? 2 : std::min(2 * mtp_layers, 4);
            bounds.n_max    = std::min(std::max(bounds.n_max, fast_cap), server_cap);
            current_n_draft = std::clamp(std::max(current_n_draft, bounds.n_max), bounds.n_min, bounds.n_max);
        }
        argus_telemetry_state().mtp_last_n_draft.store(current_n_draft, std::memory_order_relaxed);
    }

    // Query draft token budget for the upcoming decode step (0 = bypass MTP for this step).
    int next_draft_budget(int server_cap) {
        if (low_k_blocked || task_class == ARGUS_MTP_TASK_OFF) {
            return 0;
        }
        if (!active) {
            return server_cap;
        }
        auto & tel = argus_telemetry_state();
        tel.mtp_steps_total.fetch_add(1, std::memory_order_relaxed);
        if (current_n_draft <= 0) {
            if (cooldown_steps > 0) {
                --cooldown_steps;
                tel.mtp_steps_bypassed.fetch_add(1, std::memory_order_relaxed);
                tel.mtp_last_n_draft.store(0, std::memory_order_relaxed);
                return 0;
            }
            probe_in_flight = true;
            tel.mtp_last_n_draft.store(1, std::memory_order_relaxed);
            return std::min(1, server_cap);
        }
        const int budget = std::clamp(current_n_draft, 0, server_cap);
        tel.mtp_last_n_draft.store(budget, std::memory_order_relaxed);
        return budget;
    }

    // Update controller from verified draft outcome (`accepted` in [0, drafted]) and optional
    // verification wall duration `verify_ms` (used for net-benefit tok/s modulation).
    void observe_verification(int drafted, int accepted, float verify_ms = 0.0f) {
        if (!active || drafted <= 0) { return; }
        accepted = std::clamp(accepted, 0, drafted);
        auto & tel = argus_telemetry_state();
        tel.mtp_drafted_total.fetch_add(static_cast<uint64_t>(drafted), std::memory_order_relaxed);
        tel.mtp_accepted_total.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);

        const float rate = static_cast<float>(accepted) / static_cast<float>(drafted);

        if (verify_ms > 0.0f) {
            const float eff_tok_s = (1.0f + static_cast<float>(accepted)) * 1000.0f / verify_ms;
            const float acc_tok_s = static_cast<float>(accepted) * 1000.0f / verify_ms;
            ema_verify_ms = (ema_verify_ms <= 0.0f)
                ? verify_ms
                : (1.0f - kEmaAlpha) * ema_verify_ms + kEmaAlpha * verify_ms;
            ema_eff_tok_s = (ema_eff_tok_s <= 0.0f)
                ? eff_tok_s
                : (1.0f - kEmaAlpha) * ema_eff_tok_s + kEmaAlpha * eff_tok_s;
            ema_acc_tok_s = (ema_acc_tok_s <= 0.0f)
                ? acc_tok_s
                : (1.0f - kEmaAlpha) * ema_acc_tok_s + kEmaAlpha * acc_tok_s;

            const size_t idx = static_cast<size_t>(std::clamp(drafted, 0, static_cast<int>(kMaxTrackedDraft - 1)));
            if (samples_by_n[idx] == 0) {
                ema_verify_ms_by_n[idx] = verify_ms;
                ema_eff_tok_s_by_n[idx] = eff_tok_s;
                ema_acc_tok_s_by_n[idx] = acc_tok_s;
            } else {
                ema_verify_ms_by_n[idx] = (1.0f - kEmaAlpha) * ema_verify_ms_by_n[idx] + kEmaAlpha * verify_ms;
                ema_eff_tok_s_by_n[idx] = (1.0f - kEmaAlpha) * ema_eff_tok_s_by_n[idx] + kEmaAlpha * eff_tok_s;
                ema_acc_tok_s_by_n[idx] = (1.0f - kEmaAlpha) * ema_acc_tok_s_by_n[idx] + kEmaAlpha * acc_tok_s;
            }
            samples_by_n[idx] += 1;

            tel.mtp_last_verify_us.store(static_cast<uint64_t>(ema_verify_ms * 1000.0f), std::memory_order_relaxed);
            tel.mtp_last_eff_tok_s_x100.store(static_cast<uint32_t>(ema_eff_tok_s * 100.0f), std::memory_order_relaxed);
        }

        if (probe_in_flight) {
            probe_in_flight = false;
            if (accepted >= 1) {
                ema_accept_rate   = 0.50f;
                low_accept_streak = 0;
                probe_interval    = 16;
                current_n_draft   = std::max(1, bounds.n_min);
            } else {
                probe_interval  = std::min(probe_interval * 2, 64);
                cooldown_steps  = probe_interval;
                current_n_draft = 0;
            }
            tel.mtp_last_n_draft.store(current_n_draft, std::memory_order_relaxed);
            return;
        }

        ema_accept_rate = (1.0f - kEmaAlpha) * ema_accept_rate + kEmaAlpha * rate;

        const int cur_i = std::clamp(current_n_draft, 0, static_cast<int>(kMaxTrackedDraft - 1));
        const bool cur_slower_than_lower =
            verify_ms > 0.0f &&
            cur_i > bounds.n_min &&
            samples_by_n[static_cast<size_t>(cur_i)] >= 3 &&
            samples_by_n[static_cast<size_t>(cur_i - 1)] >= 2 &&
            ema_eff_tok_s_by_n[static_cast<size_t>(cur_i)] <
                ema_eff_tok_s_by_n[static_cast<size_t>(cur_i - 1)] * kNetBenefitMargin;

        if (ema_accept_rate < kBreakThreshold) {
            ++low_accept_streak;
            if (low_accept_streak >= kBreakStreak) {
                current_n_draft   = 0;
                cooldown_steps    = probe_interval;
                low_accept_streak = 0;
                tel.mtp_circuit_breaks.fetch_add(1, std::memory_order_relaxed);
            } else if (current_n_draft > 1) {
                --current_n_draft;
            }
        } else if (cur_slower_than_lower) {
            // Net-benefit downshift: verification latency outweighs accepted tokens at `n`.
            low_accept_streak = 0;
            --current_n_draft;
        } else if (ema_accept_rate < kShrinkThreshold) {
            low_accept_streak = 0;
            if (current_n_draft > bounds.n_min) {
                --current_n_draft;
            }
        } else if (ema_accept_rate >= kGrowThreshold) {
            low_accept_streak = 0;
            if (current_n_draft < bounds.n_max) {
                const int nxt = current_n_draft + 1;
                const bool next_known_slower =
                    verify_ms > 0.0f &&
                    nxt < static_cast<int>(kMaxTrackedDraft) &&
                    samples_by_n[static_cast<size_t>(nxt)] >= 2 &&
                    samples_by_n[static_cast<size_t>(cur_i)] >= 2 &&
                    ema_eff_tok_s_by_n[static_cast<size_t>(nxt)] <
                        ema_eff_tok_s_by_n[static_cast<size_t>(cur_i)] * kNetGrowGuard;
                if (!next_known_slower) {
                    ++current_n_draft;
                }
            }
        } else {
            low_accept_streak = 0;
        }

        tel.mtp_last_n_draft.store(current_n_draft, std::memory_order_relaxed);
    }
};
