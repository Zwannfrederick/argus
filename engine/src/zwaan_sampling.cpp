// Zwaan Native Sampling & Per-Sequence Stop State (Z1.0 / Z1.1).
// Zero external dependencies and zero global mutable state.

#include "zwaan_sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace zwaan::native {

namespace {

// Compute longest suffix of `text` that is a non-empty strict prefix of any stop sequence
// (starting at a UTF-8 codepoint boundary so emitted prefixes remain valid UTF-8).
size_t longest_stop_prefix_holdback(
        const std::string & text,
        const std::vector<std::string> & stops) {
    size_t max_hold = 0;
    for (const auto & s : stops) {
        if (s.empty()) { continue; }
        const size_t lim = std::min(text.size(), s.size() - 1);
        for (size_t k = lim; k > max_hold; --k) {
            if (text.compare(text.size() - k, k, s, 0, k) == 0) {
                max_hold = k;
                break;
            }
        }
    }
    // Expand holdback leftward if landing in the middle of a multi-byte UTF-8 sequence.
    while (max_hold < text.size() &&
           (static_cast<uint8_t>(text[text.size() - max_hold]) & 0xC0u) == 0x80u) {
        ++max_hold;
    }
    return max_hold;
}

} // namespace

void Pcg32Rng::seed(uint64_t seed_val, uint64_t stream_seq) {
    state_ = 0u;
    inc_   = (stream_seq << 1u) | 1u;
    (void)next_u32();
    state_ += seed_val;
    (void)next_u32();
}

uint32_t Pcg32Rng::next_u32() {
    const uint64_t oldstate = state_;
    state_ = oldstate * 6364136223846793005ULL + inc_;
    const uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
    const uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
}

double Pcg32Rng::next_f01() {
    // 32-bit uniform double strictly in [0.0, 1.0).
    return static_cast<double>(next_u32()) * (1.0 / 4294967296.0);
}

bool SamplingConfig::validate(std::string * err_out) const {
    auto fail = [&](const std::string & msg) {
        if (err_out) { *err_out = msg; }
        return false;
    };
    if (!std::isfinite(temperature) || temperature < 0.0f) {
        return fail("temperature must be finite and >= 0.0");
    }
    if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) {
        return fail("top_p must be finite and in (0.0, 1.0]");
    }
    if (!std::isfinite(min_p) || min_p < 0.0f || min_p > 1.0f) {
        return fail("min_p must be finite and in [0.0, 1.0]");
    }
    if (!std::isfinite(repeat_penalty) || repeat_penalty <= 0.0f) {
        return fail("repeat_penalty must be finite and > 0.0");
    }
    if (!std::isfinite(frequency_penalty)) {
        return fail("frequency_penalty must be finite");
    }
    if (!std::isfinite(presence_penalty)) {
        return fail("presence_penalty must be finite");
    }
    if (repeat_last_n < -1) {
        return fail("repeat_last_n must be >= -1");
    }
    return true;
}

bool SamplingConfig::has_penalties() const {
    return (repeat_last_n != 0) &&
           (repeat_penalty != 1.0f || frequency_penalty != 0.0f || presence_penalty != 0.0f);
}

bool SamplingConfig::is_greedy() const {
    return (temperature <= 0.0f) || (top_k == 1);
}

void SequenceSamplerState::reset(uint32_t seed, uint64_t stream_seq) {
    rng_.seed(seed, stream_seq);
    last_seed_     = seed;
    seeded_        = true;
    explicit_seed_ = false;
    clear_stream_state();
}

void SequenceSamplerState::set_explicit_seed(uint32_t seed, uint64_t stream_seq) {
    rng_.seed(seed, stream_seq);
    last_seed_     = seed;
    seeded_        = true;
    explicit_seed_ = true;
}

void SequenceSamplerState::ensure_seeded(uint32_t seed, uint64_t stream_seq) {
    if (!seeded_) {
        rng_.seed(seed, stream_seq);
        last_seed_     = seed;
        seeded_        = true;
        explicit_seed_ = false;
        return;
    }
    if (explicit_seed_ && seed == 0u) {
        return;
    }
    if (last_seed_ != seed) {
        rng_.seed(seed, stream_seq);
        last_seed_     = seed;
        seeded_        = true;
        explicit_seed_ = false;
    }
}

void SequenceSamplerState::set_stop_tokens(std::vector<int32_t> tokens) {
    stop_tokens_ = std::move(tokens);
}

void SequenceSamplerState::set_stop_sequences(std::vector<std::string> sequences) {
    stop_sequences_.clear();
    for (auto & s : sequences) {
        if (!s.empty()) {
            stop_sequences_.push_back(std::move(s));
        }
    }
}

bool SequenceSamplerState::is_stop_token(int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) != stop_tokens_.end();
}

void SequenceSamplerState::clear_stream_state() {
    utf8_.reset();
    text_pending_.clear();
    stopped_by_seq_ = false;
    matched_stop_seq_.clear();
}

std::string SequenceSamplerState::push_bytes(const char * data, size_t len) {
    if (stopped_by_seq_ || !data || len == 0) {
        return {};
    }
    const std::string decoded = utf8_.push(std::string(data, len));
    if (decoded.empty()) {
        return {};
    }
    text_pending_.append(decoded);

    if (stop_sequences_.empty()) {
        std::string out = std::move(text_pending_);
        text_pending_.clear();
        return out;
    }

    // Find earliest occurrence of any registered stop sequence.
    size_t earliest_pos = std::string::npos;
    std::string earliest_stop;
    for (const auto & stop : stop_sequences_) {
        const size_t pos = text_pending_.find(stop);
        if (pos != std::string::npos &&
            (earliest_pos == std::string::npos || pos < earliest_pos ||
             (pos == earliest_pos && stop.size() > earliest_stop.size()))) {
            earliest_pos  = pos;
            earliest_stop = stop;
        }
    }

    if (earliest_pos != std::string::npos) {
        stopped_by_seq_   = true;
        matched_stop_seq_ = std::move(earliest_stop);
        std::string out   = text_pending_.substr(0, earliest_pos);
        text_pending_.clear();
        return out;
    }

    const size_t hold = longest_stop_prefix_holdback(text_pending_, stop_sequences_);
    const size_t emit = text_pending_.size() - hold;
    std::string out   = text_pending_.substr(0, emit);
    text_pending_.erase(0, emit);
    return out;
}

std::string SequenceSamplerState::finish_stream() {
    if (stopped_by_seq_) {
        utf8_.reset();
        text_pending_.clear();
        return {};
    }
    const std::string tail_utf8 = utf8_.flush();
    text_pending_.append(tail_utf8);
    if (!stop_sequences_.empty() && !text_pending_.empty()) {
        size_t earliest_pos = std::string::npos;
        std::string earliest_stop;
        for (const auto & stop : stop_sequences_) {
            const size_t pos = text_pending_.find(stop);
            if (pos != std::string::npos &&
                (earliest_pos == std::string::npos || pos < earliest_pos)) {
                earliest_pos  = pos;
                earliest_stop = stop;
            }
        }
        if (earliest_pos != std::string::npos) {
            stopped_by_seq_   = true;
            matched_stop_seq_ = std::move(earliest_stop);
            std::string out   = text_pending_.substr(0, earliest_pos);
            text_pending_.clear();
            return out;
        }
    }
    std::string out = std::move(text_pending_);
    text_pending_.clear();
    return out;
}

bool sample_logits(
        const float *                   logits,
        int32_t                         n_vocab,
        const SamplingConfig &          cfg,
        const int32_t *                 recent_tokens,
        size_t                          n_recent_tokens,
        Pcg32Rng &                      rng,
        std::vector<SamplerCandidate> & scratch,
        int32_t &                       out_token,
        std::string &                   err_out) {
    if (!cfg.validate(&err_out)) {
        return false;
    }
    if (!logits || n_vocab <= 0) {
        err_out = "logits pointer null or n_vocab <= 0";
        return false;
    }

    std::vector<std::pair<int32_t, int32_t>> sorted_counts;
    if (cfg.has_penalties() && recent_tokens && n_recent_tokens > 0) {
        const size_t window = (cfg.repeat_last_n < 0)
            ? n_recent_tokens
            : std::min(n_recent_tokens, static_cast<size_t>(cfg.repeat_last_n));
        const size_t start = n_recent_tokens - window;
        std::unordered_map<int32_t, int32_t> counts;
        counts.reserve(std::min<size_t>(window, 256u));
        for (size_t i = start; i < n_recent_tokens; ++i) {
            const int32_t tok = recent_tokens[i];
            if (tok >= 0 && tok < n_vocab) {
                counts[tok] += 1;
            }
        }
        sorted_counts.assign(counts.begin(), counts.end());
        std::sort(sorted_counts.begin(), sorted_counts.end(),
                  [](const auto & a, const auto & b) { return a.first < b.first; });
    }

    auto apply_token_penalty = [&](float v, int32_t count) -> float {
        if (cfg.repeat_penalty != 1.0f) {
            v = (v > 0.0f) ? (v / cfg.repeat_penalty) : (v * cfg.repeat_penalty);
        }
        v -= static_cast<float>(count) * cfg.frequency_penalty;
        v -= cfg.presence_penalty;
        return v;
    };

    // Greedy path: O(vocab) linear scan, deterministic tie-breaking (lowest ID wins).
    if (cfg.is_greedy()) {
        int32_t best_id = -1;
        float   best_v  = -std::numeric_limits<float>::infinity();
        size_t  ci      = 0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            while (ci < sorted_counts.size() && sorted_counts[ci].first < i) { ++ci; }
            float v = logits[i];
            if (std::isnan(v)) { continue; }
            if (std::isinf(v)) {
                if (v > 0.0f) {
                    err_out = "non-finite (+inf) logit encountered during sampling";
                    return false;
                }
                continue; // -Inf masked token
            }
            if (ci < sorted_counts.size() && sorted_counts[ci].first == i) {
                v = apply_token_penalty(v, sorted_counts[ci].second);
            }
            if (best_id < 0 || v > best_v) {
                best_v  = v;
                best_id = i;
            }
        }
        if (best_id < 0 || !std::isfinite(best_v)) {
            err_out = "no finite logits available for greedy sampling";
            return false;
        }
        out_token = best_id;
        return true;
    }

    // Stochastic path: collect finite candidates, check for +Inf, apply penalties.
    scratch.clear();
    scratch.reserve(static_cast<size_t>(n_vocab));
    size_t ci = 0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        while (ci < sorted_counts.size() && sorted_counts[ci].first < i) { ++ci; }
        float v = logits[i];
        if (std::isnan(v)) { continue; }
        if (std::isinf(v)) {
            if (v > 0.0f) {
                err_out = "non-finite (+inf) logit encountered during sampling";
                return false;
            }
            continue; // -Inf masked token
        }
        if (ci < sorted_counts.size() && sorted_counts[ci].first == i) {
            v = apply_token_penalty(v, sorted_counts[ci].second);
        }
        scratch.push_back({i, v});
    }
    if (scratch.empty()) {
        err_out = "no finite logits available for sampling";
        return false;
    }

    auto cand_cmp = [](const SamplerCandidate & a, const SamplerCandidate & b) {
        if (a.logit != b.logit) { return a.logit > b.logit; }
        return a.id < b.id; // deterministic lowest-ID tie-break
    };

    size_t k = scratch.size();
    if (cfg.top_k > 0 && static_cast<size_t>(cfg.top_k) < k) {
        k = static_cast<size_t>(cfg.top_k);
        std::partial_sort(
            scratch.begin(),
            scratch.begin() + static_cast<ptrdiff_t>(k),
            scratch.end(),
            cand_cmp);
        scratch.resize(k);
    } else {
        std::sort(scratch.begin(), scratch.end(), cand_cmp);
    }

    const float  max_l = scratch[0].logit;
    const double inv_t = 1.0 / static_cast<double>(cfg.temperature);
    // Reuse `logit` field temporarily in `probs` vector to avoid mutating or overflowing stack.
    std::vector<double> probs(k);
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const double scaled = (static_cast<double>(scratch[i].logit) - static_cast<double>(max_l)) * inv_t;
        // Clamp exponent argument to avoid underflow/overflow edge cases.
        const double p = (scaled < -700.0) ? 0.0 : std::exp(scaled);
        probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        out_token = scratch[0].id;
        return true;
    }

    size_t keep = k;
    if (cfg.min_p > 0.0f && cfg.min_p <= 1.0f) {
        const double thresh = (probs[0] / sum) * static_cast<double>(cfg.min_p);
        keep = 1;
        while (keep < k && (probs[keep] / sum) >= thresh) {
            ++keep;
        }
    }

    if (cfg.top_p < 1.0f) {
        double kept_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            kept_sum += probs[i];
        }
        double cum = 0.0;
        size_t top_p_keep = 0;
        for (size_t i = 0; i < keep; ++i) {
            cum += probs[i] / kept_sum;
            ++top_p_keep;
            if (cum >= static_cast<double>(cfg.top_p)) {
                break;
            }
        }
        keep = std::max<size_t>(1u, top_p_keep);
    }

    double final_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        final_sum += probs[i];
    }
    if (!(final_sum > 0.0) || !std::isfinite(final_sum)) {
        out_token = scratch[0].id;
        return true;
    }

    const double target = rng.next_f01() * final_sum;
    double accum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        accum += probs[i];
        if (accum >= target) {
            out_token = scratch[i].id;
            return true;
        }
    }
    out_token = scratch[keep - 1].id;
    return true;
}

} // namespace zwaan::native
