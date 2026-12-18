#pragma once
// Zwaan Native Sampling & Per-Sequence Stop State (Z1.0 / Z1.1).
//
// Zero external dependencies and zero global mutable state.
// - Portable, reproducible per-request PCG32 PRNG (bit-exact across compilers/OSes).
// - Strict parameter range validation + safe NaN / +/-Inf logit handling.
// - Deterministic tie-breaking (lowest token ID wins equal logits).
// - Greedy fast-path flag so callers skip full-vocab D2H when unneeded.
// - Streaming-safe UTF-8 + stop-token / stop-sequence state per sequence.

#include "zwaan_tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

class Pcg32Rng {
public:
    explicit Pcg32Rng(uint64_t seed_val = 42u, uint64_t stream_seq = 1u) {
        seed(seed_val, stream_seq);
    }

    void seed(uint64_t seed_val, uint64_t stream_seq = 1u);
    uint32_t next_u32();
    // Uniform value in [0.0, 1.0) with 32 bits of precision.
    double next_f01();

private:
    uint64_t state_ = 0;
    uint64_t inc_   = 0;
};

struct SamplingConfig {
    float   temperature       = 0.0f;  // 0.0f => deterministic greedy
    int32_t top_k             = 40;    // <= 0 => disabled; 1 => greedy
    float   top_p             = 0.95f; // (0.0f, 1.0f], 1.0f => disabled
    float   min_p             = 0.0f;  // [0.0f, 1.0f], 0.0f => disabled
    float   repeat_penalty    = 1.0f;  // > 0.0f, 1.0f => disabled
    float   frequency_penalty = 0.0f;  // finite, 0.0f => disabled
    float   presence_penalty  = 0.0f;  // finite, 0.0f => disabled
    int32_t repeat_last_n     = 64;    // < 0 => all recent tokens; 0 => disabled
    uint32_t seed             = 42u;

    bool validate(std::string * err_out = nullptr) const;
    bool has_penalties() const;
    bool is_greedy() const;
};

struct SamplerCandidate {
    int32_t id    = 0;
    float   logit = 0.0f;
};

// Per-request/per-sequence mutable sampling state (RNG + stop rules + incremental UTF-8 buffer).
class SequenceSamplerState {
public:
    SequenceSamplerState() = default;

    void reset(uint32_t seed, uint64_t stream_seq = 1u);
    void set_explicit_seed(uint32_t seed, uint64_t stream_seq = 1u);
    void ensure_seeded(uint32_t seed, uint64_t stream_seq = 1u);

    Pcg32Rng & rng() { return rng_; }
    const Pcg32Rng & rng() const { return rng_; }

    void set_stop_tokens(std::vector<int32_t> tokens);
    void set_stop_sequences(std::vector<std::string> sequences);
    const std::vector<int32_t> & stop_tokens() const { return stop_tokens_; }
    const std::vector<std::string> & stop_sequences() const { return stop_sequences_; }

    bool is_stop_token(int32_t token) const;
    bool stopped_by_sequence() const { return stopped_by_seq_; }
    const std::string & matched_stop_sequence() const { return matched_stop_seq_; }

    // Incremental UTF-8 + stop-sequence filter over token byte pieces.
    // Returns only guaranteed-safe, non-stop UTF-8 text; holds back ambiguous prefixes.
    std::string push_bytes(const char * data, size_t len);
    std::string finish_stream();
    void clear_stream_state();

    std::vector<SamplerCandidate> & scratch() { return scratch_; }

private:
    bool                          seeded_         = false;
    bool                          explicit_seed_  = false;
    uint32_t                      last_seed_      = 0;
    Pcg32Rng                      rng_;
    std::vector<int32_t>          stop_tokens_;
    std::vector<std::string>      stop_sequences_;
    StreamingUtf8Decoder          utf8_;
    std::string                   text_pending_;
    bool                          stopped_by_seq_ = false;
    std::string                   matched_stop_seq_;
    std::vector<SamplerCandidate> scratch_;
};

// Sample next token from a host logits buffer using explicit per-sequence state.
// Validates parameters, handles NaN/-Inf/+Inf safely, and breaks ties deterministically
// in favor of the smallest token ID.
bool sample_logits(
    const float *                   logits,
    int32_t                         n_vocab,
    const SamplingConfig &          cfg,
    const int32_t *                 recent_tokens,
    size_t                          n_recent_tokens,
    Pcg32Rng &                      rng,
    std::vector<SamplerCandidate> & scratch,
    int32_t &                       out_token,
    std::string &                   err_out);

} // namespace zwaan::native
