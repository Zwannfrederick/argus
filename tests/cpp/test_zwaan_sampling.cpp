// Z1.0 Native Sampling Unit Tests (Synthetic Logits, RNG Independence, Stop & UTF-8 Stream).
// Compiles cleanly against zwaan_sampling.cpp + zwaan_tokenizer.cpp with zero external deps.

#include "zwaan_sampling.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <vector>

using namespace zwaan::native;

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::cerr << "[FAIL] " << __LINE__ << ": " << (msg) << "\n";           \
        }                                                                          \
    } while (0)

int main() {
    std::vector<SamplerCandidate> scratch;
    std::string err;

    // 1. Greedy determinism & tie-breaking (lowest token ID wins ties)
    {
        std::vector<float> logits = {1.0f, 3.5f, 2.0f, 3.5f, 0.5f};
        SamplingConfig cfg{};
        cfg.temperature = 0.0f;
        Pcg32Rng rng(42);
        int32_t tok = -1;
        CHECK(sample_logits(logits.data(), 5, cfg, nullptr, 0, rng, scratch, tok, err), err);
        CHECK(tok == 1, "tie-break selects lowest token ID 1");

        // top_k == 1 also forces deterministic greedy
        cfg.temperature = 1.2f;
        cfg.top_k = 1;
        tok = -1;
        CHECK(sample_logits(logits.data(), 5, cfg, nullptr, 0, rng, scratch, tok, err), err);
        CHECK(tok == 1, "top_k==1 matches greedy");
    }

    // 2. Parameter range validation
    {
        std::vector<float> logits = {1.0f, 2.0f};
        Pcg32Rng rng(1);
        int32_t tok = -1;
        auto expect_invalid = [&](SamplingConfig bad, const char * label) {
            err.clear();
            const bool ok = sample_logits(logits.data(), 2, bad, nullptr, 0, rng, scratch, tok, err);
            CHECK(!ok && !err.empty(), std::string("rejected invalid: ") + label);
        };
        SamplingConfig c;
        c.temperature = -0.1f; expect_invalid(c, "negative temperature");
        c = {}; c.temperature = std::numeric_limits<float>::quiet_NaN(); expect_invalid(c, "NaN temperature");
        c = {}; c.temperature = std::numeric_limits<float>::infinity(); expect_invalid(c, "Inf temperature");
        c = {}; c.top_p = 0.0f; expect_invalid(c, "top_p == 0");
        c = {}; c.top_p = 1.01f; expect_invalid(c, "top_p > 1");
        c = {}; c.min_p = -0.01f; expect_invalid(c, "min_p < 0");
        c = {}; c.min_p = 1.5f; expect_invalid(c, "min_p > 1");
        c = {}; c.repeat_penalty = 0.0f; expect_invalid(c, "repeat_penalty == 0");
        c = {}; c.repeat_penalty = -1.0f; expect_invalid(c, "repeat_penalty < 0");
        c = {}; c.frequency_penalty = std::numeric_limits<float>::infinity(); expect_invalid(c, "Inf freq_pen");
        c = {}; c.presence_penalty = std::numeric_limits<float>::quiet_NaN(); expect_invalid(c, "NaN pres_pen");
        c = {}; c.repeat_last_n = -2; expect_invalid(c, "repeat_last_n < -1");
    }

    // 3. NaN / -Inf / +Inf logits safety
    {
        const float nan_v  = std::numeric_limits<float>::quiet_NaN();
        const float ninf_v = -std::numeric_limits<float>::infinity();
        const float pinf_v = std::numeric_limits<float>::infinity();

        // Single finite logit amidst NaN and -Inf selects the finite logit
        std::vector<float> mixed = {nan_v, ninf_v, -2.5f, ninf_v, nan_v};
        SamplingConfig cfg{};
        cfg.temperature = 0.8f;
        cfg.top_k = 5;
        cfg.top_p = 0.9f;
        Pcg32Rng rng(7);
        int32_t tok = -1;
        CHECK(sample_logits(mixed.data(), 5, cfg, nullptr, 0, rng, scratch, tok, err), err);
        CHECK(tok == 2, "only finite candidate selected amidst NaN/-Inf");

        // All NaN/-Inf fails cleanly
        std::vector<float> all_bad = {nan_v, ninf_v, nan_v};
        CHECK(!sample_logits(all_bad.data(), 3, cfg, nullptr, 0, rng, scratch, tok, err),
              "all non-finite rejected");

        // +Inf fails cleanly rather than producing exp(+inf - +inf) = NaN
        std::vector<float> has_pinf = {1.0f, pinf_v, 2.0f};
        CHECK(!sample_logits(has_pinf.data(), 3, cfg, nullptr, 0, rng, scratch, tok, err),
              "+inf rejected cleanly");
        cfg.temperature = 0.0f;
        CHECK(!sample_logits(has_pinf.data(), 3, cfg, nullptr, 0, rng, scratch, tok, err),
              "+inf rejected cleanly in greedy");
    }

    // 4. Per-request seed reproducibility & independent RNG streams (no global state)
    {
        std::vector<float> logits = {2.0f, 1.9f, 1.8f, 1.7f, 1.6f, 1.5f};
        SamplingConfig cfg{};
        cfg.temperature = 0.9f;
        cfg.top_k = 0;
        cfg.top_p = 1.0f;

        Pcg32Rng rng_a1(12345u, 1u);
        Pcg32Rng rng_a2(12345u, 1u);
        Pcg32Rng rng_b(99999u, 1u);
        std::vector<int32_t> seq_a1, seq_a2, seq_b;
        for (int step = 0; step < 32; ++step) {
            int32_t ta1 = -1, ta2 = -1, tb = -1;
            CHECK(sample_logits(logits.data(), 6, cfg, nullptr, 0, rng_a1, scratch, ta1, err), err);
            CHECK(sample_logits(logits.data(), 6, cfg, nullptr, 0, rng_b,  scratch, tb,  err), err);
            CHECK(sample_logits(logits.data(), 6, cfg, nullptr, 0, rng_a2, scratch, ta2, err), err);
            seq_a1.push_back(ta1);
            seq_a2.push_back(ta2);
            seq_b.push_back(tb);
        }
        CHECK(seq_a1 == seq_a2, "interleaved independent RNG streams stay bit-exact reproducible");
        CHECK(seq_a1 != seq_b, "distinct seeds produce distinct sequences");
    }

    // 5. Top-k, Top-p, Min-p support filtering
    {
        // Logits tuned so exp(0) vs exp(-10): tok 0 dominates (p~0.9999), others ~4.5e-5
        std::vector<float> skewed = {10.0f, 0.0f, 0.0f, 0.0f};
        SamplingConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_k = 4;
        cfg.top_p = 0.95f;
        Pcg32Rng rng(2026u);
        for (int i = 0; i < 20; ++i) {
            int32_t tok = -1;
            CHECK(sample_logits(skewed.data(), 4, cfg, nullptr, 0, rng, scratch, tok, err), err);
            CHECK(tok == 0, "top_p=0.95 keeps only tok 0 when p0 > 0.999");
        }

        // min_p = 0.5 filters tokens with prob < 0.5 * p_max
        std::vector<float> two_tier = {5.0f, 4.9f, 2.0f, 1.0f};
        cfg.top_p = 1.0f;
        cfg.min_p = 0.5f; // only tok 0 and tok 1 have prob >= 0.5 * p_max
        std::set<int32_t> seen;
        for (int i = 0; i < 40; ++i) {
            int32_t tok = -1;
            CHECK(sample_logits(two_tier.data(), 4, cfg, nullptr, 0, rng, scratch, tok, err), err);
            seen.insert(tok);
            CHECK(tok == 0 || tok == 1, "min_p excluded low-prob tail tokens");
        }
        CHECK(seen.size() == 2, "min_p kept both qualifying tokens");
    }

    // 6. Repetition, frequency, and presence penalties
    {
        std::vector<float> logits = {2.0f, 1.8f, 1.0f};
        std::vector<int32_t> recent = {0, 0, 0};
        Pcg32Rng rng(1);
        int32_t tok = -1;

        // repeat_penalty is applied ONCE per distinct recent token (2.0 / 1.5 = 1.333 < 1.8)
        SamplingConfig rp{};
        rp.temperature = 0.0f;
        rp.repeat_penalty = 1.5f;
        rp.repeat_last_n = 8;
        CHECK(sample_logits(logits.data(), 3, rp, recent.data(), recent.size(), rng, scratch, tok, err), err);
        CHECK(tok == 1, "repeat_penalty suppressed tok 0 cleanly to tok 1");

        // Verify repeat_penalty does NOT compound exponent on count=3 vs count=1:
        // With rp=1.05: 2.0/1.05 = 1.904 > 1.8, whereas (2.0/1.05^3) = 1.728 < 1.8!
        rp.repeat_penalty = 1.05f;
        CHECK(sample_logits(logits.data(), 3, rp, recent.data(), recent.size(), rng, scratch, tok, err), err);
        CHECK(tok == 0, "repeat_penalty applied once per unique token, not compounded");

        // frequency_penalty DOES scale by count (2.0 - 3*0.2 = 1.4 < 1.8)
        SamplingConfig fp{};
        fp.temperature = 0.0f;
        fp.frequency_penalty = 0.2f;
        fp.repeat_last_n = 8;
        CHECK(sample_logits(logits.data(), 3, fp, recent.data(), recent.size(), rng, scratch, tok, err), err);
        CHECK(tok == 1, "frequency_penalty scales with count");

        // presence_penalty subtracts fixed offset regardless of count (2.0 - 0.5 = 1.5 < 1.8)
        SamplingConfig pp{};
        pp.temperature = 0.0f;
        pp.presence_penalty = 0.5f;
        pp.repeat_last_n = 8;
        CHECK(sample_logits(logits.data(), 3, pp, recent.data(), recent.size(), rng, scratch, tok, err), err);
        CHECK(tok == 1, "presence_penalty shifts once");
    }

    // 7. SequenceSamplerState stop tokens, streaming UTF-8 split & stop sequences
    {
        SequenceSamplerState st;
        st.set_stop_tokens({151643, 151645});
        st.set_stop_sequences({"<|im_end|>", "\nUser:"});
        CHECK(st.is_stop_token(151645) && !st.is_stop_token(42), "stop_token check");

        // Split 2-byte Turkish UTF-8 char 'ğ' (0xC4 0x9F) across pieces and split stop prefix "<|im_"
        std::string emitted;
        emitted += st.push_bytes("Sa\xC4", 3);
        CHECK(emitted == "Sa", "incomplete UTF-8 char held back");
        emitted += st.push_bytes("\x9Flam<|im_", 9);
        CHECK(emitted == "Sa\xC4\x9Flam", "completed UTF-8 emitted, partial stop prefix held back");
        emitted += st.push_bytes("end|>tail", 9);
        CHECK(emitted == "Sa\xC4\x9Flam", "stop sequence suppressed cleanly without emitting suffix");
        CHECK(st.stopped_by_sequence() && st.matched_stop_sequence() == "<|im_end|>", "stop state marked");
        CHECK(st.finish_stream().empty(), "finish_stream emits nothing after stop sequence");

        // False-alarm partial prefix flushes properly
        st.reset(7u);
        std::string s2;
        s2 += st.push_bytes("ok\nUs", 5);
        CHECK(s2 == "ok", "partial '\\nUs' held");
        s2 += st.push_bytes("ername", 6);
        s2 += st.finish_stream();
        CHECK(s2 == "ok\nUsername", "non-matching stop prefix flushed cleanly");
        CHECK(!st.stopped_by_sequence(), "non-match does not trigger stop flag");
    }

    std::cout << "test_zwaan_sampling: " << g_pass << " passed, " << g_fail << " failed\n";
    return (g_fail == 0) ? 0 : 1;
}
