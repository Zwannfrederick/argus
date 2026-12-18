// Zwaan Z1.0 (Native Sampling) & Z1.1 (Multi-Sequence Batching) Comprehensive Test Suite.
// Verifies Z1.0 sampling invariants + all 10 Z1.1 multi-sequence invariants on real Qwen2 execution
// across both CPU and CUDA backends, plus batched vs serial throughput & memory measurement.

#include "zwaan_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s (last_err=%s)\n", msg.c_str(), zwaan_last_error_message());
    }
}

std::vector<zwaan_token_t> tokenize_or_die(const zwaan_model_t * m, const std::string & s) {
    size_t n = 0;
    (void)zwaan_tokenize(m, s.data(), s.size(), true, false, nullptr, 0, &n);
    std::vector<zwaan_token_t> out(n);
    const zwaan_status_t st = zwaan_tokenize(m, s.data(), s.size(), true, false, out.data(), n, &n);
    check(st == ZWAAN_STATUS_OK && !out.empty(), "tokenize failed for: " + s);
    return out;
}

struct CancelAtStep {
    int calls = 0;
    int limit = 10;
};

bool abort_cb(void * ud) {
    auto * st = static_cast<CancelAtStep *>(ud);
    return (++st->calls) >= st->limit;
}

std::vector<zwaan_token_t> greedy_rollout_single(
        zwaan_model_t * m,
        bool gpu,
        const std::vector<zwaan_token_t> & prompt,
        int steps) {
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 256;
    cp.n_ubatch = 128;
    cp.kv_offload = gpu;
    cp.flash_attn = true;
    zwaan_context_t * ctx = nullptr;
    check(zwaan_context_create(m, &cp, &ctx) == ZWAAN_STATUS_OK && ctx != nullptr, "single-seq ctx");
    if (!ctx) { return {}; }
    check(zwaan_eval_prefill(ctx, 0, prompt.data(), prompt.size(), 0, true) == ZWAAN_STATUS_OK, "single prefill");
    zwaan_sampling_params_t sp = zwaan_sampling_default_params();
    std::vector<zwaan_token_t> gen;
    int32_t pos = static_cast<int32_t>(prompt.size());
    for (int i = 0; i < steps; ++i) {
        zwaan_token_t tok = -1;
        check(zwaan_sample_next(ctx, -1, &sp, nullptr, 0, &tok) == ZWAAN_STATUS_OK, "single sample");
        gen.push_back(tok);
        if (i + 1 < steps) {
            check(zwaan_eval_decode(ctx, 0, tok, pos++, true) == ZWAAN_STATUS_OK, "single decode");
        }
    }
    zwaan_context_free(ctx);
    return gen;
}

void run_backend_suite(zwaan_engine_t * eng, const std::string & model_path, bool gpu) {
    const std::string tag = gpu ? "[CUDA]" : "[CPU]";
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = gpu ? 99 : 0;
    zwaan_model_t * model = nullptr;
    check(zwaan_model_load(eng, model_path.c_str(), &mp, &model) == ZWAAN_STATUS_OK && model != nullptr,
          tag + " load model");
    if (!model) { return; }

    const std::vector<zwaan_token_t> p_main = {
        840, 20772, 304, 825, 2797, 11652, 3170, 4938, 33394, 13388, 444, 10994, 3950, 9471, 25
    };
    const auto p_alpha = tokenize_or_die(model, "Remember tag ALPHA917. Repeat tag:");
    const auto p_omega = tokenize_or_die(model, "Remember tag OMEGA304. Repeat tag:");

    // --- Z1.0 Native Sampling Live Tests ---
    {
        zwaan_context_params_t cp = zwaan_context_default_params();
        cp.n_ctx = 256;
        cp.n_ubatch = 128;
        cp.kv_offload = gpu;
        cp.flash_attn = true;
        zwaan_context_t * ctx = nullptr;
        check(zwaan_context_create(model, &cp, &ctx) == ZWAAN_STATUS_OK, tag + " z1.0 ctx create");
        check(zwaan_eval_prefill(ctx, 0, p_main.data(), p_main.size(), 0, true) == ZWAAN_STATUS_OK, tag + " prefill");

        zwaan_telemetry_t tel{};
        tel.struct_size = sizeof(tel);
        tel.abi_version = ZWAAN_ENGINE_ABI_VERSION;
        check(zwaan_context_get_telemetry(ctx, &tel) == ZWAAN_STATUS_OK, tag + " telemetry");
        if (gpu) {
            check(tel.last_logits_view_us == 0, tag + " greedy fast-path avoids extra D2H");
        }

        // Greedy baseline & top_k=1 parity
        zwaan_sampling_params_t sp_g = zwaan_sampling_default_params();
        zwaan_token_t g_tok = -1, top1_tok = -1;
        check(zwaan_sample_next(ctx, -1, &sp_g, nullptr, 0, &g_tok) == ZWAAN_STATUS_OK && g_tok == 330,
              tag + " greedy golden 330");
        sp_g.temperature = 0.8f;
        sp_g.top_k = 1;
        check(zwaan_sample_next(ctx, -1, &sp_g, nullptr, 0, &top1_tok) == ZWAAN_STATUS_OK && top1_tok == g_tok,
              tag + " top_k=1 matches greedy");

        // Parameter range validation (never invalidates context)
        const std::vector<float> bad_temps = {-0.1f, std::numeric_limits<float>::quiet_NaN()};
        for (float bt : bad_temps) {
            zwaan_sampling_params_t bad = zwaan_sampling_default_params();
            bad.temperature = bt;
            zwaan_token_t tmp = -1;
            check(zwaan_sample_next(ctx, -1, &bad, nullptr, 0, &tmp) == ZWAAN_STATUS_INVALID_ARGUMENT,
                  tag + " invalid temperature rejected");
        }
        {
            zwaan_sampling_params_t bad = zwaan_sampling_default_params();
            bad.top_p = 0.0f;
            zwaan_token_t tmp = -1;
            check(zwaan_sample_next(ctx, -1, &bad, nullptr, 0, &tmp) == ZWAAN_STATUS_INVALID_ARGUMENT,
                  tag + " top_p=0 rejected");
            bad.top_p = 1.2f;
            check(zwaan_sample_next(ctx, -1, &bad, nullptr, 0, &tmp) == ZWAAN_STATUS_INVALID_ARGUMENT,
                  tag + " top_p>1 rejected");
            bad = zwaan_sampling_default_params();
            bad.min_p = 1.1f;
            check(zwaan_sample_next(ctx, -1, &bad, nullptr, 0, &tmp) == ZWAAN_STATUS_INVALID_ARGUMENT,
                  tag + " min_p>1 rejected");
            bad = zwaan_sampling_default_params();
            bad.repeat_penalty = 0.0f;
            check(zwaan_sample_next(ctx, -1, &bad, nullptr, 0, &tmp) == ZWAAN_STATUS_INVALID_ARGUMENT,
                  tag + " repeat_penalty=0 rejected");
        }
        check(!zwaan_context_is_invalid(ctx), tag + " param validation keeps context valid");

        // Deterministic per-sequence seed reproducibility + RNG advance across steps
        zwaan_sampling_params_t sp = zwaan_sampling_default_params();
        sp.temperature = 0.9f;
        sp.top_k = 40;
        sp.top_p = 0.95f;
        sp.min_p = 0.02f;
        sp.seed = 777u;
        zwaan_token_t s1 = -1, s2 = -1;
        check(zwaan_seq_set_seed(ctx, 0, 777u) == ZWAAN_STATUS_OK, tag + " seq_set_seed");
        check(zwaan_sample_next(ctx, -1, &sp, nullptr, 0, &s1) == ZWAAN_STATUS_OK && s1 >= 0, tag + " stoch sample 1");
        check(zwaan_seq_set_seed(ctx, 0, 777u) == ZWAAN_STATUS_OK, tag + " seq_set_seed reset");
        check(zwaan_sample_next(ctx, -1, &sp, nullptr, 0, &s2) == ZWAAN_STATUS_OK && s2 == s1,
              tag + " reseed reproduces stochastic sample");

        // zwaan_sample_next_ex: frequency + presence penalty suppresses greedy token 330 + stop_tokens triggers out_stopped
        zwaan_sampling_ex_params_t ex = zwaan_sampling_ex_default_params();
        const zwaan_token_t recent_pen[8] = {330, 330, 330, 330, 330, 330, 330, 330};
        const zwaan_token_t stop_tok = 330;
        bool stopped = false;
        ex.base.temperature = 0.0f;
        ex.base.repeat_last_n = 8;
        ex.stop_tokens = &stop_tok;
        ex.n_stop_tokens = 1;
        ex.out_stopped = &stopped;
        zwaan_token_t ex_tok = -1;
        check(zwaan_sample_next_ex(ctx, -1, &ex, nullptr, 0, &ex_tok) == ZWAAN_STATUS_OK && ex_tok == 330 && stopped,
              tag + " sample_next_ex sets out_stopped on stop_token");

        stopped = false;
        ex.frequency_penalty = 50.0f;
        ex.presence_penalty = 50.0f;
        ex.stop_tokens = nullptr;
        ex.n_stop_tokens = 0;
        check(zwaan_sample_next_ex(ctx, -1, &ex, recent_pen, 8, &ex_tok) == ZWAAN_STATUS_OK && ex_tok != 330,
              tag + " high frequency+presence penalty suppresses token 330");

        zwaan_context_free(ctx);
    }

    // --- Z1.1 Multi-Sequence Foundation Tests (All 10 Requirements) ---
    const auto base_main  = greedy_rollout_single(model, gpu, p_main, 4);
    const auto base_alpha = greedy_rollout_single(model, gpu, p_alpha, 4);
    const auto base_omega = greedy_rollout_single(model, gpu, p_omega, 4);

    // Test 1, 2, 3: Parity, interleaved batching, multi-length batched decode, single graph, shared weights
    {
        zwaan_context_params_t cp = zwaan_context_default_params();
        cp.n_ctx = 256;
        cp.n_ubatch = 128;
        cp.n_seq_max = 4;
        cp.kv_offload = gpu;
        cp.flash_attn = true;
        zwaan_context_t * ctx = nullptr;
        check(zwaan_context_create(model, &cp, &ctx) == ZWAAN_STATUS_OK, tag + " multi ctx create");

        zwaan_seq_id_t s1 = -1, s2 = -1;
        check(zwaan_seq_create(ctx, -1, &s1) == ZWAAN_STATUS_OK && s1 == 1, tag + " seq_create s1=1");
        check(zwaan_seq_create(ctx, -1, &s2) == ZWAAN_STATUS_OK && s2 == 2, tag + " seq_create s2=2");

        // Interleave tokens from seq 0, seq 1 (s1), and seq 2 (s2) across different lengths in ONE eval_batch!
        std::vector<zwaan_token_t> bt;
        std::vector<zwaan_pos_t>   bp;
        std::vector<zwaan_seq_id_t> bs;
        std::vector<uint8_t>       bm;
        const size_t max_len = std::max({p_main.size(), p_alpha.size(), p_omega.size()});
        for (size_t i = 0; i < max_len; ++i) {
            if (i < p_main.size()) {
                bt.push_back(p_main[i]);
                bp.push_back(static_cast<zwaan_pos_t>(i));
                bs.push_back(0);
                bm.push_back(i + 1 == p_main.size() ? 1 : 0);
            }
            if (i < p_alpha.size()) {
                bt.push_back(p_alpha[i]);
                bp.push_back(static_cast<zwaan_pos_t>(i));
                bs.push_back(s1);
                bm.push_back(i + 1 == p_alpha.size() ? 1 : 0);
            }
            if (i < p_omega.size()) {
                bt.push_back(p_omega[i]);
                bp.push_back(static_cast<zwaan_pos_t>(i));
                bs.push_back(s2);
                bm.push_back(i + 1 == p_omega.size() ? 1 : 0);
            }
        }
        // Track output index ordering dynamically as pushed into mask
        int idx0 = -1, idx1 = -1, idx2 = -1, ocnt = 0;
        for (size_t k = 0; k < bm.size(); ++k) {
            if (bm[k]) {
                if (bs[k] == 0) idx0 = ocnt;
                else if (bs[k] == s1) idx1 = ocnt;
                else if (bs[k] == s2) idx2 = ocnt;
                ++ocnt;
            }
        }

        zwaan_batch_view_t bv{};
        bv.struct_size = sizeof(bv);
        bv.abi_version = ZWAAN_ENGINE_ABI_VERSION;
        bv.tokens      = bt.data();
        bv.positions   = bp.data();
        bv.seq_ids     = bs.data();
        bv.logits_mask = bm.data();
        bv.n_tokens    = bt.size();
        check(zwaan_eval_batch(ctx, &bv) == ZWAAN_STATUS_OK, tag + " interleaved eval_batch prefill");

        zwaan_token_t t0 = -1, t1 = -1, t2 = -1;
        check(zwaan_sample_next(ctx, idx0, nullptr, nullptr, 0, &t0) == ZWAAN_STATUS_OK && t0 == base_main[0],
              tag + " interleaved prefill seq0 tok0 parity");
        check(zwaan_sample_next(ctx, idx1, nullptr, nullptr, 0, &t1) == ZWAAN_STATUS_OK && t1 == base_alpha[0],
              tag + " interleaved prefill seq1 tok0 parity");
        check(zwaan_sample_next(ctx, idx2, nullptr, nullptr, 0, &t2) == ZWAAN_STATUS_OK && t2 == base_omega[0],
              tag + " interleaved prefill seq2 tok0 parity");

        // Decode 3 more steps in batched single-graph 3-token eval_batch (different positions per seq!)
        int32_t pos0 = static_cast<int32_t>(p_main.size());
        int32_t pos1 = static_cast<int32_t>(p_alpha.size());
        int32_t pos2 = static_cast<int32_t>(p_omega.size());
        for (int step = 1; step <= 3; ++step) {
            const zwaan_token_t dt[3] = {t0, t1, t2};
            const zwaan_pos_t dp[3] = {pos0++, pos1++, pos2++};
            const zwaan_seq_id_t ds[3] = {0, s1, s2};
            const uint8_t dm[3] = {1, 1, 1};
            bv.tokens = dt; bv.positions = dp; bv.seq_ids = ds; bv.logits_mask = dm; bv.n_tokens = 3;
            check(zwaan_eval_batch(ctx, &bv) == ZWAAN_STATUS_OK, tag + " batched decode step");
            check(zwaan_sample_next(ctx, 0, nullptr, nullptr, 0, &t0) == ZWAAN_STATUS_OK && t0 == base_main[step],
                  tag + " batched decode seq0 step parity");
            check(zwaan_sample_next(ctx, 1, nullptr, nullptr, 0, &t1) == ZWAAN_STATUS_OK && t1 == base_alpha[step],
                  tag + " batched decode seq1 step parity");
            check(zwaan_sample_next(ctx, 2, nullptr, nullptr, 0, &t2) == ZWAAN_STATUS_OK && t2 == base_omega[step],
                  tag + " batched decode seq2 step parity");
        }

        // Check KV position independence
        zwaan_pos_t pm0 = -9, pm1 = -9, pm2 = -9;
        check(zwaan_kv_seq_pos_max(ctx, 0, &pm0) == ZWAAN_STATUS_OK && pm0 == pos0 - 1, tag + " pos_max seq0");
        check(zwaan_kv_seq_pos_max(ctx, s1, &pm1) == ZWAAN_STATUS_OK && pm1 == pos1 - 1, tag + " pos_max seq1");
        check(zwaan_kv_seq_pos_max(ctx, s2, &pm2) == ZWAAN_STATUS_OK && pm2 == pos2 - 1, tag + " pos_max seq2");

        // Test 6 & 9 & 10: KV rollback isolation + RNG isolation + contrast check
        check(zwaan_kv_rollback(ctx, s1, static_cast<int32_t>(p_alpha.size()), -1) == ZWAAN_STATUS_OK,
              tag + " rollback seq1 only");
        zwaan_pos_t pm0_after = -9, pm1_after = -9, pm2_after = -9;
        check(zwaan_kv_seq_pos_max(ctx, 0, &pm0_after) == ZWAAN_STATUS_OK && pm0_after == pm0,
              tag + " seq0 untouched after seq1 rollback");
        check(zwaan_kv_seq_pos_max(ctx, s1, &pm1_after) == ZWAAN_STATUS_OK &&
              pm1_after == static_cast<int32_t>(p_alpha.size()) - 1, tag + " seq1 rolled back accurately");
        check(zwaan_kv_seq_pos_max(ctx, s2, &pm2_after) == ZWAAN_STATUS_OK && pm2_after == pm2,
              tag + " seq2 untouched after seq1 rollback");

        // RNG isolation check between seq 0 and seq 2 using a single batched output pair
        zwaan_sampling_params_t rng_sp = zwaan_sampling_default_params();
        rng_sp.temperature = 0.9f;
        rng_sp.top_k = 40;
        rng_sp.seed = 555u;
        const zwaan_token_t rt[2] = {t0, t2};
        const zwaan_pos_t rp[2] = {pos0, pos2};
        const zwaan_seq_id_t rs[2] = {0, s2};
        const uint8_t rm[2] = {1, 1};
        zwaan_batch_view_t rbv{sizeof(rbv), ZWAAN_ENGINE_ABI_VERSION, rt, rp, rs, rm, 2};
        check(zwaan_eval_batch(ctx, &rbv) == ZWAAN_STATUS_OK, tag + " eval batch for rng isolation");
        check(zwaan_seq_set_seed(ctx, 0, 555u) == ZWAAN_STATUS_OK, tag + " seed seq0=555");
        zwaan_token_t a0 = -1, a1 = -1;
        check(zwaan_sample_next(ctx, 0, &rng_sp, nullptr, 0, &a0) == ZWAAN_STATUS_OK, tag + " seq0 sample a0");
        check(zwaan_sample_next(ctx, 0, &rng_sp, nullptr, 0, &a1) == ZWAAN_STATUS_OK, tag + " seq0 sample a1");

        // Now reset seq 0 seed to 555, draw b0, advance seq 2 RNG 8 times, then draw b1 without reseeding seq 0!
        check(zwaan_seq_set_seed(ctx, 0, 555u) == ZWAAN_STATUS_OK, tag + " reseed seq0=555");
        check(zwaan_seq_set_seed(ctx, s2, 999u) == ZWAAN_STATUS_OK, tag + " seed seq2=999");
        zwaan_token_t b0 = -1, b1 = -1;
        check(zwaan_sample_next(ctx, 0, &rng_sp, nullptr, 0, &b0) == ZWAAN_STATUS_OK, tag + " seq0 sample b0");
        for (int k = 0; k < 8; ++k) {
            zwaan_token_t dummy = -1;
            check(zwaan_sample_next(ctx, 1, &rng_sp, nullptr, 0, &dummy) == ZWAAN_STATUS_OK, tag + " draw seq2 rng");
        }
        check(zwaan_sample_next(ctx, 0, &rng_sp, nullptr, 0, &b1) == ZWAAN_STATUS_OK, tag + " seq0 sample b1");
        check(b0 == a0 && b1 == a1, tag + " seq2 stochastic draws never mutate seq0 RNG stream");
        zwaan_context_free(ctx);
    }

    // Test 4, 5, 7, 8: Cancellation recovery, destruction+ID reuse, memory reclamation, invalid seq ops
    {
        zwaan_context_params_t cp = zwaan_context_default_params();
        cp.n_ctx = 48; // tight capacity for reclamation test
        cp.n_ubatch = 32;
        cp.n_seq_max = 3;
        cp.kv_offload = gpu;
        cp.flash_attn = true;
        zwaan_context_t * ctx = nullptr;
        check(zwaan_context_create(model, &cp, &ctx) == ZWAAN_STATUS_OK, tag + " tight ctx create");

        zwaan_seq_id_t s1 = -1, s2 = -1;
        check(zwaan_seq_create(ctx, -1, &s1) == ZWAAN_STATUS_OK && s1 == 1, tag + " create s1");
        check(zwaan_seq_create(ctx, -1, &s2) == ZWAAN_STATUS_OK && s2 == 2, tag + " create s2");
        zwaan_seq_id_t s_extra = -1;
        check(zwaan_seq_create(ctx, -1, &s_extra) == ZWAAN_STATUS_OUT_OF_MEMORY, tag + " exhausted seq slots");

        // Fill 20 cells in seq 0 and 20 cells in s1 (= 40 / 48)
        std::vector<zwaan_token_t> t20(20, 100);
        check(zwaan_eval_prefill(ctx, 0, t20.data(), 20, 0, true) == ZWAAN_STATUS_OK, tag + " fill seq0 20");
        check(zwaan_eval_prefill(ctx, s1, t20.data(), 20, 0, true) == ZWAAN_STATUS_OK, tag + " fill s1 20");

        // Allocating 15 cells on s2 fails cleanly with OOM without harming seq 0 or s1
        std::vector<zwaan_token_t> t15(15, 200);
        check(zwaan_eval_prefill(ctx, s2, t15.data(), 15, 0, true) == ZWAAN_STATUS_OUT_OF_MEMORY,
              tag + " OOM before reclamation");
        check(!zwaan_context_is_invalid(ctx), tag + " OOM leaves context valid");

        // Destroy s1 -> reclaims 20 cells + frees seq_id=1!
        check(zwaan_seq_destroy(ctx, s1) == ZWAAN_STATUS_OK, tag + " destroy s1");
        check(zwaan_eval_prefill(ctx, s2, t15.data(), 15, 0, true) == ZWAAN_STATUS_OK,
              tag + " s2 succeeds after s1 KV reclamation");
        zwaan_seq_id_t s_reused = -1;
        check(zwaan_seq_create(ctx, -1, &s_reused) == ZWAAN_STATUS_OK && s_reused == 1,
              tag + " seq_create reuses destroyed id 1");

        // Invalid seq operations (double destroy, OOB destroy, inactive seq eval/reset)
        check(zwaan_eval_decode(ctx, 99, 100, 0, true) == ZWAAN_STATUS_INVALID_ARGUMENT, tag + " OOB seq rejected");
        check(zwaan_seq_destroy(ctx, s_reused) == ZWAAN_STATUS_OK, tag + " destroy reused s1");
        check(zwaan_seq_destroy(ctx, s_reused) == ZWAAN_STATUS_INVALID_ARGUMENT, tag + " double destroy rejected");
        check(zwaan_eval_decode(ctx, s_reused, 100, 0, true) == ZWAAN_STATUS_INVALID_ARGUMENT,
              tag + " destroyed seq eval rejected");
        check(zwaan_seq_reset(ctx, s_reused) == ZWAAN_STATUS_INVALID_ARGUMENT, tag + " destroyed seq reset rejected");
        check(zwaan_seq_destroy(ctx, 99) == ZWAAN_STATUS_INVALID_ARGUMENT, tag + " OOB destroy rejected");

        // Duplicate (seq_id, pos) in batch rejected cleanly
        const zwaan_token_t dt[2] = {100, 101};
        const zwaan_pos_t dp[2] = {20, 20};
        const zwaan_seq_id_t ds[2] = {0, 0};
        zwaan_batch_view_t bad_bv{};
        bad_bv.struct_size = sizeof(bad_bv);
        bad_bv.abi_version = ZWAAN_ENGINE_ABI_VERSION;
        bad_bv.tokens = dt; bad_bv.positions = dp; bad_bv.seq_ids = ds; bad_bv.n_tokens = 2;
        check(zwaan_eval_batch(ctx, &bad_bv) == ZWAAN_STATUS_INVALID_ARGUMENT, tag + " dup (seq,pos) rejected");

        // Multi-seq append cancellation recovery
        CancelAtStep cb{};
        cb.limit = 1;
        check(zwaan_context_set_abort_callback(ctx, abort_cb, &cb) == ZWAAN_STATUS_OK, tag + " set abort");
        const zwaan_token_t ct[2] = {100, 200};
        const zwaan_pos_t cp2[2] = {20, 15};
        const zwaan_seq_id_t cs[2] = {0, s2};
        const uint8_t cm[2] = {1, 1};
        zwaan_batch_view_t cbv{sizeof(cbv), ZWAAN_ENGINE_ABI_VERSION, ct, cp2, cs, cm, 2};
        check(zwaan_eval_batch(ctx, &cbv) == ZWAAN_STATUS_CANCELLED, tag + " multi-seq append cancel");
        check(!zwaan_context_is_invalid(ctx), tag + " append cancel keeps context valid");
        zwaan_pos_t pm0 = -9, pm2 = -9;
        check(zwaan_kv_seq_pos_max(ctx, 0, &pm0) == ZWAAN_STATUS_OK && pm0 == 19, tag + " seq0 rollback on cancel");
        check(zwaan_kv_seq_pos_max(ctx, s2, &pm2) == ZWAAN_STATUS_OK && pm2 == 14, tag + " s2 rollback on cancel");
        check(zwaan_context_set_abort_callback(ctx, nullptr, nullptr) == ZWAAN_STATUS_OK, tag + " clear abort");
        check(zwaan_eval_batch(ctx, &cbv) == ZWAAN_STATUS_OK, tag + " recover after multi-seq cancel");

        zwaan_context_free(ctx);
    }

    // Measure batched (B=4) vs single-seq (4x serial) decode throughput + VRAM
    if (gpu) {
        const int B = 4;
        const int steps = 16;
        auto measure_vram = [&](const char * label, bool batched) {
            zwaan_context_params_t cp = zwaan_context_default_params();
            cp.n_ctx = 512;
            cp.n_ubatch = 128;
            cp.n_seq_max = batched ? B : 1;
            cp.kv_offload = true;
            cp.flash_attn = true;
            zwaan_context_t * ctx = nullptr;
            check(zwaan_context_create(model, &cp, &ctx) == ZWAAN_STATUS_OK, "bench ctx");
            for (int s = 1; s < (batched ? B : 1); ++s) {
                zwaan_seq_id_t sid = -1;
                check(zwaan_seq_create(ctx, s, &sid) == ZWAAN_STATUS_OK, "bench seq");
            }
            std::vector<zwaan_token_t> p(32, 330);
            if (batched) {
                for (int s = 0; s < B; ++s) {
                    check(zwaan_eval_prefill(ctx, s, p.data(), p.size(), 0, true) == ZWAAN_STATUS_OK, "bench prefill");
                }
            } else {
                check(zwaan_eval_prefill(ctx, 0, p.data(), p.size(), 0, true) == ZWAAN_STATUS_OK, "bench serial prefill");
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (batched) {
                std::vector<zwaan_token_t> dt(B, 330);
                std::vector<zwaan_pos_t> dp(B);
                std::vector<zwaan_seq_id_t> ds(B);
                std::vector<uint8_t> dm(B, 1);
                for (int s = 0; s < B; ++s) ds[s] = s;
                for (int st = 0; st < steps; ++st) {
                    for (int s = 0; s < B; ++s) dp[s] = 32 + st;
                    zwaan_batch_view_t bv{sizeof(bv), ZWAAN_ENGINE_ABI_VERSION, dt.data(), dp.data(), ds.data(), dm.data(), B};
                    check(zwaan_eval_batch(ctx, &bv) == ZWAAN_STATUS_OK, "bench batch decode");
                }
            } else {
                for (int rep = 0; rep < B; ++rep) {
                    if (rep > 0) {
                        check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK, "bench serial reset");
                        check(zwaan_eval_prefill(ctx, 0, p.data(), p.size(), 0, true) == ZWAAN_STATUS_OK, "bench serial prefill");
                    }
                    for (int st = 0; st < steps; ++st) {
                        check(zwaan_eval_decode(ctx, 0, 330, 32 + st, true) == ZWAAN_STATUS_OK, "bench serial decode");
                    }
                }
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            zwaan_telemetry_t tel{};
            tel.struct_size = sizeof(tel);
            tel.abi_version = ZWAAN_ENGINE_ABI_VERSION;
            check(zwaan_context_get_telemetry(ctx, &tel) == ZWAAN_STATUS_OK, "bench telemetry");
            const double tok_s = static_cast<double>(B * steps) / sec;
            std::printf("%s decode: %.1f tok/s (%d seq x %d steps, vram_free=%llu MiB)\n",
                        label, tok_s, B, steps, static_cast<unsigned long long>(tel.vram_free_bytes >> 20));
            zwaan_context_free(ctx);
        };
        measure_vram("[BENCH Serial B=1x4]", false);
        measure_vram("[BENCH Batched B=4]", true);
    }

    zwaan_model_free(model);
}

} // namespace

int main(int argc, char ** argv) {
    const std::string model_path = (argc > 1)
        ? argv[1]
        : "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf";

    zwaan_engine_params_t ep = zwaan_engine_default_params();
    ep.quiet_logs = true;
    ep.enable_timing = true;
    zwaan_engine_t * eng = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng != nullptr, "engine create");
    if (!eng) { return 1; }

    run_backend_suite(eng, model_path, false);

    zwaan_device_info_t devs[8]{};
    for (auto & d : devs) {
        d.struct_size = sizeof(d);
        d.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    }
    size_t n_devs = 0;
    bool has_gpu = false;
    if (zwaan_engine_discover_devices(eng, devs, 8, &n_devs) == ZWAAN_STATUS_OK) {
        for (size_t i = 0; i < std::min<size_t>(n_devs, 8); ++i) {
            if (devs[i].device_kind != ZWAAN_DEVICE_CPU) {
                has_gpu = true;
                break;
            }
        }
    }
    if (has_gpu) {
        run_backend_suite(eng, model_path, true);
    } else {
        std::printf("test_zwaan_native_z1: no non-CPU device discovered; GPU suite skipped\n");
    }

    zwaan_engine_free(eng);
    std::printf("test_zwaan_native_z1: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
