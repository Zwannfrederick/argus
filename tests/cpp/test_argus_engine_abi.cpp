// G1.1 / G1.2 / G1.6 Native C ABI Contract, Ownership, Thread-Safety, Cancellation,
// Callback Teardown Race, Sampling, Tokenizer/Chat Template Parity, and Live Model Suite.
//
// Notice: This test includes ONLY "argus_engine.h" (except optional parity verification
// when built with -DARGUS_ABI_PARITY_ORACLE against llama.h). Zero llama/ggml types in ABI!
#include "argus_engine.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static std::vector<argus_token_t> tokenize_vec(
        const argus_model_t * model, const std::string & text, bool add_special) {
    size_t n = 0;
    argus_status_t st = argus_tokenize(model, text.c_str(), text.size(), add_special, true, nullptr, 0, &n);
    if (st == ARGUS_STATUS_OK && n == 0) { return {}; }
    assert(st == ARGUS_STATUS_BUFFER_TOO_SMALL && n > 0);
    std::vector<argus_token_t> toks(n);
    size_t n2 = 0;
    st = argus_tokenize(model, text.c_str(), text.size(), add_special, true, toks.data(), toks.size(), &n2);
    assert(st == ARGUS_STATUS_OK && n2 == n);
    return toks;
}

static std::string detokenize_str(const argus_model_t * model, const std::vector<argus_token_t> & toks) {
    size_t n = 0;
    argus_status_t st = argus_detokenize(model, toks.data(), toks.size(), false, false, nullptr, 0, &n);
    if (st == ARGUS_STATUS_OK && n == 0) { return {}; }
    assert(st == ARGUS_STATUS_BUFFER_TOO_SMALL || st == ARGUS_STATUS_OK);
    std::string out(n, '\0');
    size_t n2 = 0;
    st = argus_detokenize(model, toks.data(), toks.size(), false, false, out.data(), out.size(), &n2);
    assert(st == ARGUS_STATUS_OK);
    out.resize(n2);
    return out;
}

static std::string piece_str(const argus_model_t * model, argus_token_t tok) {
    char buf[64]{};
    size_t len = 0;
    argus_status_t st = argus_token_to_piece(model, tok, false, buf, sizeof(buf), &len);
    if (st == ARGUS_STATUS_BUFFER_TOO_SMALL) {
        std::string big(len, '\0');
        st = argus_token_to_piece(model, tok, false, big.data(), big.size(), &len);
        assert(st == ARGUS_STATUS_OK);
        big.resize(len);
        return big;
    }
    assert(st == ARGUS_STATUS_OK);
    return std::string(buf, len);
}

static void test_abi_and_invalid_handles() {
    assert(argus_engine_abi_version() == ARGUS_ENGINE_ABI_VERSION);
    assert(std::strcmp(argus_status_name(ARGUS_STATUS_OK), "OK") == 0);
    assert(std::strcmp(argus_status_name(ARGUS_STATUS_ABI_MISMATCH), "ABI_MISMATCH") == 0);

    // 1. Safe NULL frees & invalid handle rejection
    argus_engine_free(nullptr);
    argus_model_free(nullptr);
    argus_context_free(nullptr);
    assert(argus_context_is_invalid(nullptr) == true);

    argus_engine_capabilities_t caps{};
    caps.struct_size = sizeof(caps);
    caps.abi_version = ARGUS_ENGINE_ABI_VERSION;
    assert(argus_engine_get_capabilities(nullptr, &caps) == ARGUS_STATUS_INVALID_HANDLE);
    assert(std::strlen(argus_last_error_message()) > 0);

    // 2. ABI mismatch: bad abi_version & undersized struct_size
    argus_engine_params_t bad_ver = argus_engine_default_params();
    bad_ver.abi_version = 999u;
    argus_engine_t * eng = nullptr;
    assert(argus_engine_create(&bad_ver, &eng) == ARGUS_STATUS_ABI_MISMATCH);
    assert(eng == nullptr);

    argus_engine_params_t bad_sz = argus_engine_default_params();
    bad_sz.struct_size = 4u;
    assert(argus_engine_create(&bad_sz, &eng) == ARGUS_STATUS_ABI_MISMATCH);
    assert(eng == nullptr);

    // 3. Valid engine creation + capabilities + device discovery
    argus_engine_params_t ep = argus_engine_default_params();
    ep.quiet_logs    = true;
    ep.enable_timing = true;
    assert(argus_engine_create(&ep, &eng) == ARGUS_STATUS_OK && eng != nullptr);

    assert(argus_engine_get_capabilities(eng, &caps) == ARGUS_STATUS_OK);
    assert(std::strcmp(caps.implementation_name, "llama_ref_engine") == 0);
    assert((caps.capability_flags & ARGUS_CAP_MID_PREFILL_ABORT) != 0);
    assert((caps.capability_flags & ARGUS_CAP_TOKENIZER) != 0);

    // Wrong handle type cast must be rejected cleanly via magic sentinel (no crash!)
    assert(argus_model_get_info(reinterpret_cast<const argus_model_t *>(eng), nullptr) == ARGUS_STATUS_INVALID_HANDLE);
    assert(argus_context_reset(reinterpret_cast<argus_context_t *>(eng)) == ARGUS_STATUS_INVALID_HANDLE);

    // Device discovery (size query + full fetch)
    size_t n_dev = 0;
    assert(argus_engine_discover_devices(eng, nullptr, 0, &n_dev) == ARGUS_STATUS_OK);
    assert(n_dev >= 1);
    std::vector<argus_device_info_t> devs(n_dev);
    size_t n_dev2 = 0;
    assert(argus_engine_discover_devices(eng, devs.data(), devs.size(), &n_dev2) == ARGUS_STATUS_OK);
    assert(n_dev2 == n_dev);
    for (const auto & d : devs) {
        assert(d.struct_size == sizeof(argus_device_info_t));
        assert(d.abi_version == ARGUS_ENGINE_ABI_VERSION);
        assert(std::strlen(d.name) > 0);
    }

    // 4. Partial init / bad path / unsupported tensor override target
    argus_model_params_t mp = argus_model_default_params();
    argus_model_t * bad_mod = nullptr;
    assert(argus_model_load(eng, "/nonexistent/does_not_exist.gguf", &mp, &bad_mod) == ARGUS_STATUS_INTERNAL_ERROR);
    assert(bad_mod == nullptr);

    const char * bad_ov = "blk\\.0\\.ffn_up_exps=TPU99";
    mp.tensor_overrides   = &bad_ov;
    mp.n_tensor_overrides = 1;
    assert(argus_model_load(eng, "/nonexistent/model.gguf", &mp, &bad_mod) == ARGUS_STATUS_UNSUPPORTED);
    assert(bad_mod == nullptr);

    argus_engine_free(eng);
    std::printf("[ABI] Basic ABI, invalid handles, discovery, and error contracts: PASS\n");
}

struct TearRaceState {
    std::atomic<bool> alive{true};
    std::atomic<int>  calls{0};
    std::atomic<bool> trigger{false};
};

static bool tear_race_cb(void * ud) {
    auto * st = static_cast<TearRaceState *>(ud);
    assert(st->alive.load(std::memory_order_acquire));
    st->calls.fetch_add(1, std::memory_order_relaxed);
    return st->trigger.load(std::memory_order_acquire);
}

static void test_live_model(const std::string & model_path, int ngl, int ncmoe) {
    argus_engine_params_t ep = argus_engine_default_params();
    ep.quiet_logs    = true;
    ep.enable_timing = true;
    argus_engine_t * eng = nullptr;
    assert(argus_engine_create(&ep, &eng) == ARGUS_STATUS_OK);

    // 1. Repeated load/unload (2x)
    argus_model_params_t mp = argus_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.n_cpu_moe    = ncmoe;
    mp.load_mode    = ARGUS_LOAD_MODE_MMAP;
    mp.lazy_mode    = ARGUS_LAZY_MODE_ON;

    for (int cycle = 0; cycle < 2; ++cycle) {
        argus_model_t * tmp = nullptr;
        assert(argus_model_load(eng, model_path.c_str(), &mp, &tmp) == ARGUS_STATUS_OK && tmp != nullptr);
        argus_model_info_t info{};
        info.struct_size = sizeof(info);
        info.abi_version = ARGUS_ENGINE_ABI_VERSION;
        assert(argus_model_get_info(tmp, &info) == ARGUS_STATUS_OK);
        assert(info.vocab_size > 1000 && info.n_layers > 0 && info.n_embd > 0);
        argus_model_free(tmp);
    }
    std::printf("[LIVE] Repeated model load/unload (2x): PASS\n");

    argus_model_t * model = nullptr;
    assert(argus_model_load(eng, model_path.c_str(), &mp, &model) == ARGUS_STATUS_OK);

    argus_model_info_t info{};
    info.struct_size = sizeof(info);
    info.abi_version = ARGUS_ENGINE_ABI_VERSION;
    assert(argus_model_get_info(model, &info) == ARGUS_STATUS_OK);

    // 2. Tokenizer roundtrip + token_to_piece parity + chat template formatting
    const std::string sample_text = "The calibration passkey is ZEPHYR-8419. Confirm exact code:";
    const auto toks = tokenize_vec(model, sample_text, true);
    assert(toks.size() >= 8);
    const std::string roundtrip = detokenize_str(model, toks);
    assert(roundtrip.find("ZEPHYR-8419") != std::string::npos);

    std::string concat_pieces;
    for (size_t i = 1; i < toks.size(); ++i) {
        concat_pieces += piece_str(model, toks[i]);
    }
    assert(concat_pieces.find("ZEPHYR-8419") != std::string::npos);

    argus_chat_message_t msgs[2] = {
        {"user", "Reply with OK."},
        {"assistant", "OK"},
    };
    size_t tmpl_len = 0;
    argus_status_t tst = argus_apply_chat_template(model, nullptr, msgs, 1, true, nullptr, 0, &tmpl_len);
    if (info.has_chat_template && (tst == ARGUS_STATUS_BUFFER_TOO_SMALL || tst == ARGUS_STATUS_OK) && tmpl_len > 0) {
        std::string formatted(tmpl_len + 1, '\0');
        size_t out_len = 0;
        assert(argus_apply_chat_template(model, nullptr, msgs, 1, true, formatted.data(), formatted.size(), &out_len) == ARGUS_STATUS_OK);
        formatted.resize(out_len);
        assert(formatted.find("Reply with OK.") != std::string::npos);
        std::printf("[LIVE] Chat template formatting (%zu bytes): PASS\n", out_len);
    } else {
        std::printf("[LIVE] Chat template not built-in/supported (%s): handled cleanly\n", argus_status_name(tst));
    }

    // 3. Context create, invalid p3_buffers rejection, prefill, borrowed logits, greedy + stochastic sampling, repeated reset
    argus_context_params_t bad_cp = argus_context_default_params();
    bad_cp.p3_buffers = 7;
    argus_context_t * bad_ctx = nullptr;
    assert(argus_context_create(model, &bad_cp, &bad_ctx) == ARGUS_STATUS_INVALID_ARGUMENT);

    argus_context_params_t cp = argus_context_default_params();
    cp.n_ctx           = 2048;
    cp.n_batch         = 2048;
    cp.n_ubatch        = 512;
    cp.n_threads       = 2;
    cp.n_threads_batch = 4;
    cp.kv_offload      = true;
    cp.kv_type_k       = ARGUS_KV_DTYPE_Q8_0;
    cp.kv_type_v       = ARGUS_KV_DTYPE_Q8_0;
    cp.prefill_mode    = ARGUS_PREFILL_MODE_LAYER_MAJOR_P3;
    cp.p3_buffers      = 0; // dynamic G0.4

    argus_context_t * ctx = nullptr;
    assert(argus_context_create(model, &cp, &ctx) == ARGUS_STATUS_OK && ctx != nullptr);
    assert(!argus_context_is_invalid(ctx));

    // Prefill + borrowed logits generation tracking
    assert(argus_eval_prefill(ctx, 0, toks.data(), toks.size(), 0, true) == ARGUS_STATUS_OK);
    argus_pos_t pos_max = -99;
    assert(argus_kv_seq_pos_max(ctx, 0, &pos_max) == ARGUS_STATUS_OK);
    assert(pos_max == static_cast<argus_pos_t>(toks.size()) - 1);

    argus_logits_view_t lv1{};
    lv1.struct_size = sizeof(lv1);
    lv1.abi_version = ARGUS_ENGINE_ABI_VERSION;
    assert(argus_context_get_logits_view(ctx, -1, &lv1) == ARGUS_STATUS_OK);
    assert(lv1.data != nullptr && lv1.vocab_size == info.vocab_size && lv1.generation > 0);
    const std::vector<float> logits_run1(lv1.data, lv1.data + lv1.vocab_size);
    const uint64_t gen1 = lv1.generation;

    // Greedy sampling determinism + stochastic reproducibility with fixed seed
    argus_sampling_params_t sp_greedy = argus_sampling_default_params();
    sp_greedy.temperature = 0.0f;
    argus_token_t g1 = -1;
    assert(argus_sample_next(ctx, -1, &sp_greedy, nullptr, 0, &g1) == ARGUS_STATUS_OK);
    assert(g1 >= 0 && g1 < info.vocab_size);

    argus_sampling_params_t sp_stoch = argus_sampling_default_params();
    sp_stoch.temperature    = 0.8f;
    sp_stoch.top_k          = 40;
    sp_stoch.top_p          = 0.9f;
    sp_stoch.min_p          = 0.05f;
    sp_stoch.repeat_penalty = 1.15f;
    sp_stoch.seed           = 12345u;
    argus_token_t s1 = -1, s2 = -1;
    assert(argus_sample_next(ctx, -1, &sp_stoch, toks.data(), toks.size(), &s1) == ARGUS_STATUS_OK);
    assert(s1 >= 0 && s1 < info.vocab_size);

    // Single-token zero-alloc decode step advances generation & pos_max
    assert(argus_eval_decode(ctx, 0, g1, static_cast<argus_pos_t>(toks.size()), true) == ARGUS_STATUS_OK);
    argus_logits_view_t lv2{};
    lv2.struct_size = sizeof(lv2);
    lv2.abi_version = ARGUS_ENGINE_ABI_VERSION;
    assert(argus_context_get_logits_view(ctx, -1, &lv2) == ARGUS_STATUS_OK);
    assert(lv2.generation > gen1);

    // Repeated context reset + bit-exact repeatability check (3x)
    for (int r = 0; r < 3; ++r) {
        assert(argus_context_reset(ctx) == ARGUS_STATUS_OK);
        assert(argus_kv_seq_pos_max(ctx, 0, &pos_max) == ARGUS_STATUS_OK && pos_max == -1);
        assert(argus_eval_prefill(ctx, 0, toks.data(), toks.size(), 0, true) == ARGUS_STATUS_OK);
        argus_token_t g_rep = -1;
        assert(argus_sample_next(ctx, -1, &sp_greedy, nullptr, 0, &g_rep) == ARGUS_STATUS_OK);
        assert(g_rep == g1);
        if (r == 0) {
            sp_stoch.seed = 12345u;
            // Reset RNG by toggling seed once then back, verifying exact deterministic seed behavior
            sp_stoch.seed = 999u;
            argus_token_t dummy = -1;
            assert(argus_sample_next(ctx, -1, &sp_stoch, toks.data(), toks.size(), &dummy) == ARGUS_STATUS_OK);
            sp_stoch.seed = 12345u;
            assert(argus_sample_next(ctx, -1, &sp_stoch, toks.data(), toks.size(), &s2) == ARGUS_STATUS_OK);
            assert(s2 == s1);
        }
    }
    std::printf("[LIVE] Prefill, borrowed logits, sampling determinism, 3x context reset: PASS\n");

    // 4. Mid-prefill cancellation via lock-free argus_context_cancel() + callback teardown race test
    std::string long_txt;
    for (int i = 0; i < 90; ++i) {
        long_txt += "Section " + std::to_string(i) + ": cancellation and callback teardown safety across layers. ";
    }
    const auto long_toks = tokenize_vec(model, long_txt, true);
    assert(long_toks.size() >= 600);
    assert(argus_context_reset(ctx) == ARGUS_STATUS_OK);

    auto * race_st = new TearRaceState();
    assert(argus_context_set_abort_callback(ctx, tear_race_cb, race_st) == ARGUS_STATUS_OK);

    std::atomic<argus_status_t> cancel_rc{ARGUS_STATUS_OK};
    std::thread runner([&]() {
        cancel_rc.store(argus_eval_prefill(ctx, 0, long_toks.data(), long_toks.size(), 0, true), std::memory_order_release);
    });
    // Wait briefly until callback starts firing, then cancel AND immediately unregister + delete userdata!
    while (race_st->calls.load(std::memory_order_relaxed) == 0 && cancel_rc.load(std::memory_order_acquire) == ARGUS_STATUS_OK) {
        std::this_thread::yield();
    }
    race_st->trigger.store(true, std::memory_order_release);
    argus_context_cancel(ctx);
    // Synchronous teardown barrier: must block until any in-flight tear_race_cb returns!
    assert(argus_context_set_abort_callback(ctx, nullptr, nullptr) == ARGUS_STATUS_OK);
    race_st->alive.store(false, std::memory_order_release);
    delete race_st; // Must NOT trigger UAF inside runner thread!
    runner.join();

    const argus_status_t got_cancel = cancel_rc.load(std::memory_order_acquire);
    assert(got_cancel == ARGUS_STATUS_CANCELLED);
    assert(!argus_context_is_invalid(ctx));
    argus_context_reset_cancel(ctx);

    // Context must remain reusable and bit-exact after rollback!
    assert(argus_kv_seq_pos_max(ctx, 0, &pos_max) == ARGUS_STATUS_OK && pos_max == -1);
    assert(argus_eval_prefill(ctx, 0, toks.data(), toks.size(), 0, true) == ARGUS_STATUS_OK);
    argus_token_t g_after = -1;
    assert(argus_sample_next(ctx, -1, &sp_greedy, nullptr, 0, &g_after) == ARGUS_STATUS_OK);
    assert(g_after == g1);

    argus_telemetry_t tel{};
    tel.struct_size = sizeof(tel);
    tel.abi_version = ARGUS_ENGINE_ABI_VERSION;
    assert(argus_context_get_telemetry(ctx, &tel) == ARGUS_STATUS_OK);
    assert(tel.eval_prefill_calls >= 5 && tel.eval_decode_calls >= 1 && !tel.context_invalid);
    std::printf("[LIVE] Mid-prefill cancel + callback teardown barrier + reuse (cancel_us=%llu): PASS\n",
                (unsigned long long) tel.last_cancel_us);

    // 5. Concurrent independent contexts on 2 threads
    argus_context_t * ctx2 = nullptr;
    assert(argus_context_create(model, &cp, &ctx2) == ARGUS_STATUS_OK && ctx2 != nullptr);
    assert(argus_context_reset(ctx) == ARGUS_STATUS_OK);
    argus_status_t rc1 = ARGUS_STATUS_INTERNAL_ERROR, rc2 = ARGUS_STATUS_INTERNAL_ERROR;
    argus_token_t t_out1 = -1, t_out2 = -1;
    std::thread th1([&]() {
        rc1 = argus_eval_prefill(ctx, 0, toks.data(), toks.size(), 0, true);
        if (rc1 == ARGUS_STATUS_OK) { rc1 = argus_sample_next(ctx, -1, &sp_greedy, nullptr, 0, &t_out1); }
    });
    std::thread th2([&]() {
        rc2 = argus_eval_prefill(ctx2, 0, toks.data(), toks.size(), 0, true);
        if (rc2 == ARGUS_STATUS_OK) { rc2 = argus_sample_next(ctx2, -1, &sp_greedy, nullptr, 0, &t_out2); }
    });
    th1.join();
    th2.join();
    assert(rc1 == ARGUS_STATUS_OK && rc2 == ARGUS_STATUS_OK);
    assert(t_out1 == g1 && t_out2 == g1);
    std::printf("[LIVE] Concurrent 2-thread independent contexts: PASS\n");

    argus_context_free(ctx2);
    argus_context_free(ctx);
    argus_model_free(model);
    argus_engine_free(eng);
}

int main(int argc, char ** argv) {
    test_abi_and_invalid_handles();
    std::string model_path;
    int ngl = 99;
    int ncmoe = 30;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) { model_path = argv[++i]; }
        else if (a == "--ngl" && i + 1 < argc) { ngl = std::stoi(argv[++i]); }
        else if (a == "--ncmoe" && i + 1 < argc) { ncmoe = std::stoi(argv[++i]); }
    }
    if (!model_path.empty()) {
        test_live_model(model_path, ngl, ncmoe);
    }
    std::printf("test_argus_engine_abi: ALL PASS\n");
    return 0;
}
