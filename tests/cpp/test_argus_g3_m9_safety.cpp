// ARGUS G3.10 Comprehensive Native Safety, Cancellation, Concurrency & Resource Lifecycle Suite.
// Compiled and linked ONLY against libargus_native_engine.so (ZERO libllama.so!).

#include "argus_engine.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(c, msg)                                                           \
    do {                                                                        \
        if (c) { ++g_pass; }                                                    \
        else {                                                                  \
            ++g_fail;                                                           \
            std::cerr << "[FAIL] L" << __LINE__ << ": " << (msg)                \
                      << " (last_err=" << argus_last_error_message() << ")\n";  \
        }                                                                       \
    } while (0)

struct AbortAfterN {
    std::atomic<int> calls{0};
    int              limit = 10;
};

static bool abort_after_n_cb(void * ud) {
    auto * st = static_cast<AbortAfterN *>(ud);
    return st->calls.fetch_add(1, std::memory_order_acq_rel) >= st->limit;
}

static uint64_t query_gpu_free_bytes(argus_engine_t * eng) {
    argus_device_info_t devs[8]{};
    size_t n = 0;
    if (argus_engine_discover_devices(eng, devs, 8, &n) != ARGUS_STATUS_OK) { return 0; }
    for (size_t i = 0; i < n && i < 8; ++i) {
        if (devs[i].device_kind != ARGUS_DEVICE_CPU && devs[i].total_vram_bytes > 0) {
            return devs[i].free_vram_bytes;
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    const std::string qwen_path = (argc > 1)
        ? argv[1]
        : "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf";
    const std::string unsupported_path = (argc > 2)
        ? argv[2]
        : "scratch/models/gemma-4-E4B-it-Q4_K_M.gguf";

    // 1. ABI / NULL handle / unsupported capability checks
    CHECK(argus_engine_abi_version() == ARGUS_ENGINE_ABI_VERSION, "ABI version mismatch");
    {
        argus_engine_t * bad_eng = nullptr;
        argus_engine_params_t bad_p = argus_engine_default_params();
        bad_p.abi_version = 999;
        CHECK(argus_engine_create(&bad_p, &bad_eng) == ARGUS_STATUS_ABI_MISMATCH, "bad abi_version must fail");
        bad_p.abi_version = ARGUS_ENGINE_ABI_VERSION;
        bad_p.struct_size = 4;
        CHECK(argus_engine_create(&bad_p, &bad_eng) == ARGUS_STATUS_ABI_MISMATCH, "undersized struct must fail");
        argus_engine_capabilities_t caps{};
        CHECK(argus_engine_get_capabilities(nullptr, &caps) == ARGUS_STATUS_INVALID_HANDLE, "null engine handle");
        CHECK(argus_context_is_invalid(nullptr) == true, "null ctx must report invalid");
    }

    argus_engine_params_t ep = argus_engine_default_params();
    ep.quiet_logs = true;
    ep.enable_timing = true;
    argus_engine_t * eng = nullptr;
    CHECK(argus_engine_create(&ep, &eng) == ARGUS_STATUS_OK && eng != nullptr, "engine create");

    argus_engine_capabilities_t caps{};
    CHECK(argus_engine_get_capabilities(eng, &caps) == ARGUS_STATUS_OK, "get capabilities");
    CHECK(std::strcmp(caps.implementation_name, "argus_native") == 0, "expected argus_native implementation");

    // 2. Unsupported model rejection (no silent fallback) + missing file error
    {
        argus_model_t * m = nullptr;
        CHECK(argus_model_load(eng, "/nonexistent/nope.gguf", nullptr, &m) != ARGUS_STATUS_OK && m == nullptr,
              "missing file must fail");
        if (std::ifstream(unsupported_path).good()) {
            CHECK(argus_model_load(eng, unsupported_path.c_str(), nullptr, &m) == ARGUS_STATUS_UNSUPPORTED && m == nullptr,
                  "non-Qwen2 model must return UNSUPPORTED");
        }
        // Unsupported MoE offload param on dense model
        argus_model_params_t bad_mp = argus_model_default_params();
        bad_mp.n_cpu_moe = 4;
        CHECK(argus_model_load(eng, qwen_path.c_str(), &bad_mp, &m) == ARGUS_STATUS_UNSUPPORTED,
              "n_cpu_moe must return UNSUPPORTED on G3 native");
    }

    // 3. Repeated model load/unload (5x) on BOTH CPU (ngl=0) and CUDA (ngl=99) with VRAM leak check
    const uint64_t vram_start = query_gpu_free_bytes(eng);
    for (int iter = 0; iter < 5; ++iter) {
        argus_model_params_t mp = argus_model_default_params();
        mp.n_gpu_layers = (iter % 2 == 0) ? 99 : 0;
        argus_model_t * m = nullptr;
        CHECK(argus_model_load(eng, qwen_path.c_str(), &mp, &m) == ARGUS_STATUS_OK && m != nullptr,
              "repeated load iter " + std::to_string(iter));
        argus_model_free(m);
    }
    const uint64_t vram_after_loads = query_gpu_free_bytes(eng);
    if (vram_start > 0 && vram_after_loads > 0) {
        const double delta_mib = std::abs(static_cast<double>(vram_start) - static_cast<double>(vram_after_loads)) / 1048576.0;
        CHECK(delta_mib < 24.0, "VRAM leak across 5x load/unload: " + std::to_string(delta_mib) + " MiB");
    }

    // Load GPU model for context safety tests
    argus_model_params_t mp = argus_model_default_params();
    mp.n_gpu_layers = 99;
    argus_model_t * model = nullptr;
    CHECK(argus_model_load(eng, qwen_path.c_str(), &mp, &model) == ARGUS_STATUS_OK && model != nullptr, "load qwen gpu");

    // 4. Unsupported context params (n_seq_max > 1, P3, Q4_0 KV + standard attn)
    {
        argus_context_t * bad_c = nullptr;
        argus_context_params_t cp = argus_context_default_params();
        cp.n_seq_max = 2;
        CHECK(argus_context_create(model, &cp, &bad_c) == ARGUS_STATUS_UNSUPPORTED, "n_seq_max>1 must return UNSUPPORTED");
        cp = argus_context_default_params();
        cp.prefill_mode = ARGUS_PREFILL_MODE_LAYER_MAJOR_P3;
        CHECK(argus_context_create(model, &cp, &bad_c) == ARGUS_STATUS_UNSUPPORTED, "P3 must return UNSUPPORTED");
        cp = argus_context_default_params();
        cp.flash_attn = false;
        cp.kv_type_k = ARGUS_KV_DTYPE_Q4_0;
        cp.kv_type_v = ARGUS_KV_DTYPE_Q4_0;
        CHECK(argus_context_create(model, &cp, &bad_c) == ARGUS_STATUS_UNSUPPORTED, "Q4_0+std must return UNSUPPORTED");
    }

    // 5. Repeated context create/destroy (10x) VRAM leak check
    const uint64_t vram_before_ctx = query_gpu_free_bytes(eng);
    for (int i = 0; i < 10; ++i) {
        argus_context_params_t cp = argus_context_default_params();
        cp.n_ctx = 512;
        cp.n_ubatch = 128;
        argus_context_t * c = nullptr;
        CHECK(argus_context_create(model, &cp, &c) == ARGUS_STATUS_OK && c != nullptr, "ctx create loop");
        argus_context_free(c);
    }
    const uint64_t vram_after_ctx = query_gpu_free_bytes(eng);
    if (vram_before_ctx > 0 && vram_after_ctx > 0) {
        const double delta_mib = std::abs(static_cast<double>(vram_before_ctx) - static_cast<double>(vram_after_ctx)) / 1048576.0;
        CHECK(delta_mib < 16.0, "VRAM leak across 10x ctx create/destroy: " + std::to_string(delta_mib) + " MiB");
    }

    const std::vector<argus_token_t> prompt = {
        840, 20772, 304, 825, 2797, 11652, 3170, 4938, 33394, 13388, 444, 10994, 3950, 9471, 25
    };

    // 6. Mid-prefill cancellation via abort callback + clean watermark rollback + exact recovery
    {
        argus_context_params_t cp = argus_context_default_params();
        cp.n_ctx = 1024;
        cp.n_ubatch = 128;
        argus_context_t * ctx = nullptr;
        CHECK(argus_context_create(model, &cp, &ctx) == ARGUS_STATUS_OK, "create cancel ctx");

        // Build 512-token prompt (4 ubatch chunks of 128) and abort inside chunk 1!
        std::vector<argus_token_t> long_p;
        while (long_p.size() < 512) { long_p.insert(long_p.end(), prompt.begin(), prompt.end()); }
        long_p.resize(512);

        AbortAfterN ab{};
        ab.limit = 50; // fires mid-graph during chunk 0
        CHECK(argus_context_set_abort_callback(ctx, abort_after_n_cb, &ab) == ARGUS_STATUS_OK, "set abort cb");

        const auto tc0 = std::chrono::steady_clock::now();
        const argus_status_t st = argus_eval_prefill(ctx, 0, long_p.data(), long_p.size(), 0, true);
        const auto tc1 = std::chrono::steady_clock::now();
        const double cancel_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        CHECK(st == ARGUS_STATUS_CANCELLED, "mid-prefill abort must return CANCELLED");
        CHECK(!argus_context_is_invalid(ctx), "append-only mid-prefill abort must NOT invalidate context");

        argus_pos_t pmax = 999;
        CHECK(argus_kv_seq_pos_max(ctx, 0, &pmax) == ARGUS_STATUS_OK && pmax == -1,
              "KV watermark must roll back to -1 after append-only prefill abort");

        // Clear abort callback (tests teardown barrier) and run fresh prompt -> exact token 330!
        CHECK(argus_context_set_abort_callback(ctx, nullptr, nullptr) == ARGUS_STATUS_OK, "clear abort cb");
        CHECK(argus_eval_prefill(ctx, 0, prompt.data(), prompt.size(), 0, true) == ARGUS_STATUS_OK, "post-cancel recovery");
        argus_token_t tok = -1;
        CHECK(argus_sample_next(ctx, -1, nullptr, nullptr, 0, &tok) == ARGUS_STATUS_OK && tok == 330,
              "post-cancel recovery token must match 330");

        // 7. Invalid token ID & context overflow checks
        const argus_token_t bad_neg = -5;
        const argus_token_t bad_oob = 9999999;
        CHECK(argus_eval_decode(ctx, 0, bad_neg, 15, true) == ARGUS_STATUS_INVALID_ARGUMENT, "negative token rejected");
        CHECK(argus_eval_decode(ctx, 0, bad_oob, 15, true) == ARGUS_STATUS_INVALID_ARGUMENT, "OOB token rejected");
        std::vector<argus_token_t> huge(1100, 100);
        CHECK(argus_eval_prefill(ctx, 0, huge.data(), huge.size(), 15, true) == ARGUS_STATUS_INVALID_ARGUMENT,
              "context overflow rejected cleanly");
        CHECK(!argus_context_is_invalid(ctx), "validation rejections must not invalidate context");

        // 8. Mid-decode cancel via lock-free argus_context_cancel() + reset_cancel() + recovery
        argus_context_cancel(ctx);
        CHECK(argus_eval_decode(ctx, 0, tok, 15, true) == ARGUS_STATUS_CANCELLED, "decode cancel must return CANCELLED");
        argus_context_reset_cancel(ctx);
        CHECK(argus_eval_decode(ctx, 0, tok, 15, true) == ARGUS_STATUS_OK, "decode after reset_cancel succeeds");

        // 9. Unsafe overwrite abort -> MUST invalidate context!
        AbortAfterN ab_ow{};
        ab_ow.limit = 5;
        argus_context_set_abort_callback(ctx, abort_after_n_cb, &ab_ow);
        const argus_status_t ow_st = argus_eval_prefill(ctx, 0, prompt.data(), 8, /*pos_start=*/4, true);
        CHECK(ow_st == ARGUS_STATUS_CANCELLED, "overwrite abort returns CANCELLED");
        CHECK(argus_context_is_invalid(ctx) == true, "abort during KV overwrite MUST invalidate context");
        argus_context_set_abort_callback(ctx, nullptr, nullptr);
        CHECK(argus_eval_decode(ctx, 0, tok, 16, true) == ARGUS_STATUS_CONTEXT_INVALID,
              "invalidated context must refuse further eval");
        CHECK(argus_context_reset(ctx) == ARGUS_STATUS_CONTEXT_INVALID,
              "invalidated context must refuse reset (caller must recreate)");

        std::cout << "  Mid-prefill cancel turnaround: " << cancel_ms << " ms\n";
        argus_context_free(ctx);
    }

    // 10. Interior non-contiguous KV hole rollback -> MUST invalidate context!
    {
        argus_context_params_t cp = argus_context_default_params();
        cp.n_ctx = 256;
        argus_context_t * ctx = nullptr;
        CHECK(argus_context_create(model, &cp, &ctx) == ARGUS_STATUS_OK, "hole ctx create");
        CHECK(argus_eval_prefill(ctx, 0, prompt.data(), prompt.size(), 0, true) == ARGUS_STATUS_OK, "hole prefill");
        CHECK(argus_kv_rollback(ctx, 0, 3, 7) == ARGUS_STATUS_CONTEXT_INVALID, "interior KV hole invalidates ctx");
        CHECK(argus_context_is_invalid(ctx) == true, "ctx marked invalid after interior KV hole");
        argus_context_free(ctx);
    }

    // 11. Concurrent independent contexts sharing ONE immutable model on 2 threads!
    {
        std::atomic<int> ok_threads{0};
        auto worker = [&]() {
            argus_context_params_t cp = argus_context_default_params();
            cp.n_ctx = 512;
            cp.n_ubatch = 256;
            argus_context_t * ctx = nullptr;
            if (argus_context_create(model, &cp, &ctx) != ARGUS_STATUS_OK) { return; }
            if (argus_eval_prefill(ctx, 0, prompt.data(), prompt.size(), 0, true) == ARGUS_STATUS_OK) {
                argus_token_t t = -1;
                if (argus_sample_next(ctx, -1, nullptr, nullptr, 0, &t) == ARGUS_STATUS_OK && t == 330) {
                    ok_threads.fetch_add(1, std::memory_order_acq_rel);
                }
            }
            argus_context_free(ctx);
        };
        std::thread t1(worker), t2(worker);
        t1.join();
        t2.join();
        CHECK(ok_threads.load() == 2, "2 concurrent independent contexts must both produce exact token 330");
    }

    // 12. CPU-only lifecycle & correctness (ngl=0, kv_offload=false)
    {
        argus_model_params_t cpu_mp = argus_model_default_params();
        cpu_mp.n_gpu_layers = 0;
        argus_model_t * cpu_m = nullptr;
        CHECK(argus_model_load(eng, qwen_path.c_str(), &cpu_mp, &cpu_m) == ARGUS_STATUS_OK, "CPU model load");
        argus_context_params_t cpu_cp = argus_context_default_params();
        cpu_cp.n_ctx = 256;
        cpu_cp.kv_offload = false;
        argus_context_t * cpu_c = nullptr;
        CHECK(argus_context_create(cpu_m, &cpu_cp, &cpu_c) == ARGUS_STATUS_OK, "CPU ctx create");
        CHECK(argus_eval_prefill(cpu_c, 0, prompt.data(), prompt.size(), 0, true) == ARGUS_STATUS_OK, "CPU prefill");
        argus_token_t tok = -1;
        CHECK(argus_sample_next(cpu_c, -1, nullptr, nullptr, 0, &tok) == ARGUS_STATUS_OK && tok == 330,
              "CPU native token 0 must match 330");
        argus_context_free(cpu_c);
        argus_model_free(cpu_m);
    }

    argus_model_free(model);
    argus_engine_free(eng);

    // Final runtime zero-libllama check
    std::ifstream maps("/proc/self/maps");
    std::string line;
    bool has_llama = false;
    while (std::getline(maps, line)) {
        if (line.find("libllama") != std::string::npos) { has_llama = true; break; }
    }
    CHECK(!has_llama, "libllama MUST NOT be loaded in process memory");

    std::cout << "G3.10 SAFETY SUMMARY: " << g_pass << " passed, " << g_fail << " failed (runtime libllama: ABSENT)\n";
    return g_fail == 0 ? 0 : 1;
}
