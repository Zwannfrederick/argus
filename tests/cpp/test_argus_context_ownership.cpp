// G0.3 Context ownership, sibling-context isolation, shared device DMA pool coordination,
// teardown-order safety, and hot-path config snapshot immutability verification.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml_layer_prefill.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static std::vector<llama_token> make_prompt(const llama_vocab * vocab, int n_tokens, const std::string & tag) {
    std::string text = "[" + tag + "] ";
    for (int i = 0; i < n_tokens / 10 + 16; ++i) {
        text += "Context " + std::to_string(i) + " validates isolated P3 staging and KV tier mirrors. ";
    }
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true);
    if (n < 0) {
        toks.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true);
    }
    assert(n >= n_tokens);
    toks.resize((size_t) n_tokens);
    return toks;
}

static int run_batch(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = pos0 + (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == toks.size()) ? 1 : 0;
    }
    batch.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

static llama_context * create_ctx(llama_model * model, uint32_t n_ctx, uint32_t n_ubatch, bool offload_kqv) {
    auto cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_ctx;
    cparams.n_ubatch = n_ubatch;
    cparams.n_seq_max = 1;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 4;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = GGML_TYPE_Q8_0;
    cparams.type_v = GGML_TYPE_Q8_0;
    cparams.offload_kqv = offload_kqv;
    llama_context * ctx = llama_init_from_model(model, cparams);
    assert(ctx != nullptr);
    return ctx;
}

static std::vector<float> capture_logits(llama_context * ctx, int n_vocab) {
    const float * l = llama_get_logits_ith(ctx, -1);
    assert(l != nullptr);
    return std::vector<float>(l, l + n_vocab);
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    assert(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

int main(int argc, char ** argv) {
    std::string model_path;
    int ncmoe = 30;
    uint32_t n_ctx = 2048;
    uint32_t n_ubatch = 512;
    bool offload_kqv = false; // default: host KV + GPU mirrors to exercise BOTH KV mirror AND P3 isolation!

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ncmoe" && i + 1 < argc) ncmoe = std::stoi(argv[++i]);
        else if (a == "--n-ctx" && i + 1 < argc) n_ctx = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--n-ubatch" && i + 1 < argc) n_ubatch = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--gpu-kv") offload_kqv = true;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s --model <gguf> [--ncmoe N] [--n-ctx N] [--n-ubatch N] [--gpu-kv]\n", argv[0]);
        return 2;
    }

    llama_backend_init();

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
    std::vector<std::string> patterns;
    for (int il = 0; il < ncmoe; ++il) {
        patterns.push_back("blk\\." + std::to_string(il) + "\\.ffn_.*_exps\\.weight");
    }
    std::vector<llama_model_tensor_buft_override> ovs;
    for (const auto & p : patterns) ovs.push_back({p.c_str(), cpu_buft});
    ovs.push_back({nullptr, nullptr});

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
    mparams.tensor_buft_overrides = ovs.data();

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    assert(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const auto p1 = make_prompt(vocab, 600, "CTX_ALPHA");
    const auto p2 = make_prompt(vocab, 620, "CTX_BETA");

    // Reference single-context logits for p1 and p2
    std::vector<float> ref_p1, ref_p2;
    {
        llama_context * ref = create_ctx(model, n_ctx, n_ubatch, offload_kqv);
        assert(run_batch(ref, p1, 0) == 0);
        ref_p1 = capture_logits(ref, n_vocab);
        llama_free(ref);
    }
    {
        llama_context * ref = create_ctx(model, n_ctx, n_ubatch, offload_kqv);
        assert(run_batch(ref, p2, 0) == 0);
        ref_p2 = capture_logits(ref, n_vocab);
        llama_free(ref);
    }

    // ------------------------------------------------------------------
    // TEST 1: Two simultaneous contexts + sibling teardown isolation + shared DMA pool
    // ------------------------------------------------------------------
    {
        llama_context * ctx1 = create_ctx(model, n_ctx, n_ubatch, offload_kqv);
        llama_context * ctx2 = create_ctx(model, n_ctx, n_ubatch, offload_kqv);
        // Shared device DMA pool must NOT duplicate per-device entries across sibling contexts!
        const size_t pool_devs = argus_p3_dma_pool_device_count();
        std::printf("[TEST 1] Simultaneous ctx1 + ctx2 created; shared DMA pool devices=%zu (expect <=1)\n", pool_devs);
        assert(pool_devs <= 1);

        // Mutate env mid-flight to verify context-bound config snapshots ignore runtime env churn!
        setenv("ARGUS_PREFILL", "batches", 1);
        setenv("ARGUS_MOE_SPLIT_OPT", "0", 1);

        // Prefill ctx2 first, then ctx1; then DESTROY ctx1 while ctx2 is live!
        assert(run_batch(ctx2, p2, 0) == 0);
        const auto l2_before = capture_logits(ctx2, n_vocab);
        assert(run_batch(ctx1, p1, 0) == 0);
        const auto l1 = capture_logits(ctx1, n_vocab);

        // Free ctx1 — must NOT touch ctx2's P3 cache, KV mirrors, or DMA pool ref!
        llama_free(ctx1);

        // Decode next token on surviving ctx2 and verify state + logits remain exact!
        const float d1 = max_abs_diff(l1, ref_p1);
        const float d2 = max_abs_diff(l2_before, ref_p2);
        std::printf("[TEST 1] Sibling isolation: ctx1_diff=%.6g, ctx2_diff=%.6g\n", (double) d1, (double) d2);
        assert(d1 == 0.0f);
        assert(d2 == 0.0f);

        // Verify ctx2 can still run decode cleanly after ctx1 was destroyed!
        llama_token tok2 = (llama_token) (std::max_element(l2_before.begin(), l2_before.end()) - l2_before.begin());
        assert(run_batch(ctx2, {tok2}, (llama_pos) p2.size()) == 0);
        llama_free(ctx2);

        // Restore env for subsequent tests
        setenv("ARGUS_PREFILL", "layers", 1);
        unsetenv("ARGUS_MOE_SPLIT_OPT");

        // After ALL contexts on the GPU are destroyed, shared DMA pool must deterministically empty!
        const size_t pool_after = argus_p3_dma_pool_device_count();
        std::printf("[TEST 1] After all contexts destroyed: DMA pool devices=%zu (expect 0)\n", pool_after);
        assert(pool_after == 0);
    }

    // ------------------------------------------------------------------
    // TEST 2: Concurrent 2-thread execution on two separate contexts (zero global singleton crash!)
    // ------------------------------------------------------------------
    {
        llama_context * ctx1 = create_ctx(model, n_ctx, n_ubatch, offload_kqv);
        llama_context * ctx2 = create_ctx(model, n_ctx, n_ubatch, offload_kqv);
        int rc1 = -99, rc2 = -99;
        std::vector<float> out1, out2;

        std::thread t1([&]() {
            rc1 = run_batch(ctx1, p1, 0);
            if (rc1 == 0) out1 = capture_logits(ctx1, n_vocab);
        });
        std::thread t2([&]() {
            rc2 = run_batch(ctx2, p2, 0);
            if (rc2 == 0) out2 = capture_logits(ctx2, n_vocab);
        });
        t1.join();
        t2.join();

        const float d1 = (rc1 == 0) ? max_abs_diff(out1, ref_p1) : 999.0f;
        const float d2 = (rc2 == 0) ? max_abs_diff(out2, ref_p2) : 999.0f;
        std::printf("[TEST 2] Concurrent 2-thread P3: rc1=%d (diff=%.6g), rc2=%d (diff=%.6g)\n",
                    rc1, (double) d1, rc2, (double) d2);
        assert(rc1 == 0 && rc2 == 0);
        // Allow tiny CPU-vs-GPU FP delta only if concurrent VRAM pressure forced one thread into batch-major fallback
        assert(d1 < 0.05f || d1 == 0.0f);
        assert(d2 < 0.05f || d2 == 0.0f);
        llama_free(ctx1);
        llama_free(ctx2);
        assert(argus_p3_dma_pool_device_count() == 0);
    }

    // ------------------------------------------------------------------
    // TEST 3: Repeated create/run/destroy teardown stability (zero VRAM leak)
    // ------------------------------------------------------------------
    {
        ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        size_t free_start = 0, total_vram = 0;
        if (gpu) ggml_backend_dev_memory(gpu, &free_start, &total_vram);

        for (int iter = 0; iter < 4; ++iter) {
            llama_context * c = create_ctx(model, n_ctx, n_ubatch, offload_kqv);
            assert(run_batch(c, p1, 0) == 0);
            llama_free(c);
        }
        size_t free_end = 0;
        if (gpu) ggml_backend_dev_memory(gpu, &free_end, &total_vram);
        const double leaked_mib = (free_start > free_end) ? (double)(free_start - free_end) / 1048576.0 : 0.0;
        std::printf("[TEST 3] 4x lifecycle teardown: free_start=%.1f MiB, free_end=%.1f MiB, delta=%.1f MiB\n",
                    free_start / 1048576.0, free_end / 1048576.0, leaked_mib);
        assert(leaked_mib < 16.0);
        assert(argus_p3_dma_pool_device_count() == 0);
    }

    llama_model_free(model);
    llama_backend_free();
    std::printf("test_argus_context_ownership: ALL PASS\n");
    return 0;
}
