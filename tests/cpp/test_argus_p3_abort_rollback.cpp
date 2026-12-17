// G0.2 Real C++ mid-prefill abort callback, DMA drain, KV/DeltaNet/QSA kpool rollback,
// context reuse differential verification, and unrecoverable-rollback invalidation test.
//
// Usage:
//   ARGUS_AUTO=1 ARGUS_PREFILL=layers ARGUS_P3_BUFFERS=1 ARGUS_KV_VRAM_MARGIN=128M ARGUS_P3_MIN_TOKENS=256 \
//     ./test_argus_p3_abort_rollback --model <gguf> [--test-invalid-guard]
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct AbortProbe {
    llama_context * ctx = nullptr;
    int target_layer = -1;
    int target_occ = 0;
    int seen_occ = 0;
    int layers_seen = 0;
    std::atomic<bool> tripped{false};
    bool attach_late_abort = false; // For Test 4: attach abort callback mid-prefill without pre-snapshot
};

static bool is_layer_end_tensor(const char * name, int * out_layer) {
    if (!name) return false;
    const char * suffix = nullptr;
    if (std::strncmp(name, "l_last-", 7) == 0) suffix = name + 7;
    else if (std::strncmp(name, "l_out-", 6) == 0) suffix = name + 6;
    if (!suffix || !*suffix) return false;
    char * end = nullptr;
    const long il = std::strtol(suffix, &end, 10);
    if (end == suffix || *end != '\0' || il < 0) return false;
    if (out_layer) *out_layer = (int) il;
    return true;
}

static bool abort_cb_fn(void * user_data) {
    auto * p = static_cast<AbortProbe *>(user_data);
    return p && p->tripped.load(std::memory_order_acquire);
}

static bool eval_cb_fn(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * p = static_cast<AbortProbe *>(user_data);
    if (!p || !t || !t->name[0]) return true;
    int il = -1;
    const bool is_layer = is_layer_end_tensor(t->name, &il);
    if (ask) {
        return is_layer;
    }
    if (is_layer) {
        p->layers_seen++;
        if (p->target_layer >= 0 && il == p->target_layer) {
            if (p->seen_occ == p->target_occ) {
                p->tripped.store(true, std::memory_order_release);
                if (p->attach_late_abort && p->ctx) {
                    llama_set_abort_callback(p->ctx, abort_cb_fn, p);
                }
            }
            p->seen_occ++;
        }
    }
    return true;
}

static std::vector<llama_token> make_prompt(const llama_vocab * vocab, int n_tokens, const std::string & tag, bool add_bos) {
    std::string text = "[" + tag + "] ";
    for (int i = 0; i < n_tokens / 10 + 16; ++i) {
        text += "Segment " + std::to_string(i) + " verifies exact KV, recurrent DeltaNet, and sparse indexer rollback. ";
    }
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), add_bos, true);
    if (n < 0) {
        toks.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), add_bos, true);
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

struct EvalSnapshot {
    std::vector<float> logits;
    std::vector<uint8_t> state;
    std::vector<llama_token> gen_tokens;
};

static EvalSnapshot capture_eval(llama_context * ctx, const llama_vocab * vocab, llama_pos pos_next, int n_gen) {
    EvalSnapshot snap;
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const float * l0 = llama_get_logits_ith(ctx, -1);
    assert(l0 != nullptr);
    snap.logits.assign(l0, l0 + n_vocab);

    const size_t st_sz = llama_state_seq_get_size(ctx, 0);
    snap.state.resize(st_sz);
    const size_t got = llama_state_seq_get_data(ctx, snap.state.data(), snap.state.size(), 0);
    snap.state.resize(got);

    auto argmax = [&](const float * l) -> llama_token {
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) {
            if (l[i] > l[best]) best = i;
        }
        return (llama_token) best;
    };
    llama_token tok = argmax(l0);
    snap.gen_tokens.push_back(tok);
    for (int s = 1; s < n_gen; ++s) {
        const int rc = run_batch(ctx, {tok}, pos_next + s - 1);
        assert(rc == 0);
        const float * ls = llama_get_logits_ith(ctx, -1);
        tok = argmax(ls);
        snap.gen_tokens.push_back(tok);
    }
    return snap;
}

static void assert_snapshots_bit_exact(const char * label, const EvalSnapshot & a, const EvalSnapshot & b) {
    assert(a.logits.size() == b.logits.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.logits.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(a.logits[i] - b.logits[i]));
    }
    size_t diff_bytes = 0;
    const size_t nmin = std::min(a.state.size(), b.state.size());
    for (size_t i = 0; i < nmin; ++i) {
        if (a.state[i] != b.state[i]) ++diff_bytes;
    }
    std::printf("[%s] max_logit_diff=%.6g, state_len=%zu vs %zu, state_diff_bytes=%zu, gen_exact=%d (%zu tok)\n",
                label, (double) max_diff, a.state.size(), b.state.size(), diff_bytes,
                (int) (a.gen_tokens == b.gen_tokens), a.gen_tokens.size());
    assert(max_diff == 0.0f);
    assert(a.state.size() == b.state.size());
    assert(diff_bytes == 0);
    assert(a.gen_tokens == b.gen_tokens);
}

static llama_context * create_ctx(llama_model * model, uint32_t n_ctx, uint32_t n_ubatch,
                                  AbortProbe * probe, bool wire_abort) {
    auto cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_ctx;
    cparams.n_ubatch = n_ubatch;
    cparams.n_seq_max = 1;
    cparams.n_threads = 4;
    cparams.n_threads_batch = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = GGML_TYPE_Q8_0;
    cparams.type_v = GGML_TYPE_Q8_0;
    cparams.offload_kqv = true;
    if (probe) {
        cparams.cb_eval = eval_cb_fn;
        cparams.cb_eval_user_data = probe;
        if (wire_abort) {
            cparams.abort_callback = abort_cb_fn;
            cparams.abort_callback_data = probe;
        }
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    assert(ctx != nullptr);
    if (probe) probe->ctx = ctx;
    return ctx;
}

int main(int argc, char ** argv) {
    std::string model_path;
    int ncmoe = 40;
    uint32_t n_ctx = 2048;
    uint32_t n_ubatch = 512;
    bool test_invalid_guard = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ncmoe" && i + 1 < argc) ncmoe = std::stoi(argv[++i]);
        else if (a == "--n-ctx" && i + 1 < argc) n_ctx = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--n-ubatch" && i + 1 < argc) n_ubatch = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--no-invalid-guard") test_invalid_guard = false;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s --model <gguf> [--ncmoe N] [--n-ctx N] [--n-ubatch N] [--no-invalid-guard]\n", argv[0]);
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
    const int n_layer = llama_model_n_layer(model);
    std::printf("Loaded model: n_layer=%d\n", n_layer);

    const auto p_aborted_t1 = make_prompt(vocab, 700, "ABORT_T1", true);
    const auto p_clean_t1   = make_prompt(vocab, 640, "CLEAN_T1", true);
    const auto p_aborted_t2 = make_prompt(vocab, 600, "ABORT_T2", false);
    const auto p_clean_t2   = make_prompt(vocab, 580, "CLEAN_T2", false);

    // ------------------------------------------------------------------
    // TEST 1: Turn-1 (pos == 0) mid-prefill abort at layer 8 + reuse vs fresh context
    // ------------------------------------------------------------------
    {
        AbortProbe probe;
        probe.target_layer = 8;
        probe.target_occ = 0;
        llama_context * ctx = create_ctx(model, n_ctx, n_ubatch, &probe, true);

        const auto t0 = std::chrono::steady_clock::now();
        const int rc = run_batch(ctx, p_aborted_t1, 0);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[TEST 1] Turn-1 mid-prefill abort: rc=%d (expect 2), invalid=%d, layers_seen=%d, wall=%.1fms\n",
                    rc, (int) llama_argus_context_is_invalid(ctx), probe.layers_seen, ms);
        assert(rc == 2);
        assert(!llama_argus_context_is_invalid(ctx));
        assert(probe.tripped.load());
        // Must have stopped far before executing all layers across both ubatches
        assert(probe.layers_seen < n_layer * 2);
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) < 0);

        // Reuse the SAME context for a clean prompt (disable abort trigger)
        probe.tripped.store(false);
        probe.target_layer = -1;
        assert(run_batch(ctx, p_clean_t1, 0) == 0);
        const EvalSnapshot reused_snap = capture_eval(ctx, vocab, (llama_pos) p_clean_t1.size(), 12);
        llama_free(ctx);

        // Compare against a brand-new fresh context
        llama_context * fresh = create_ctx(model, n_ctx, n_ubatch, nullptr, false);
        assert(run_batch(fresh, p_clean_t1, 0) == 0);
        const EvalSnapshot fresh_snap = capture_eval(fresh, vocab, (llama_pos) p_clean_t1.size(), 12);
        llama_free(fresh);

        assert_snapshots_bit_exact("TEST 1 (pos=0 abort -> reuse vs fresh)", reused_snap, fresh_snap);
    }

    // ------------------------------------------------------------------
    // TEST 2: Multi-turn (pos > 0) mid-prefill abort at layer 12 -> FULL rollback + reuse vs fresh
    // ------------------------------------------------------------------
    {
        AbortProbe probe;
        llama_context * ctx = create_ctx(model, n_ctx, n_ubatch, &probe, true);

        // Turn 1 completes cleanly (640 tokens -> pos 0..639)
        assert(run_batch(ctx, p_clean_t1, 0) == 0);
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == (llama_pos) p_clean_t1.size() - 1);

        // Turn 2 (600 tokens, 2 ubatches under P3) aborts mid-prefill at layer 12!
        probe.target_layer = 12;
        probe.target_occ = 0;
        probe.seen_occ = 0;
        probe.layers_seen = 0;
        probe.tripped.store(false);
        const int rc_abort = run_batch(ctx, p_aborted_t2, (llama_pos) p_clean_t1.size());
        std::printf("[TEST 2] Multi-turn (pos=%zu) mid-prefill abort: rc=%d (expect 2), invalid=%d, pos_max=%d\n",
                    p_clean_t1.size(), rc_abort, (int) llama_argus_context_is_invalid(ctx),
                    (int) llama_memory_seq_pos_max(llama_get_memory(ctx), 0));
        assert(rc_abort == 2);
        assert(!llama_argus_context_is_invalid(ctx));
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == (llama_pos) p_clean_t1.size() - 1);

        // Continue with a DIFFERENT Turn 2 on the rolled-back context
        probe.tripped.store(false);
        probe.target_layer = -1;
        assert(run_batch(ctx, p_clean_t2, (llama_pos) p_clean_t1.size()) == 0);
        const llama_pos total_pos = (llama_pos) (p_clean_t1.size() + p_clean_t2.size());
        const EvalSnapshot reused_mt = capture_eval(ctx, vocab, total_pos, 12);
        llama_free(ctx);

        // Fresh context running Turn 1 + clean Turn 2 (never saw p_aborted_t2)
        llama_context * fresh = create_ctx(model, n_ctx, n_ubatch, nullptr, false);
        assert(run_batch(fresh, p_clean_t1, 0) == 0);
        assert(run_batch(fresh, p_clean_t2, (llama_pos) p_clean_t1.size()) == 0);
        const EvalSnapshot fresh_mt = capture_eval(fresh, vocab, total_pos, 12);
        llama_free(fresh);

        assert_snapshots_bit_exact("TEST 2 (multi-turn pos>0 abort -> reuse vs fresh)", reused_mt, fresh_mt);
    }

    // ------------------------------------------------------------------
    // TEST 3: Final-layer (il = n_layer - 1, ubatch 1) abort -> full multi-ubatch rollback + reuse
    // ------------------------------------------------------------------
    {
        AbortProbe probe;
        probe.target_layer = n_layer - 2;
        probe.target_occ = 1; // second ubatch of penultimate layer -> trips entering final layer!
        llama_context * ctx = create_ctx(model, n_ctx, n_ubatch, &probe, true);

        const int rc = run_batch(ctx, p_aborted_t1, 0);
        std::printf("[TEST 3] Final-layer abort: rc=%d (expect 2), invalid=%d, pos_max=%d\n",
                    rc, (int) llama_argus_context_is_invalid(ctx),
                    (int) llama_memory_seq_pos_max(llama_get_memory(ctx), 0));
        assert(rc == 2);
        assert(!llama_argus_context_is_invalid(ctx));
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) < 0);

        probe.tripped.store(false);
        probe.target_layer = -1;
        assert(run_batch(ctx, p_clean_t1, 0) == 0);
        const EvalSnapshot reused_last = capture_eval(ctx, vocab, (llama_pos) p_clean_t1.size(), 8);
        llama_free(ctx);

        llama_context * fresh = create_ctx(model, n_ctx, n_ubatch, nullptr, false);
        assert(run_batch(fresh, p_clean_t1, 0) == 0);
        const EvalSnapshot fresh_last = capture_eval(fresh, vocab, (llama_pos) p_clean_t1.size(), 8);
        llama_free(fresh);

        assert_snapshots_bit_exact("TEST 3 (final-layer abort -> reuse vs fresh)", reused_last, fresh_last);
    }

    // ------------------------------------------------------------------
    // TEST 4: Unrecoverable multi-turn partial rollback -> context INVALIDATED, refuses further decode
    // ------------------------------------------------------------------
    if (test_invalid_guard) {
        AbortProbe probe;
        // wire_abort=false so no pre-snapshot is taken before Turn 2; late-attach triggers at layer 10
        llama_context * ctx = create_ctx(model, n_ctx, n_ubatch, &probe, false);
        assert(run_batch(ctx, p_clean_t1, 0) == 0);

        probe.target_layer = 10;
        probe.target_occ = 0;
        probe.seen_occ = 0;
        probe.attach_late_abort = true;
        const int rc_unrec = run_batch(ctx, p_aborted_t2, (llama_pos) p_clean_t1.size());
        const bool is_inv = llama_argus_context_is_invalid(ctx);
        std::printf("[TEST 4] Unrecoverable recurrent rollback: rc=%d (expect -3), invalid=%d (expect 1)\n",
                    rc_unrec, (int) is_inv);
        assert(rc_unrec == -3);
        assert(is_inv == true);

        // Subsequent decode on corrupted/invalid context MUST be refused immediately (-3)!
        llama_set_abort_callback(ctx, nullptr, nullptr);
        probe.target_layer = -1;
        const int rc_refused = run_batch(ctx, {p_clean_t2[0]}, (llama_pos) p_clean_t1.size());
        std::printf("[TEST 4] Subsequent decode on invalid context: rc=%d (expect -3)\n", rc_refused);
        assert(rc_refused == -3);
        llama_free(ctx);

        // Recreating a clean context recovers cleanly
        llama_context * recovered = create_ctx(model, n_ctx, n_ubatch, nullptr, false);
        assert(!llama_argus_context_is_invalid(recovered));
        assert(run_batch(recovered, p_clean_t1, 0) == 0);
        llama_free(recovered);
        std::printf("[TEST 4] Recreated context recovered cleanly.\n");
    }

    llama_model_free(model);
    llama_backend_free();
    std::printf("test_argus_p3_abort_rollback: ALL PASS\n");
    return 0;
}
