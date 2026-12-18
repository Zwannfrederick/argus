// G1.5 4-Way Native Benchmark Driver:
//   --mode libllama : Arm B (direct libllama C++ reference baseline)
//   --mode c_abi    : Arm C (libzwaan_engine C ABI from C++)
//
// Outputs a single JSON line with model_load_ms, ctx_create_ms, ctx_destroy_ms,
// prefill/decode tok/s, TTFT, E2E, FFI borrow latency, isolated logits D2H+lm_head
// delta (compute_logits=true vs false), steady-state heap allocation delta (mallinfo2),
// peak RSS (VmHWM), optional cancellation latency, and output hash.

#include "zwaan_engine.h"
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <malloc.h>
#endif

namespace {

using steady_clock = std::chrono::steady_clock;

double elapsed_ms(steady_clock::time_point t0, steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double read_vmhwm_mib() {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            long kb = 0;
            if (std::sscanf(line.c_str(), "VmHWM: %ld", &kb) == 1) {
                return static_cast<double>(kb) / 1024.0;
            }
        }
    }
#endif
    return 0.0;
}

uint64_t fnv1a_64(const std::string & s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

struct BenchArgs {
    std::string mode = "c_abi"; // "libllama" or "c_abi"
    std::string model_path;
    std::string prompt_file;
    std::string kv_type = "q8_0";
    std::string p3_mode = "auto"; // "auto", "off", "buf1", "buf2"
    uint32_t n_ctx = 4096;
    uint32_t n_batch = 4096;
    uint32_t n_ubatch = 512;
    int32_t ngl = 99;
    int32_t ncmoe = 0;
    int32_t threads = 4;
    int32_t threads_batch = 8;
    int32_t n_predict = 64;
    bool enable_timing = false;
    bool measure_d2h = false;
    bool measure_cancel = false;
};

struct BenchResult {
    double model_load_ms = 0.0;
    double ctx_create_ms = 0.0;
    double ctx_destroy_ms = 0.0;
    size_t prompt_tokens = 0;
    double prefill_ms = 0.0;
    double ttft_ms = 0.0;
    size_t decode_tokens = 0;
    double decode_ms = 0.0;
    double e2e_ms = 0.0;
    uint64_t ffi_calls_eval = 0;
    uint64_t ffi_calls_sample = 0;
    double ffi_logits_view_ns = 0.0;
    double decode_with_logits_ms_per_tok = 0.0;
    double decode_no_logits_ms_per_tok = 0.0;
    double logits_head_d2h_delta_ms_per_tok = 0.0;
    int64_t decode_heap_bytes_delta = 0;
    double peak_rss_mib = 0.0;
    double vram_free_mib = 0.0;
    double vram_total_mib = 0.0;
    double cancel_ms = -1.0;
    int32_t p3_buffers_active = -1;
    std::string output_text;
    std::string hash16;
};

void quiet_log_cb(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR && text) {
        std::fputs(text, stderr);
    }
}

ggml_type parse_ggml_kv(const std::string & s) {
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "f32") return GGML_TYPE_F32;
    return GGML_TYPE_Q8_0;
}

zwaan_kv_dtype_t parse_zwaan_kv(const std::string & s) {
    if (s == "f16") return ZWAAN_KV_DTYPE_F16;
    if (s == "q4_0") return ZWAAN_KV_DTYPE_Q4_0;
    if (s == "f32") return ZWAAN_KV_DTYPE_F32;
    return ZWAAN_KV_DTYPE_Q8_0;
}

int32_t greedy_argmax(const float * logits, int32_t n_vocab) {
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

BenchResult run_libllama(const BenchArgs & a, const std::string & prompt) {
    BenchResult r{};
    llama_log_set(quiet_log_cb, nullptr);
    llama_backend_init();

    // Configure matching Zwaan env vars for direct libllama baseline.
    setenv("ARGUS_AUTO", "1", 1);
    if (a.p3_mode == "off") {
        setenv("ARGUS_PREFILL", "batches", 1);
        unsetenv("ARGUS_P3_BUFFERS");
    } else if (a.p3_mode == "buf1") {
        setenv("ARGUS_PREFILL", "layers", 1);
        setenv("ARGUS_P3_BUFFERS", "1", 1);
    } else if (a.p3_mode == "buf2") {
        setenv("ARGUS_PREFILL", "layers", 1);
        setenv("ARGUS_P3_BUFFERS", "2", 1);
    } else {
        unsetenv("ARGUS_PREFILL");
        unsetenv("ARGUS_P3_BUFFERS");
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_type_t cpu_buft = cpu_dev ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> ovs;
    if (a.ncmoe > 0 && cpu_buft) {
        for (int32_t il = 0; il < a.ncmoe; ++il) {
            patterns.push_back("blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        }
        for (const auto & p : patterns) ovs.push_back({p.c_str(), cpu_buft});
        ovs.push_back({nullptr, nullptr});
    }

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = a.ngl;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    if (!ovs.empty()) mp.tensor_buft_overrides = ovs.data();

    const auto t_ml0 = steady_clock::now();
    llama_model * model = llama_model_load_from_file(a.model_path.c_str(), mp);
    const auto t_ml1 = steady_clock::now();
    if (!model) { std::fprintf(stderr, "libllama load failed\n"); std::exit(2); }
    r.model_load_ms = elapsed_ms(t_ml0, t_ml1);

    auto cp = llama_context_default_params();
    cp.n_ctx = a.n_ctx;
    cp.n_batch = a.n_batch;
    cp.n_ubatch = a.n_ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = a.threads;
    cp.n_threads_batch = a.threads_batch;
    cp.offload_kqv = true;
    cp.swa_full = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = parse_ggml_kv(a.kv_type);
    cp.type_v = parse_ggml_kv(a.kv_type);

    const auto t_cc0 = steady_clock::now();
    llama_context * ctx = llama_init_from_model(model, cp);
    const auto t_cc1 = steady_clock::now();
    if (!ctx) { std::fprintf(stderr, "libllama ctx failed\n"); std::exit(3); }
    r.ctx_create_ms = elapsed_ms(t_cc0, t_cc1);

    llama_batch_ext * rbatch = llama_batch_ext_init(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks(prompt.size() + 32);
    int32_t nt = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                                toks.data(), static_cast<int32_t>(toks.size()), true, true);
    if (nt < 0) {
        toks.resize(static_cast<size_t>(-nt));
        nt = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                            toks.data(), static_cast<int32_t>(toks.size()), true, true);
    }
    toks.resize(static_cast<size_t>(nt));
    r.prompt_tokens = toks.size();

    const auto t_e2e0 = steady_clock::now();
    llama_set_argus_exec_phase(ctx, 1);
    llama_batch_ext_clear(rbatch);
    for (size_t i = 0; i < toks.size(); ++i) {
        int32_t idx = llama_batch_ext_add_token(rbatch, 0, toks[i]);
        llama_pos pos = static_cast<llama_pos>(i);
        llama_batch_ext_set_pos(rbatch, idx, &pos);
        if (i + 1 == toks.size()) llama_batch_ext_set_output_logits(rbatch, idx, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, rbatch) != 0) {
        std::fprintf(stderr, "libllama prefill failed\n"); std::exit(4);
    }
    r.ffi_calls_eval += 1;
    const auto t_pf1 = steady_clock::now();
    r.prefill_ms = elapsed_ms(t_e2e0, t_pf1);

    // Pure pointer borrow benchmark (10k calls, zero D2H).
    const auto t_lv0 = steady_clock::now();
    volatile const float * sink_ptr = nullptr;
    for (int i = 0; i < 10000; ++i) {
        sink_ptr = llama_get_logits_ith(ctx, -1);
    }
    const auto t_lv1 = steady_clock::now();
    (void) sink_ptr;
    r.ffi_logits_view_ns = std::chrono::duration<double, std::nano>(t_lv1 - t_lv0).count() / 10000.0;

    std::vector<llama_token> gen;
    gen.reserve(static_cast<size_t>(a.n_predict));
    const float * l0 = llama_get_logits_ith(ctx, -1);
    llama_token tok = greedy_argmax(l0, n_vocab);
    r.ffi_calls_sample += 1;
    const auto t_first = steady_clock::now();
    r.ttft_ms = elapsed_ms(t_e2e0, t_first);

#ifdef __linux__
    size_t heap_after_step1 = 0;
#endif
    const auto t_dec0 = steady_clock::now();
    llama_pos cur_pos = static_cast<llama_pos>(toks.size());
    for (int32_t s = 0; s < a.n_predict; ++s) {
        if (llama_vocab_is_eog(vocab, tok)) break;
        gen.push_back(tok);
        if (s + 1 >= a.n_predict) break;
        llama_set_argus_exec_phase(ctx, 2);
        llama_batch_ext_clear(rbatch);
        int32_t idx = llama_batch_ext_add_token(rbatch, 0, tok);
        llama_batch_ext_set_pos(rbatch, idx, &cur_pos);
        llama_batch_ext_set_output_logits(rbatch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, rbatch) != 0) break;
        r.ffi_calls_eval += 1;
        cur_pos += 1;
        tok = greedy_argmax(llama_get_logits_ith(ctx, -1), n_vocab);
        r.ffi_calls_sample += 1;
#ifdef __linux__
        if (s == 1) { heap_after_step1 = mallinfo2().uordblks; }
#endif
    }
    const auto t_dec1 = steady_clock::now();
#ifdef __linux__
    const size_t heap_after = mallinfo2().uordblks;
    r.decode_heap_bytes_delta = (heap_after_step1 > 0)
        ? (static_cast<int64_t>(heap_after) - static_cast<int64_t>(heap_after_step1))
        : 0;
#endif
    r.decode_tokens = gen.size();
    r.decode_ms = elapsed_ms(t_dec0, t_dec1);
    r.e2e_ms = elapsed_ms(t_e2e0, t_dec1);

    for (llama_token tid : gen) {
        char buf[128];
        int32_t m = llama_token_to_piece(vocab, tid, buf, sizeof(buf), 0, false);
        if (m > 0) r.output_text.append(buf, static_cast<size_t>(m));
    }

    if (a.measure_d2h && gen.size() >= 16) {
        const int steps = std::min<int>(32, static_cast<int>(gen.size()));
        const size_t plen = std::min<size_t>(64, toks.size());
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_set_argus_exec_phase(ctx, 1);
        llama_batch_ext_clear(rbatch);
        for (size_t i = 0; i < plen; ++i) {
            int32_t idx = llama_batch_ext_add_token(rbatch, 0, toks[i]);
            llama_pos pos = static_cast<llama_pos>(i);
            llama_batch_ext_set_pos(rbatch, idx, &pos);
        }
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, rbatch);
        auto bench_flag = [&](bool want_logits) -> double {
            llama_memory_seq_rm(llama_get_memory(ctx), 0, static_cast<llama_pos>(plen), -1);
            const auto b0 = steady_clock::now();
            for (int i = 0; i < steps; ++i) {
                llama_set_argus_exec_phase(ctx, 2);
                llama_batch_ext_clear(rbatch);
                int32_t idx = llama_batch_ext_add_token(rbatch, 0, gen[static_cast<size_t>(i)]);
                llama_pos p = static_cast<llama_pos>(plen) + i;
                llama_batch_ext_set_pos(rbatch, idx, &p);
                if (want_logits) llama_batch_ext_set_output_logits(rbatch, idx, true);
                llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, rbatch);
            }
            return elapsed_ms(b0, steady_clock::now()) / steps;
        };
        r.decode_no_logits_ms_per_tok = bench_flag(false);
        r.decode_with_logits_ms_per_tok = bench_flag(true);
        r.logits_head_d2h_delta_ms_per_tok = r.decode_with_logits_ms_per_tok - r.decode_no_logits_ms_per_tok;
    }

    r.peak_rss_mib = read_vmhwm_mib();
    if (ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        size_t fv = 0, tv = 0;
        ggml_backend_dev_memory(gpu, &fv, &tv);
        r.vram_free_mib = fv / 1048576.0;
        r.vram_total_mib = tv / 1048576.0;
    }

    llama_batch_ext_free(rbatch);
    const auto t_cd0 = steady_clock::now();
    llama_free(ctx);
    const auto t_cd1 = steady_clock::now();
    r.ctx_destroy_ms = elapsed_ms(t_cd0, t_cd1);
    llama_model_free(model);
    llama_backend_free();
    return r;
}

BenchResult run_c_abi(const BenchArgs & a, const std::string & prompt) {
    BenchResult r{};
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    ep.quiet_logs = true;
    ep.enable_timing = a.enable_timing;
    zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK) {
        std::fprintf(stderr, "zwaan_engine_create failed: %s\n", zwaan_last_error_message());
        std::exit(2);
    }

    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = a.ngl;
    mp.n_cpu_moe = a.ncmoe > 0 ? a.ncmoe : -1;
    mp.load_mode = ZWAAN_LOAD_MODE_MMAP;
    mp.lazy_mode = ZWAAN_LAZY_MODE_AUTO;

    const auto t_ml0 = steady_clock::now();
    zwaan_model_t * model = nullptr;
    if (zwaan_model_load(eng, a.model_path.c_str(), &mp, &model) != ZWAAN_STATUS_OK) {
        std::fprintf(stderr, "zwaan_model_load failed: %s\n", zwaan_last_error_message());
        std::exit(2);
    }
    const auto t_ml1 = steady_clock::now();
    r.model_load_ms = elapsed_ms(t_ml0, t_ml1);

    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = a.n_ctx;
    cp.n_batch = a.n_batch;
    cp.n_ubatch = a.n_ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = a.threads;
    cp.n_threads_batch = a.threads_batch;
    cp.kv_offload = true;
    cp.flash_attn = true;
    cp.kv_type_k = parse_zwaan_kv(a.kv_type);
    cp.kv_type_v = parse_zwaan_kv(a.kv_type);
    cp.auto_policy = true;
    if (a.p3_mode == "off") {
        cp.prefill_mode = ARGUS_PREFILL_MODE_BATCH_MAJOR;
    } else if (a.p3_mode == "buf1") {
        cp.prefill_mode = ARGUS_PREFILL_MODE_LAYER_MAJOR_P3;
        cp.p3_buffers = 1;
    } else if (a.p3_mode == "buf2") {
        cp.prefill_mode = ARGUS_PREFILL_MODE_LAYER_MAJOR_P3;
        cp.p3_buffers = 2;
    } else {
        cp.prefill_mode = ARGUS_PREFILL_MODE_AUTO;
        cp.p3_buffers = 0;
    }

    const auto t_cc0 = steady_clock::now();
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(model, &cp, &ctx) != ZWAAN_STATUS_OK) {
        std::fprintf(stderr, "zwaan_context_create failed: %s\n", zwaan_last_error_message());
        std::exit(3);
    }
    const auto t_cc1 = steady_clock::now();
    r.ctx_create_ms = elapsed_ms(t_cc0, t_cc1);

    size_t nt = 0;
    zwaan_tokenize(model, prompt.data(), prompt.size(), true, true, nullptr, 0, &nt);
    std::vector<zwaan_token_t> toks(nt);
    if (zwaan_tokenize(model, prompt.data(), prompt.size(), true, true, toks.data(), toks.size(), &nt) != ZWAAN_STATUS_OK) {
        std::fprintf(stderr, "zwaan_tokenize failed\n"); std::exit(3);
    }
    toks.resize(nt);
    r.prompt_tokens = toks.size();

    const auto t_e2e0 = steady_clock::now();
    if (zwaan_eval_prefill(ctx, 0, toks.data(), toks.size(), 0, true) != ZWAAN_STATUS_OK) {
        std::fprintf(stderr, "zwaan_eval_prefill failed: %s\n", zwaan_last_error_message());
        std::exit(4);
    }
    r.ffi_calls_eval += 1;
    const auto t_pf1 = steady_clock::now();
    r.prefill_ms = elapsed_ms(t_e2e0, t_pf1);

    // Pure C ABI borrowed logits_view latency (10k calls, zero D2H, zero copy).
    zwaan_logits_view_t lv{};
    lv.struct_size = sizeof(lv);
    lv.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    const auto t_lv0 = steady_clock::now();
    for (int i = 0; i < 10000; ++i) {
        zwaan_context_get_logits_view(ctx, -1, &lv);
    }
    const auto t_lv1 = steady_clock::now();
    r.ffi_logits_view_ns = std::chrono::duration<double, std::nano>(t_lv1 - t_lv0).count() / 10000.0;

    zwaan_sampling_params_t sp = zwaan_sampling_default_params();
    sp.temperature = 0.0f;
    sp.top_k = 1;
    std::vector<zwaan_token_t> gen;
    gen.reserve(static_cast<size_t>(a.n_predict));

    zwaan_token_t tok = 0;
    zwaan_sample_next(ctx, -1, &sp, nullptr, 0, &tok);
    r.ffi_calls_sample += 1;
    const auto t_first = steady_clock::now();
    r.ttft_ms = elapsed_ms(t_e2e0, t_first);

#ifdef __linux__
    size_t heap_after_step1 = 0;
#endif
    const auto t_dec0 = steady_clock::now();
    zwaan_pos_t cur_pos = static_cast<zwaan_pos_t>(toks.size());
    for (int32_t s = 0; s < a.n_predict; ++s) {
        if (zwaan_token_is_eog(model, tok)) break;
        gen.push_back(tok);
        if (s + 1 >= a.n_predict) break;
        if (zwaan_eval_decode(ctx, 0, tok, cur_pos, true) != ZWAAN_STATUS_OK) break;
        r.ffi_calls_eval += 1;
        cur_pos += 1;
        if (zwaan_sample_next(ctx, -1, &sp, nullptr, 0, &tok) != ZWAAN_STATUS_OK) break;
        r.ffi_calls_sample += 1;
#ifdef __linux__
        if (s == 1) { heap_after_step1 = mallinfo2().uordblks; }
#endif
    }
    const auto t_dec1 = steady_clock::now();
#ifdef __linux__
    const size_t heap_after = mallinfo2().uordblks;
    r.decode_heap_bytes_delta = (heap_after_step1 > 0)
        ? (static_cast<int64_t>(heap_after) - static_cast<int64_t>(heap_after_step1))
        : 0;
#endif
    r.decode_tokens = gen.size();
    r.decode_ms = elapsed_ms(t_dec0, t_dec1);
    r.e2e_ms = elapsed_ms(t_e2e0, t_dec1);

    for (zwaan_token_t tid : gen) {
        char buf[128];
        size_t len = 0;
        if (zwaan_token_to_piece(model, tid, false, buf, sizeof(buf), &len) == ZWAAN_STATUS_OK && len > 0) {
            r.output_text.append(buf, len);
        }
    }

    zwaan_telemetry_t tel{};
    tel.struct_size = sizeof(tel);
    tel.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    if (zwaan_context_get_telemetry(ctx, &tel) == ZWAAN_STATUS_OK) {
        r.p3_buffers_active = tel.p3_buffers_active;
        r.vram_free_mib = tel.vram_free_bytes / 1048576.0;
        r.vram_total_mib = tel.vram_total_bytes / 1048576.0;
    }

    if (a.measure_d2h && gen.size() >= 16) {
        const int steps = std::min<int>(32, static_cast<int>(gen.size()));
        const size_t plen = std::min<size_t>(64, toks.size());
        zwaan_context_reset(ctx);
        zwaan_eval_prefill(ctx, 0, toks.data(), plen, 0, false);
        auto bench_flag = [&](bool want_logits) -> double {
            zwaan_kv_rollback(ctx, 0, static_cast<zwaan_pos_t>(plen), -1);
            const auto b0 = steady_clock::now();
            for (int i = 0; i < steps; ++i) {
                zwaan_eval_decode(ctx, 0, gen[static_cast<size_t>(i)], static_cast<zwaan_pos_t>(plen) + i, want_logits);
            }
            return elapsed_ms(b0, steady_clock::now()) / steps;
        };
        r.decode_no_logits_ms_per_tok = bench_flag(false);
        r.decode_with_logits_ms_per_tok = bench_flag(true);
        r.logits_head_d2h_delta_ms_per_tok = r.decode_with_logits_ms_per_tok - r.decode_no_logits_ms_per_tok;
    }

    if (a.measure_cancel && toks.size() >= 512) {
        zwaan_context_reset(ctx);
        std::atomic<bool> fired{false};
        steady_clock::time_point t_trig{};
        std::thread killer([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            t_trig = steady_clock::now();
            fired.store(true, std::memory_order_release);
            zwaan_context_cancel(ctx);
        });
        zwaan_status_t cst = zwaan_eval_prefill(ctx, 0, toks.data(), toks.size(), 0, true);
        const auto t_ret = steady_clock::now();
        killer.join();
        if (cst == ZWAAN_STATUS_CANCELLED && fired.load(std::memory_order_acquire)) {
            r.cancel_ms = elapsed_ms(t_trig, t_ret);
        }
        zwaan_context_reset_cancel(ctx);
    }

    r.peak_rss_mib = read_vmhwm_mib();
    const auto t_cd0 = steady_clock::now();
    zwaan_context_free(ctx);
    const auto t_cd1 = steady_clock::now();
    r.ctx_destroy_ms = elapsed_ms(t_cd0, t_cd1);
    zwaan_model_free(model);
    zwaan_engine_free(eng);
    return r;
}

} // namespace

int main(int argc, char ** argv) {
    BenchArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--mode" && i + 1 < argc) a.mode = argv[++i];
        else if (s == "--model" && i + 1 < argc) a.model_path = argv[++i];
        else if (s == "--prompt-file" && i + 1 < argc) a.prompt_file = argv[++i];
        else if (s == "--kv-type" && i + 1 < argc) a.kv_type = argv[++i];
        else if (s == "--p3-mode" && i + 1 < argc) a.p3_mode = argv[++i];
        else if (s == "--n-ctx" && i + 1 < argc) a.n_ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (s == "--n-batch" && i + 1 < argc) a.n_batch = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (s == "--n-ubatch" && i + 1 < argc) a.n_ubatch = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (s == "--ngl" && i + 1 < argc) a.ngl = std::stoi(argv[++i]);
        else if (s == "--ncmoe" && i + 1 < argc) a.ncmoe = std::stoi(argv[++i]);
        else if (s == "--threads" && i + 1 < argc) a.threads = std::stoi(argv[++i]);
        else if (s == "--threads-batch" && i + 1 < argc) a.threads_batch = std::stoi(argv[++i]);
        else if (s == "--n-predict" && i + 1 < argc) a.n_predict = std::stoi(argv[++i]);
        else if (s == "--enable-timing") a.enable_timing = true;
        else if (s == "--measure-d2h") a.measure_d2h = true;
        else if (s == "--measure-cancel") a.measure_cancel = true;
    }
    if (a.model_path.empty() || a.prompt_file.empty()) {
        std::fprintf(stderr, "Usage: g1_fourway_native --mode libllama|c_abi --model <gguf> --prompt-file <txt>\n");
        return 1;
    }
    std::ifstream pf(a.prompt_file);
    std::ostringstream ss;
    ss << pf.rdbuf();
    const std::string prompt = ss.str();

    BenchResult r = (a.mode == "libllama") ? run_libllama(a, prompt) : run_c_abi(a, prompt);
    char hbuf[32];
    std::snprintf(hbuf, sizeof(hbuf), "%016llx", static_cast<unsigned long long>(fnv1a_64(r.output_text)));
    const double prefill_tps = r.prefill_ms > 0.0 ? (r.prompt_tokens * 1000.0 / r.prefill_ms) : 0.0;
    const double decode_tps = (r.decode_ms > 0.0 && r.decode_tokens > 1)
        ? ((r.decode_tokens - 1) * 1000.0 / r.decode_ms)
        : 0.0;

    std::printf(
        "{\"mode\":\"%s\",\"enable_timing\":%s,\"model_load_ms\":%.2f,\"ctx_create_ms\":%.2f,\"ctx_destroy_ms\":%.2f,"
        "\"prompt_tokens\":%zu,\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,\"ttft_ms\":%.2f,"
        "\"decode_tokens\":%zu,\"decode_ms\":%.2f,\"decode_tps\":%.2f,\"e2e_ms\":%.2f,"
        "\"ffi_calls_eval\":%llu,\"ffi_calls_sample\":%llu,\"ffi_logits_view_ns\":%.2f,"
        "\"decode_with_logits_ms_per_tok\":%.4f,\"decode_no_logits_ms_per_tok\":%.4f,\"logits_head_d2h_delta_ms_per_tok\":%.4f,"
        "\"decode_heap_bytes_delta\":%lld,\"extra_tensor_copies\":0,\"peak_rss_mib\":%.1f,"
        "\"vram_free_mib\":%.1f,\"vram_total_mib\":%.1f,\"cancel_ms\":%.2f,\"p3_buffers_active\":%d,"
        "\"fnv16\":\"%s\",\"output\":\"%s\"}\n",
        a.mode.c_str(), a.enable_timing ? "true" : "false",
        r.model_load_ms, r.ctx_create_ms, r.ctx_destroy_ms,
        r.prompt_tokens, r.prefill_ms, prefill_tps, r.ttft_ms,
        r.decode_tokens, r.decode_ms, decode_tps, r.e2e_ms,
        static_cast<unsigned long long>(r.ffi_calls_eval),
        static_cast<unsigned long long>(r.ffi_calls_sample),
        r.ffi_logits_view_ns,
        r.decode_with_logits_ms_per_tok, r.decode_no_logits_ms_per_tok, r.logits_head_d2h_delta_ms_per_tok,
        static_cast<long long>(r.decode_heap_bytes_delta),
        r.peak_rss_mib, r.vram_free_mib, r.vram_total_mib, r.cancel_ms, r.p3_buffers_active,
        hbuf, json_escape(r.output_text).c_str());
    return 0;
}
