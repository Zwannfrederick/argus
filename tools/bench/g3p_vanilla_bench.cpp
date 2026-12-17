// ARGUS G3-P P0 Vanilla Upstream llama.cpp Benchmark Driver.
// Links ONLY against unpatched upstream libllama.so (ZERO ARGUS patches or headers!)
// Uses the EXACT same prompt, context, KV types, warmup, timing, and FNV-1a output hash
// as tools/bench/g3_abi_bench.cpp so Arm A (Vanilla) vs Arm B (llama_ref) vs Arm C (Native)
// are strictly paired apples-to-apples comparisons.

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

static uint64_t fnv1a_i32(const std::vector<int32_t> & v) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t x : v) {
        const auto * p = reinterpret_cast<const uint8_t *>(&x);
        for (size_t i = 0; i < 4; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    }
    return h;
}

static void probe_rss_pss_mib(double & rss_mib, double & pss_mib) {
    rss_mib = 0.0; pss_mib = 0.0;
    std::ifstream f("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(f, line)) {
        uint64_t kb = 0;
        if (line.rfind("Rss:", 0) == 0 && std::sscanf(line.c_str() + 4, "%lu", &kb) == 1) {
            rss_mib = static_cast<double>(kb) / 1024.0;
        } else if (line.rfind("Pss:", 0) == 0 && std::sscanf(line.c_str() + 4, "%lu", &kb) == 1) {
            pss_mib = static_cast<double>(kb) / 1024.0;
        }
    }
}

static ggml_type parse_kv_ggml(const std::string & s) {
    if (s == "q8_0") { return GGML_TYPE_Q8_0; }
    if (s == "q4_0") { return GGML_TYPE_Q4_0; }
    return GGML_TYPE_F16;
}

static double get_gpu_vram_used_mib() {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) { continue; }
        const auto t = ggml_backend_dev_type(dev);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            size_t vf = 0, vt = 0;
            ggml_backend_dev_memory(dev, &vf, &vt);
            if (vt > 0) {
                return static_cast<double>(vt - vf) / 1048576.0;
            }
        }
    }
    return 0.0;
}

static int32_t sample_greedy_cpu(const float * logits, int32_t n_vocab) {
    int32_t best_id = 0;
    float   best_v  = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isnan(v) && v > best_v) {
            best_v  = v;
            best_id = i;
        }
    }
    return best_id;
}

static void quiet_log_cb(enum ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc < 7) {
        std::cerr << "Usage: g3p_vanilla_bench <model.gguf> <kv_type> <prompt_tokens> <decode_tokens> <ngl> <cold_fadvise:0|1> [--threads N] [--ubatch N] [--n-ctx N]\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string kv_str     = argv[2];
    const int         n_prompt   = std::atoi(argv[3]);
    const int         n_decode   = std::atoi(argv[4]);
    const int         ngl        = std::atoi(argv[5]);
    const bool        cold_evict = (std::atoi(argv[6]) != 0);
    int n_threads = 4;
    int n_ubatch  = 512;
    int n_ctx_req = 0;
    for (int i = 7; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) { n_threads = std::atoi(argv[++i]); }
        else if (std::strcmp(argv[i], "--ubatch") == 0 && i + 1 < argc) { n_ubatch = std::atoi(argv[++i]); }
        else if (std::strcmp(argv[i], "--n-ctx") == 0 && i + 1 < argc) { n_ctx_req = std::atoi(argv[++i]); }
    }

    if (cold_evict) {
        const int fd = ::open(model_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
    }

    const bool verbose = (std::getenv("ARGUS_BENCH_VERBOSE") != nullptr);
    if (!verbose) {
        llama_log_set(quiet_log_cb, nullptr);
    }
    llama_backend_init();

    const double vram_before = get_gpu_vram_used_mib();

    const auto t_load0 = std::chrono::steady_clock::now();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        std::cerr << "vanilla llama_model_load_from_file failed\n";
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // Exact same prompt construction as g3_abi_bench.cpp
    const std::string base_sent = "Explain in one clear sentence why memory bandwidth limits LLM token generation: ";
    std::string text;
    while (text.size() < static_cast<size_t>(n_prompt) * 8u) { text += base_sent; }
    std::vector<llama_token> toks(text.size() + 64);
    const auto t_tok0 = std::chrono::steady_clock::now();
    const int32_t n_tok = llama_tokenize(
        vocab, text.data(), static_cast<int32_t>(text.size()),
        toks.data(), static_cast<int32_t>(toks.size()), true, false);
    const auto t_tok1 = std::chrono::steady_clock::now();
    if (n_tok <= 0) {
        std::cerr << "vanilla tokenize failed\n";
        return 1;
    }
    const double tok_us = std::chrono::duration<double, std::micro>(t_tok1 - t_tok0).count();
    toks.resize(std::min<size_t>(static_cast<size_t>(n_tok), static_cast<size_t>(n_prompt)));

    const auto t_ctx0 = std::chrono::steady_clock::now();
    llama_context_params cp = llama_context_default_params();
    const int min_ctx = std::max<int>(2048, n_prompt + n_decode + 128);
    cp.n_ctx           = static_cast<uint32_t>(n_ctx_req > 0 ? std::max(n_ctx_req, n_prompt + n_decode + 64) : min_ctx);
    cp.n_batch         = static_cast<uint32_t>(std::max<int>(512, n_prompt));
    cp.n_ubatch        = static_cast<uint32_t>(n_ubatch);
    cp.n_threads       = n_threads;
    cp.n_threads_batch = n_threads;
    cp.offload_kqv     = (ngl > 0);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = parse_kv_ggml(kv_str);
    cp.type_v          = parse_kv_ggml(kv_str);
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::cerr << "vanilla llama_init_from_model failed\n";
        return 1;
    }
    const auto t_ctx1 = std::chrono::steady_clock::now();
    const double ctx_create_ms = std::chrono::duration<double, std::milli>(t_ctx1 - t_ctx0).count();

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    // 1-token warmup + KV clear (matches g3_abi_bench.cpp)
    if (!cold_evict && !toks.empty()) {
        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[0]);
        llama_pos p0 = 0;
        llama_batch_ext_set_pos(batch, idx, &p0);
        llama_batch_ext_set_output_logits(batch, idx, true);
        (void)llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_memory_clear(llama_get_memory(ctx), true);
    }

    // Prefill
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
        llama_pos pi = static_cast<llama_pos>(i);
        llama_batch_ext_set_pos(batch, idx, &pi);
        if (i + 1 == toks.size()) {
            llama_batch_ext_set_output_logits(batch, idx, true);
        }
    }

    const auto t_e2e0 = std::chrono::steady_clock::now();
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        std::cerr << "vanilla prefill llama_process failed\n";
        llama_batch_ext_free(batch);
        return 1;
    }
    const float * logits0 = llama_get_logits_ith(ctx, -1);
    const int32_t first_tok = sample_greedy_cpu(logits0, n_vocab);
    const auto t_ttft = std::chrono::steady_clock::now();
    const double ttft_ms = std::chrono::duration<double, std::milli>(t_ttft - t_e2e0).count();

    std::vector<int32_t> gen;
    gen.reserve(static_cast<size_t>(n_decode));
    gen.push_back(first_tok);
    int32_t pos = static_cast<int32_t>(toks.size());

    const auto t_dec0 = std::chrono::steady_clock::now();
    for (int i = 1; i < n_decode; ++i) {
        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, gen.back());
        llama_pos lpos = pos;
        llama_batch_ext_set_pos(batch, idx, &lpos);
        llama_batch_ext_set_output_logits(batch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::cerr << "vanilla decode llama_process failed at step " << i << "\n";
            llama_batch_ext_free(batch);
            return 1;
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        gen.push_back(sample_greedy_cpu(logits, n_vocab));
        ++pos;
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    llama_batch_ext_free(batch);

    const double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const double e2e_ms    = std::chrono::duration<double, std::milli>(t_dec1 - t_e2e0).count();

    const double vram_peak_delta = std::max(0.0, get_gpu_vram_used_mib() - vram_before);
    double rss_mib = 0.0, pss_mib = 0.0;
    probe_rss_pss_mib(rss_mib, pss_mib);

    const uint64_t hash = fnv1a_i32(gen);
    char hex[24];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(hash));

    std::cout << std::fixed << std::setprecision(4)
              << "{"
              << "\"impl\":\"vanilla_llama_cpp_1579b02\","
              << "\"backend\":\"llama_cpp_vanilla\","
              << "\"runtime_libllama\":true,"
              << "\"load_ms\":" << load_ms << ","
              << "\"ctx_create_ms\":" << ctx_create_ms << ","
              << "\"tokenize_us\":" << tok_us << ","
              << "\"prompt_tokens\":" << toks.size() << ","
              << "\"decode_tokens\":" << gen.size() << ","
              << "\"ttft_ms\":" << ttft_ms << ","
              << "\"prefill_tok_s\":" << (toks.size() * 1000.0 / ttft_ms) << ","
              << "\"decode_ms\":" << decode_ms << ","
              << "\"decode_tok_s\":" << ((gen.size() > 1 ? gen.size() - 1 : 1) * 1000.0 / decode_ms) << ","
              << "\"e2e_ms\":" << e2e_ms << ","
              << "\"vram_delta_mib\":" << vram_peak_delta << ","
              << "\"rss_mib\":" << rss_mib << ","
              << "\"pss_mib\":" << pss_mib << ","
              << "\"output_hash\":\"" << hex << "\""
              << "}\n";

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
