// ARGUS G3.11 Fair Paired C ABI Benchmark Driver.
// Dynamically loads either `libargus_engine.so` (reference) OR `libargus_native_engine.so`
// (ARGUS native) via dlopen() and runs the EXACT same workload & measurements through `include/argus_engine.h`!

#include "argus_engine.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

struct AbiSyms {
    void * dl = nullptr;
    decltype(&argus_engine_default_params)   engine_default_params = nullptr;
    decltype(&argus_model_default_params)    model_default_params = nullptr;
    decltype(&argus_context_default_params)  context_default_params = nullptr;
    decltype(&argus_sampling_default_params) sampling_default_params = nullptr;
    decltype(&argus_engine_create)           engine_create = nullptr;
    decltype(&argus_engine_free)             engine_free = nullptr;
    decltype(&argus_engine_get_capabilities) get_caps = nullptr;
    decltype(&argus_engine_discover_devices) discover_devs = nullptr;
    decltype(&argus_model_load)              model_load = nullptr;
    decltype(&argus_model_free)              model_free = nullptr;
    decltype(&argus_context_create)          ctx_create = nullptr;
    decltype(&argus_context_free)            ctx_free = nullptr;
    decltype(&argus_context_reset)           ctx_reset = nullptr;
    decltype(&argus_eval_prefill)            eval_prefill = nullptr;
    decltype(&argus_eval_decode)             eval_decode = nullptr;
    decltype(&argus_context_get_logits_view) get_logits_view = nullptr;
    decltype(&argus_sample_next)             sample_next = nullptr;
    decltype(&argus_context_get_telemetry)   get_tel = nullptr;
    decltype(&argus_tokenize)                tokenize = nullptr;
    decltype(&argus_last_error_message)      last_err = nullptr;
};

static bool load_syms(const std::string & so_path, AbiSyms & s) {
    s.dl = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!s.dl) { std::cerr << "dlopen failed: " << dlerror() << "\n"; return false; }
    auto get = [&](auto & fn, const char * nm) -> bool {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(s.dl, nm));
        if (!fn) { std::cerr << "missing symbol: " << nm << "\n"; return false; }
        return true;
    };
    return get(s.engine_default_params, "argus_engine_default_params")
        && get(s.model_default_params, "argus_model_default_params")
        && get(s.context_default_params, "argus_context_default_params")
        && get(s.sampling_default_params, "argus_sampling_default_params")
        && get(s.engine_create, "argus_engine_create")
        && get(s.engine_free, "argus_engine_free")
        && get(s.get_caps, "argus_engine_get_capabilities")
        && get(s.discover_devs, "argus_engine_discover_devices")
        && get(s.model_load, "argus_model_load")
        && get(s.model_free, "argus_model_free")
        && get(s.ctx_create, "argus_context_create")
        && get(s.ctx_free, "argus_context_free")
        && get(s.ctx_reset, "argus_context_reset")
        && get(s.eval_prefill, "argus_eval_prefill")
        && get(s.eval_decode, "argus_eval_decode")
        && get(s.get_logits_view, "argus_context_get_logits_view")
        && get(s.sample_next, "argus_sample_next")
        && get(s.get_tel, "argus_context_get_telemetry")
        && get(s.tokenize, "argus_tokenize")
        && get(s.last_err, "argus_last_error_message");
}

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

static uint32_t parse_kv(const std::string & s) {
    if (s == "q8_0") { return ARGUS_KV_DTYPE_Q8_0; }
    if (s == "q4_0") { return ARGUS_KV_DTYPE_Q4_0; }
    return ARGUS_KV_DTYPE_F16;
}

int main(int argc, char ** argv) {
    if (argc < 8) {
        std::cerr << "Usage: g3_abi_bench <lib_so> <model.gguf> <kv_type> <prompt_tokens> <decode_tokens> <ngl> <cold_fadvise:0|1>\n";
        return 2;
    }
    const std::string so_path    = argv[1];
    const std::string model_path = argv[2];
    const std::string kv_str     = argv[3];
    const int         n_prompt   = std::atoi(argv[4]);
    const int         n_decode   = std::atoi(argv[5]);
    const int         ngl        = std::atoi(argv[6]);
    const bool        cold_evict = (std::atoi(argv[7]) != 0);
    int n_threads = 4;
    int n_ubatch  = 512;
    int n_ctx_req = 0;
    for (int i = 8; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) { n_threads = std::atoi(argv[++i]); }
        else if (std::strcmp(argv[i], "--ubatch") == 0 && i + 1 < argc) { n_ubatch = std::atoi(argv[++i]); }
        else if (std::strcmp(argv[i], "--n-ctx") == 0 && i + 1 < argc) { n_ctx_req = std::atoi(argv[++i]); }
    }

    if (cold_evict) {
        // Evict ONLY this single model file's page-cache (never system-wide drop_caches!).
        const int fd = ::open(model_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
    }

    AbiSyms s{};
    if (!load_syms(so_path, s)) { return 1; }

    auto ep = s.engine_default_params();
    ep.quiet_logs = (std::getenv("ARGUS_BENCH_VERBOSE") == nullptr);
    ep.enable_timing = true;
    argus_engine_t * eng = nullptr;
    if (s.engine_create(&ep, &eng) != ARGUS_STATUS_OK) { std::cerr << "engine_create fail\n"; return 1; }

    argus_engine_capabilities_t caps{};
    s.get_caps(eng, &caps);

    auto get_vram_used_mib = [&]() -> double {
        argus_device_info_t devs[8]{};
        size_t n = 0;
        if (s.discover_devs(eng, devs, 8, &n) != ARGUS_STATUS_OK) { return 0.0; }
        for (size_t i = 0; i < n && i < 8; ++i) {
            if (devs[i].device_kind != ARGUS_DEVICE_CPU && devs[i].total_vram_bytes > 0) {
                return static_cast<double>(devs[i].total_vram_bytes - devs[i].free_vram_bytes) / 1048576.0;
            }
        }
        return 0.0;
    };
    const double vram_before = get_vram_used_mib();

    const auto t_load0 = std::chrono::steady_clock::now();
    auto mp = s.model_default_params();
    mp.n_gpu_layers = ngl;
    argus_model_t * model = nullptr;
    if (s.model_load(eng, model_path.c_str(), &mp, &model) != ARGUS_STATUS_OK) {
        std::cerr << "model_load fail: " << s.last_err() << "\n";
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    // Build deterministic prompt text and measure tokenization latency
    const std::string base_sent = "Explain in one clear sentence why memory bandwidth limits LLM token generation: ";
    std::string text;
    while (text.size() < static_cast<size_t>(n_prompt) * 8u) { text += base_sent; }
    std::vector<argus_token_t> toks(text.size() + 64);
    size_t n_tok = 0;
    const auto t_tok0 = std::chrono::steady_clock::now();
    if (s.tokenize(model, text.data(), text.size(), true, false, toks.data(), toks.size(), &n_tok) != ARGUS_STATUS_OK) {
        std::cerr << "tokenize fail\n";
        return 1;
    }
    const auto t_tok1 = std::chrono::steady_clock::now();
    const double tok_us = std::chrono::duration<double, std::micro>(t_tok1 - t_tok0).count();
    toks.resize(std::min<size_t>(n_tok, static_cast<size_t>(n_prompt)));

    const auto t_ctx0 = std::chrono::steady_clock::now();
    auto cp = s.context_default_params();
    const int min_ctx = std::max<int>(2048, n_prompt + n_decode + 128);
    cp.n_ctx           = static_cast<uint32_t>(n_ctx_req > 0 ? std::max(n_ctx_req, n_prompt + n_decode + 64) : min_ctx);
    cp.n_batch         = static_cast<uint32_t>(std::max<int>(512, n_prompt));
    cp.n_ubatch        = static_cast<uint32_t>(n_ubatch);
    cp.n_threads       = static_cast<uint32_t>(n_threads);
    cp.n_threads_batch = static_cast<uint32_t>(n_threads);
    cp.kv_offload      = (ngl > 0);
    cp.flash_attn      = true;
    cp.kv_type_k       = parse_kv(kv_str);
    cp.kv_type_v       = parse_kv(kv_str);
    argus_context_t * ctx = nullptr;
    if (s.ctx_create(model, &cp, &ctx) != ARGUS_STATUS_OK) {
        std::cerr << "ctx_create fail: " << s.last_err() << "\n";
        return 1;
    }
    const auto t_ctx1 = std::chrono::steady_clock::now();
    const double ctx_create_ms = std::chrono::duration<double, std::milli>(t_ctx1 - t_ctx0).count();

    // 1-token CUDA handle warmup + reset so steady-state prefill/decode isn't skewed by one-time cuBLAS init.
    if (!cold_evict && !toks.empty()) {
        (void)s.eval_decode(ctx, 0, toks[0], 0, true);
        (void)s.ctx_reset(ctx);
    }

    auto sp = s.sampling_default_params();
    sp.temperature = 0.0f;
    const bool fetch_full_logits = (std::getenv("ARGUS_BENCH_FETCH_LOGITS") != nullptr
        && std::strcmp(std::getenv("ARGUS_BENCH_FETCH_LOGITS"), "0") != 0);
    double logits_checksum = 0.0;

    const auto t_e2e0 = std::chrono::steady_clock::now();
    if (s.eval_prefill(ctx, 0, toks.data(), toks.size(), 0, true) != ARGUS_STATUS_OK) {
        std::cerr << "prefill fail: " << s.last_err() << "\n";
        return 1;
    }
    if (fetch_full_logits) {
        argus_logits_view_t lv{};
        if (s.get_logits_view(ctx, -1, &lv) != ARGUS_STATUS_OK || !lv.data || lv.vocab_size <= 0) {
            std::cerr << "get_logits_view0 fail: " << s.last_err() << "\n";
            return 1;
        }
        logits_checksum += static_cast<double>(lv.data[0]);
    }
    argus_token_t first_tok = -1;
    if (s.sample_next(ctx, -1, &sp, nullptr, 0, &first_tok) != ARGUS_STATUS_OK) {
        std::cerr << "sample0 fail\n";
        return 1;
    }
    const auto t_ttft = std::chrono::steady_clock::now();
    const double ttft_ms = std::chrono::duration<double, std::milli>(t_ttft - t_e2e0).count();

    std::vector<int32_t> gen;
    gen.reserve(static_cast<size_t>(n_decode));
    gen.push_back(first_tok);
    int32_t pos = static_cast<int32_t>(toks.size());

    const auto t_dec0 = std::chrono::steady_clock::now();
    for (int i = 1; i < n_decode; ++i) {
        if (s.eval_decode(ctx, 0, gen.back(), pos, true) != ARGUS_STATUS_OK) {
            std::cerr << "decode fail: " << s.last_err() << "\n";
            return 1;
        }
        if (fetch_full_logits) {
            argus_logits_view_t lv{};
            if (s.get_logits_view(ctx, -1, &lv) != ARGUS_STATUS_OK || !lv.data || lv.vocab_size <= 0) {
                std::cerr << "get_logits_view fail: " << s.last_err() << "\n";
                return 1;
            }
            logits_checksum += static_cast<double>(lv.data[0]);
        }
        argus_token_t nt = -1;
        if (s.sample_next(ctx, -1, &sp, nullptr, 0, &nt) != ARGUS_STATUS_OK) {
            std::cerr << "sample fail\n";
            return 1;
        }
        gen.push_back(nt);
        ++pos;
    }
    (void)logits_checksum;
    const auto t_dec1 = std::chrono::steady_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const double e2e_ms    = std::chrono::duration<double, std::milli>(t_dec1 - t_e2e0).count();

    const double vram_peak_delta = std::max(0.0, get_vram_used_mib() - vram_before);
    double rss_mib = 0.0, pss_mib = 0.0;
    probe_rss_pss_mib(rss_mib, pss_mib);

    argus_telemetry_t tel{};
    s.get_tel(ctx, &tel);

    bool has_libllama = false;
    {
        std::ifstream mf("/proc/self/maps");
        std::string line;
        while (std::getline(mf, line)) {
            if (line.find("libllama") != std::string::npos) { has_libllama = true; break; }
        }
    }

    const uint64_t hash = fnv1a_i32(gen);
    char hex[24];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(hash));

    std::cout << std::fixed << std::setprecision(4)
              << "{"
              << "\"impl\":\"" << caps.implementation_name << "\","
              << "\"backend\":\"" << caps.backend_name << "\","
              << "\"runtime_libllama\":" << (has_libllama ? "true" : "false") << ","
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
              << "\"last_eval_us\":" << tel.last_eval_us << ","
              << "\"last_logits_d2h_us\":" << tel.last_logits_view_us << ","
              << "\"output_hash\":\"" << hex << "\""
              << "}\n";

    s.ctx_free(ctx);
    s.model_free(model);
    s.engine_free(eng);
    dlclose(s.dl);
    return 0;
}
