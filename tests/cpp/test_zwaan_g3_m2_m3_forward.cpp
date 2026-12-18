// G3 M2 & M3 Standalone Verification: First Independent Zwaan Native Forward Pass & First Correct Token!
// Built, linked, and executed completely WITHOUT libllama.so.

#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace zwaan::native;

static std::vector<std::string> list_loaded_shared_libs() {
    std::ifstream f("/proc/self/maps");
    std::set<std::string> libs;
    std::string line;
    while (std::getline(f, line)) {
        const auto pos = line.find('/');
        if (pos == std::string::npos) { continue; }
        std::string path = line.substr(pos);
        if (path.find(".so") != std::string::npos) {
            const auto slash = path.rfind('/');
            libs.insert(slash != std::string::npos ? path.substr(slash + 1) : path);
        }
    }
    return {libs.begin(), libs.end()};
}

static bool load_f32_bin(const std::string & path, std::vector<float> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { return false; }
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz % sizeof(float)) != 0) { return false; }
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz) / sizeof(float));
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), sz));
}

int main(int argc, char ** argv) {
    const std::string model_path = (argc > 1)
        ? argv[1]
        : "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-fp16.gguf";
    const std::string golden_logits_path = (argc > 2)
        ? argv[2]
        : "scratch/g3-golden/f16/logits_step0.bin";
    const int ngl = (argc > 3) ? std::atoi(argv[3]) : 99;
    const bool use_fa = (argc > 4) ? (std::atoi(argv[4]) != 0) : true;
    const std::string evidence_out = (argc > 5) ? argv[5] : "";

    // Golden prompt token IDs for "Explain in one clear sentence why memory bandwidth limits LLM token generation:"
    const std::vector<int32_t> prompt_ids = {
        840, 20772, 304, 825, 2797, 11652, 3170, 4938, 33394, 13388, 444, 10994, 3950, 9471, 25
    };
    const std::vector<int32_t> ref_greedy_f16 = {
        330, 4086, 21634, 525, 6188, 311, 6923, 3460, 14713, 315, 1467, 6157, 11, 714, 807, 614
    };

    ggml_backend_load_all();
    ggml_backend_dev_t gpu_dev = nullptr;
    if (ngl > 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * d = ggml_backend_dev_get(i);
            const auto t = ggml_backend_dev_type(d);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                gpu_dev = d;
                break;
            }
        }
    }

    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = ngl;
    wopt.gpu_device   = gpu_dev;
    wopt.use_mmap     = true;
    std::unique_ptr<NativeWeightModel> model;
    auto wres = NativeWeightModel::load(model_path, wopt, model);
    if (!wres.ok) {
        std::cerr << "FAIL load model: " << wres.error << "\n";
        return 1;
    }

    Qwen2ContextConfig ccfg{};
    ccfg.n_ctx         = 2048;
    ccfg.n_ubatch      = 512;
    ccfg.n_threads     = 4;
    ccfg.n_threads_batch = 4;
    ccfg.kv_type_k     = GGML_TYPE_F16;
    ccfg.kv_type_v     = GGML_TYPE_F16;
    ccfg.kv_offload    = (gpu_dev != nullptr);
    ccfg.attn_dispatch = use_fa ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;

    std::unique_ptr<Qwen2Runner> runner;
    auto cres = Qwen2Runner::create(*model, ccfg, runner);
    if (!cres.ok()) {
        std::cerr << "FAIL create runner: " << cres.error << "\n";
        return 1;
    }

    // ---- M2: First Native Forward Pass ----
    const auto t0 = std::chrono::steady_clock::now();
    auto eres = runner->eval_tokens(prompt_ids.data(), prompt_ids.size(), 0, true);
    const auto t1 = std::chrono::steady_clock::now();
    if (!eres.ok()) {
        std::cerr << "FAIL M2 forward pass: " << eres.error << "\n";
        return 1;
    }
    const double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // ---- M3: First Native Token ----
    int32_t first_tok = -1;
    auto sres = runner->sample_greedy(-1, first_tok);
    if (!sres.ok()) {
        std::cerr << "FAIL M3 greedy sample: " << sres.error << "\n";
        return 1;
    }

    const float * nat_logits = runner->logits_data(-1);
    const int32_t n_vocab = runner->vocab_size();

    // Compare full step-0 logits against G2 golden reference
    std::vector<float> ref_logits;
    if (!load_f32_bin(golden_logits_path, ref_logits) || static_cast<int32_t>(ref_logits.size()) != n_vocab) {
        std::cerr << "FAIL loading golden logits from " << golden_logits_path << "\n";
        return 1;
    }

    int32_t ref_top1 = 0;
    float ref_max1 = -1e30f, ref_max2 = -1e30f;
    float nat_max1 = -1e30f, nat_max2 = -1e30f;
    double max_abs = 0.0, sum_abs = 0.0, sum_sq = 0.0;
    double dot = 0.0, n_nat = 0.0, n_ref = 0.0;
    int64_t nan_inf = 0;

    for (int32_t i = 0; i < n_vocab; ++i) {
        const float a = nat_logits[i];
        const float b = ref_logits[i];
        if (!std::isfinite(a)) { ++nan_inf; continue; }
        const double d = std::abs(static_cast<double>(a) - static_cast<double>(b));
        if (d > max_abs) { max_abs = d; }
        sum_abs += d;
        sum_sq  += d * d;
        dot     += static_cast<double>(a) * static_cast<double>(b);
        n_nat   += static_cast<double>(a) * static_cast<double>(a);
        n_ref   += static_cast<double>(b) * static_cast<double>(b);

        if (a > nat_max1) { nat_max2 = nat_max1; nat_max1 = a; }
        else if (a > nat_max2) { nat_max2 = a; }

        if (b > ref_max1) { ref_max2 = ref_max1; ref_max1 = b; ref_top1 = i; }
        else if (b > ref_max2) { ref_max2 = b; }
    }
    const double mean_abs = sum_abs / n_vocab;
    const double rmse     = std::sqrt(sum_sq / n_vocab);
    const double cosine   = dot / (std::sqrt(n_nat) * std::sqrt(n_ref));

    // Top-5 overlap
    std::vector<int32_t> nat_idx(n_vocab), ref_idx(n_vocab);
    std::iota(nat_idx.begin(), nat_idx.end(), 0);
    std::iota(ref_idx.begin(), ref_idx.end(), 0);
    std::partial_sort(nat_idx.begin(), nat_idx.begin() + 5, nat_idx.end(),
                      [&](int32_t i, int32_t j) { return nat_logits[i] > nat_logits[j]; });
    std::partial_sort(ref_idx.begin(), ref_idx.begin() + 5, ref_idx.end(),
                      [&](int32_t i, int32_t j) { return ref_logits[i] > ref_logits[j]; });
    int top5_overlap = 0;
    for (int i = 0; i < 5; ++i) {
        if (std::find(ref_idx.begin(), ref_idx.begin() + 5, nat_idx[i]) != ref_idx.begin() + 5) {
            ++top5_overlap;
        }
    }

    // Continue 16-step greedy decode to verify KV append + multi-step stability immediately!
    std::vector<int32_t> generated;
    generated.push_back(first_tok);
    int32_t cur_pos = static_cast<int32_t>(prompt_ids.size());
    const auto td0 = std::chrono::steady_clock::now();
    for (int step = 1; step < 16; ++step) {
        const int32_t tok = generated.back();
        auto dr = runner->eval_tokens(&tok, 1, cur_pos, true);
        if (!dr.ok()) {
            std::cerr << "FAIL decode step " << step << ": " << dr.error << "\n";
            return 1;
        }
        int32_t next_tok = -1;
        runner->sample_greedy(-1, next_tok);
        generated.push_back(next_tok);
        ++cur_pos;
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double decode15_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    int greedy16_matches = 0;
    for (size_t i = 0; i < generated.size() && i < ref_greedy_f16.size(); ++i) {
        if (generated[i] == ref_greedy_f16[i]) { ++greedy16_matches; }
    }

    // Verify ZERO libllama in /proc/self/maps at runtime!
    const auto libs = list_loaded_shared_libs();
    bool has_libllama = false;
    for (const auto & l : libs) {
        if (l.find("libllama") != std::string::npos) { has_libllama = true; }
    }

    const auto st = runner->stats();
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== Zwaan G3 M2/M3 FIRST INDEPENDENT NATIVE FORWARD PASS ===\n"
              << "Model:              " << model_path << "\n"
              << "GPU/FA:             ngl=" << ngl << " flash_attn=" << (st.using_flash_attn ? "ON" : "OFF") << "\n"
              << "Prefill (15 tok):   " << prefill_ms << " ms (graph_build=" << st.last_graph_build_us
              << " us, alloc=" << st.last_graph_alloc_us << " us, compute=" << st.last_compute_us << " us)\n"
              << "Decode (15 tok):    " << decode15_ms << " ms (" << (15000.0 / decode15_ms) << " tok/s)\n"
              << "Native Token 0:     " << first_tok << " (top1 logit=" << nat_max1 << ", margin=" << (nat_max1 - nat_max2) << ")\n"
              << "Reference Token 0:  " << ref_top1  << " (top1 logit=" << ref_max1 << ", margin=" << (ref_max1 - ref_max2) << ")\n"
              << "Logits Diff:        max_abs=" << max_abs << " mean_abs=" << mean_abs
              << " rmse=" << rmse << " cos=" << std::setprecision(8) << cosine
              << " top5_overlap=" << top5_overlap << "/5 nan_inf=" << nan_inf << "\n"
              << "16-tok Greedy:      " << greedy16_matches << "/16 matched reference\n"
              << "Generated IDs:      [";
    for (size_t i = 0; i < generated.size(); ++i) {
        std::cout << (i ? ", " : "") << generated[i];
    }
    std::cout << "]\n";
    std::cout << "Runtime libllama:   " << (has_libllama ? "PRESENT (FAIL!)" : "ABSENT (VERIFIED ZERO libllama)") << "\n";
    std::cout << "Loaded Zwaan/GGML:  ";
    for (const auto & l : libs) {
        if (l.find("zwaan") != std::string::npos || l.find("ggml") != std::string::npos ||
            l.find("cuda") != std::string::npos || l.find("cublas") != std::string::npos) {
            std::cout << l << " ";
        }
    }
    std::cout << "\n";

    if (!evidence_out.empty()) {
        std::ofstream jf(evidence_out);
        jf << std::setprecision(8);
        jf << "{\n"
           << "  \"milestone\": \"M3_first_independent_native_token\",\n"
           << "  \"model_filename\": \"qwen2.5-0.5b-instruct-fp16.gguf\",\n"
           << "  \"weights_dtype\": \"F16\",\n"
           << "  \"kv_dtype\": \"F16\",\n"
           << "  \"ngl\": " << ngl << ",\n"
           << "  \"flash_attn\": " << (st.using_flash_attn ? "true" : "false") << ",\n"
           << "  \"input_token_ids\": [840, 20772, 304, 825, 2797, 11652, 3170, 4938, 33394, 13388, 444, 10994, 3950, 9471, 25],\n"
           << "  \"native_output_token_id\": " << first_tok << ",\n"
           << "  \"reference_output_token_id\": " << ref_top1 << ",\n"
           << "  \"token_0_exact_match\": " << (first_tok == ref_top1 ? "true" : "false") << ",\n"
           << "  \"native_16_greedy_ids\": [";
        for (size_t i = 0; i < generated.size(); ++i) { jf << (i ? ", " : "") << generated[i]; }
        jf << "],\n"
           << "  \"reference_16_greedy_ids\": [330, 4086, 21634, 525, 6188, 311, 6923, 3460, 14713, 315, 1467, 6157, 11, 714, 807, 614],\n"
           << "  \"greedy_16_matches\": " << greedy16_matches << ",\n"
           << "  \"logits_comparison\": {\n"
           << "    \"vocab_size\": " << n_vocab << ",\n"
           << "    \"max_abs_diff\": " << max_abs << ",\n"
           << "    \"mean_abs_diff\": " << mean_abs << ",\n"
           << "    \"rmse\": " << rmse << ",\n"
           << "    \"cosine_similarity\": " << cosine << ",\n"
           << "    \"top5_overlap\": " << top5_overlap << ",\n"
           << "    \"native_top1_logit\": " << nat_max1 << ",\n"
           << "    \"native_top1_top2_margin\": " << (nat_max1 - nat_max2) << ",\n"
           << "    \"reference_top1_logit\": " << ref_max1 << ",\n"
           << "    \"reference_top1_top2_margin\": " << (ref_max1 - ref_max2) << ",\n"
           << "    \"nan_inf_count\": " << nan_inf << "\n"
           << "  },\n"
           << "  \"execution_time\": {\n"
           << "    \"prefill_15tok_ms\": " << prefill_ms << ",\n"
           << "    \"decode_15tok_ms\": " << decode15_ms << ",\n"
           << "    \"decode_tok_s\": " << (15000.0 / decode15_ms) << ",\n"
           << "    \"kv_cache_bytes\": " << st.kv_cache_bytes << ",\n"
           << "    \"compute_workspace_gpu_bytes\": " << st.compute_workspace_gpu << ",\n"
           << "    \"compute_workspace_cpu_bytes\": " << st.compute_workspace_cpu << "\n"
           << "  },\n"
           << "  \"runtime_libllama_loaded\": " << (has_libllama ? "true" : "false") << ",\n"
           << "  \"loaded_runtime_libraries\": [";
        for (size_t i = 0; i < libs.size(); ++i) {
            jf << (i ? ", " : "") << "\"" << libs[i] << "\"";
        }
        jf << "]\n}\n";
    }

    if (has_libllama || nan_inf > 0 || first_tok != ref_top1) {
        return 1;
    }
    return 0;
}
