// ARGUS G3-P P1 Runtime Stage Profiler & Roofline Analyzer (ZERO libllama!).
// Measures exact per-stage timings (build, alloc, h2d/prep, compute+sync, d2h, sample, FFI)
// for first-call prefill, steady-state warm prefill, cold-file prefill/decode, and steady-state decode,
// plus effective GPU DRAM bandwidth vs measured sustained hardware ceiling.

#include "argus_qwen2_runner.h"
#include "argus_tokenizer.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

using namespace argus::native;

static double med_d(std::vector<double> v) {
    if (v.empty()) { return 0.0; }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static ggml_backend_dev_t find_gpu_dev() {
    ggml_backend_load_all();
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!d) { continue; }
        const auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return d;
        }
    }
    return nullptr;
}

static void profile_variant(const std::string & tag, const std::string & model_path, ggml_type kv_type, int32_t n_prompt, int32_t n_decode, bool cold_evict, double hw_bw_gbs) {
    if (cold_evict) {
        int fd = ::open(model_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
    }

    ggml_backend_dev_t gpu = find_gpu_dev();
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = 99;
    wopt.gpu_device   = gpu;
    wopt.use_mmap     = true;
    wopt.reclaim_offloaded = true;

    auto t_ld0 = std::chrono::steady_clock::now();
    std::unique_ptr<NativeWeightModel> wm;
    auto mres = NativeWeightModel::load(model_path, wopt, wm);
    auto t_ld1 = std::chrono::steady_clock::now();
    if (!mres) { std::cerr << "load failed: " << mres.error << "\n"; std::exit(1); }

    std::unique_ptr<ArgusTokenizer> tok;
    auto tres = ArgusTokenizer::load(wm->gguf(), tok);
    if (!tres) { std::cerr << "tok load failed: " << tres.error << "\n"; std::exit(1); }

    const std::string base_sent = "Explain in one clear sentence why memory bandwidth limits LLM token generation: ";
    std::string text;
    while (text.size() < static_cast<size_t>(n_prompt) * 8u) { text += base_sent; }
    auto t_tk0 = std::chrono::steady_clock::now();
    std::vector<int32_t> prompt = tok->encode(text, true, false);
    auto t_tk1 = std::chrono::steady_clock::now();
    prompt.resize(std::min<size_t>(prompt.size(), static_cast<size_t>(n_prompt)));

    Qwen2ContextConfig cfg{};
    cfg.n_ctx = std::max<int32_t>(2048, n_prompt + n_decode + 128);
    cfg.n_ubatch = 512;
    cfg.n_threads = 4;
    cfg.n_threads_batch = 4;
    cfg.kv_type_k = kv_type;
    cfg.kv_type_v = kv_type;
    cfg.kv_offload = true;
    cfg.attn_dispatch = AttentionDispatch::FlashAttn;

    auto t_cx0 = std::chrono::steady_clock::now();
    std::unique_ptr<Qwen2Runner> runner;
    auto cres = Qwen2Runner::create(*wm, cfg, runner);
    auto t_cx1 = std::chrono::steady_clock::now();
    if (!cres) { std::cerr << "runner create failed: " << cres.error << "\n"; std::exit(1); }

    if (!cold_evict) {
        int32_t wtok = prompt[0];
        (void)runner->eval_tokens(&wtok, 1, 0, true);
        (void)runner->reset();
    }

    // 1. First-call prefill (matches CLI TTFT)
    auto t_p0 = std::chrono::steady_clock::now();
    auto r0 = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
    if (!r0) { std::cerr << "prefill failed: " << r0.error << "\n"; std::exit(1); }
    auto t_p1 = std::chrono::steady_clock::now();
    int32_t tok0 = -1;
    (void)runner->sample_greedy(-1, tok0);
    auto t_p2 = std::chrono::steady_clock::now();
    const auto st_pf1 = runner->stats();
    const double pf1_total_us = std::chrono::duration<double, std::micro>(t_p1 - t_p0).count();
    const double pf1_sample_us = std::chrono::duration<double, std::micro>(t_p2 - t_p1).count();
    const double pf1_prep_us = std::max(0.0, pf1_total_us - st_pf1.last_graph_build_us - st_pf1.last_graph_alloc_us - st_pf1.last_compute_us - st_pf1.last_logits_d2h_us);

    // 2. Steady-state decode (n_decode - 1 tokens)
    std::vector<double> d_total, d_build, d_alloc, d_comp, d_d2h, d_prep, d_samp;
    int32_t cur_tok = tok0;
    int32_t pos = static_cast<int32_t>(prompt.size());
    for (int i = 1; i < n_decode; ++i) {
        auto a = std::chrono::steady_clock::now();
        auto rd = runner->eval_tokens(&cur_tok, 1, pos, true);
        if (!rd) { std::cerr << "decode failed: " << rd.error << "\n"; std::exit(1); }
        auto b = std::chrono::steady_clock::now();
        int32_t nt = -1;
        (void)runner->sample_greedy(-1, nt);
        auto c = std::chrono::steady_clock::now();
        const auto s = runner->stats();
        const double tot = std::chrono::duration<double, std::micro>(b - a).count();
        const double smp = std::chrono::duration<double, std::micro>(c - b).count();
        const double prp = std::max(0.0, tot - s.last_graph_build_us - s.last_graph_alloc_us - s.last_compute_us - s.last_logits_d2h_us);
        // Skip first 3 decode steps (graph capture warmup) for steady-state medians
        if (i >= 4) {
            d_total.push_back(tot + smp);
            d_build.push_back(static_cast<double>(s.last_graph_build_us));
            d_alloc.push_back(static_cast<double>(s.last_graph_alloc_us));
            d_comp.push_back(static_cast<double>(s.last_compute_us));
            d_d2h.push_back(static_cast<double>(s.last_logits_d2h_us));
            d_prep.push_back(prp);
            d_samp.push_back(smp);
        }
        cur_tok = nt;
        ++pos;
    }
    const auto st_end = runner->stats();

    // 3. Steady-state warm prefill (3 repeats after reset, to separate 1st-call cuBLAS/VMM init from steady prefill!)
    std::vector<double> pfw_tot, pfw_build, pfw_alloc, pfw_comp, pfw_d2h, pfw_prep;
    for (int r = 0; r < 3; ++r) {
        (void)runner->reset();
        auto a = std::chrono::steady_clock::now();
        auto rp = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
        if (!rp) { std::cerr << "warm prefill fail\n"; std::exit(1); }
        auto b = std::chrono::steady_clock::now();
        const auto s = runner->stats();
        const double tot = std::chrono::duration<double, std::micro>(b - a).count();
        pfw_tot.push_back(tot);
        pfw_build.push_back(static_cast<double>(s.last_graph_build_us));
        pfw_alloc.push_back(static_cast<double>(s.last_graph_alloc_us));
        pfw_comp.push_back(static_cast<double>(s.last_compute_us));
        pfw_d2h.push_back(static_cast<double>(s.last_logits_d2h_us));
        pfw_prep.push_back(std::max(0.0, tot - s.last_graph_build_us - s.last_graph_alloc_us - s.last_compute_us - s.last_logits_d2h_us));
    }

    // Roofline math: GPU weight bytes + active KV bytes read per decode token
    const auto & arch = wm->arch();
    const double weight_bytes_gpu = static_cast<double>(wm->stats().gpu_transfer_bytes);
    const double kv_row_bytes = static_cast<double>(arch.n_layers) *
        (ggml_row_size(kv_type, arch.n_head_kv * arch.head_dim_k) +
         ggml_row_size(kv_type, arch.n_head_kv * arch.head_dim_v));
    const double active_kv_bytes = kv_row_bytes * static_cast<double>(n_prompt + n_decode / 2);
    const double total_bytes_per_tok = weight_bytes_gpu + active_kv_bytes;
    const double dec_med_us = med_d(d_total);
    const double dec_tps = 1.0e6 / dec_med_us;
    const double achieved_gbs = (total_bytes_per_tok / 1.0e9) / (dec_med_us / 1.0e6);
    const double dram_floor_us = (total_bytes_per_tok / 1.0e9) / hw_bw_gbs * 1.0e6;
    const double bw_util_pct = 100.0 * achieved_gbs / hw_bw_gbs;

    std::printf(
        "{"
        "\"tag\":\"%s\",\"kv\":\"%s\",\"prompt\":%d,\"decode\":%d,\"cold\":%s,"
        "\"load_ms\":%.2f,\"ctx_create_ms\":%.2f,\"tokenize_us\":%.1f,"
        "\"gpu_weight_mib\":%.2f,\"kv_active_mib\":%.2f,\"workspace_gpu_mib\":%.2f,"
        "\"graph_builds\":%llu,\"graph_allocs\":%llu,\"graph_reuses\":%llu,"
        "\"pf_first_us\":{\"total\":%.1f,\"build\":%llu,\"alloc\":%llu,\"prep_h2d\":%.1f,\"compute_sync\":%llu,\"d2h\":%llu,\"sample\":%.1f,\"tok_s\":%.1f},"
        "\"pf_warm_med_us\":{\"total\":%.1f,\"build\":%.1f,\"alloc\":%.1f,\"prep_h2d\":%.1f,\"compute_sync\":%.1f,\"d2h\":%.1f,\"tok_s\":%.1f},"
        "\"dec_steady_med_us\":{\"total\":%.1f,\"build\":%.1f,\"alloc\":%.1f,\"prep_h2d\":%.1f,\"compute_sync\":%.1f,\"d2h\":%.1f,\"sample\":%.1f,\"tok_s\":%.1f},"
        "\"roofline\":{\"bytes_per_tok_mb\":%.2f,\"dram_floor_us\":%.1f,\"dram_ceiling_tps\":%.1f,\"achieved_gbs\":%.2f,\"hw_sustained_gbs\":%.2f,\"bw_util_pct\":%.1f}"
        "}\n",
        tag.c_str(), ggml_type_name(kv_type), n_prompt, n_decode, cold_evict ? "true" : "false",
        std::chrono::duration<double, std::milli>(t_ld1 - t_ld0).count(),
        std::chrono::duration<double, std::milli>(t_cx1 - t_cx0).count(),
        std::chrono::duration<double, std::micro>(t_tk1 - t_tk0).count(),
        weight_bytes_gpu / 1048576.0, active_kv_bytes / 1048576.0,
        static_cast<double>(st_end.compute_workspace_gpu) / 1048576.0,
        static_cast<unsigned long long>(st_end.graph_builds),
        static_cast<unsigned long long>(st_end.graph_allocs),
        static_cast<unsigned long long>(st_end.graph_reuses),
        pf1_total_us + pf1_sample_us,
        static_cast<unsigned long long>(st_pf1.last_graph_build_us),
        static_cast<unsigned long long>(st_pf1.last_graph_alloc_us),
        pf1_prep_us,
        static_cast<unsigned long long>(st_pf1.last_compute_us),
        static_cast<unsigned long long>(st_pf1.last_logits_d2h_us),
        pf1_sample_us,
        n_prompt * 1.0e6 / (pf1_total_us + pf1_sample_us),
        med_d(pfw_tot), med_d(pfw_build), med_d(pfw_alloc), med_d(pfw_prep), med_d(pfw_comp), med_d(pfw_d2h),
        n_prompt * 1.0e6 / med_d(pfw_tot),
        dec_med_us, med_d(d_build), med_d(d_alloc), med_d(d_prep), med_d(d_comp), med_d(d_d2h), med_d(d_samp), dec_tps,
        total_bytes_per_tok / 1.0e6, dram_floor_us, 1.0e6 / dram_floor_us, achieved_gbs, hw_bw_gbs, bw_util_pct);
}

int main(int argc, char ** argv) {
    const double hw_bw = (argc > 1) ? std::atof(argv[1]) : 187.27;
    const std::string mdir = "scratch/models/qwen2.5-0.5b/";
    profile_variant("f16_p256",     mdir + "qwen2.5-0.5b-instruct-fp16.gguf",   GGML_TYPE_F16,  256, 64, false, hw_bw);
    profile_variant("q4_0_p256",    mdir + "qwen2.5-0.5b-instruct-q4_0.gguf",   GGML_TYPE_F16,  256, 64, false, hw_bw);
    profile_variant("q4_k_m_p15",   mdir + "qwen2.5-0.5b-instruct-q4_k_m.gguf", GGML_TYPE_F16,   15, 64, false, hw_bw);
    profile_variant("q4_k_m_p256",  mdir + "qwen2.5-0.5b-instruct-q4_k_m.gguf", GGML_TYPE_F16,  256, 64, false, hw_bw);
    profile_variant("q4_k_m_p1024", mdir + "qwen2.5-0.5b-instruct-q4_k_m.gguf", GGML_TYPE_F16, 1024, 64, false, hw_bw);
    profile_variant("q4_k_m_cold",  mdir + "qwen2.5-0.5b-instruct-q4_k_m.gguf", GGML_TYPE_F16,  256, 64, true,  hw_bw);
    return 0;
}
