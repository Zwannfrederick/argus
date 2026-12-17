// ARGUS G3 M4 Layer-Level Differential Verifier & 128-Token / Multi-Turn Native Tracer.
// Built and linked WITHOUT libllama.so (links ONLY argus_native_runtime + argus_native_core + ggml).

#include "argus_qwen2_runner.h"
#include "argus_weight_loader.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace argus::native;

struct DiffMetrics {
    std::string stage;
    size_t      n_elems       = 0;
    double      max_abs       = 0.0;
    double      mean_abs      = 0.0;
    double      rel_err       = 0.0; // ||a-b||_2 / max(||b||_2, 1e-12)
    double      rmse          = 0.0;
    double      cosine        = 1.0;
    int64_t     nan_inf       = 0;
    bool        bit_exact     = false;
};

static bool load_f32_bin(const std::string & path, std::vector<float> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { return false; }
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz % sizeof(float)) != 0) { return false; }
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz) / sizeof(float));
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), sz));
}

// Reads G2 golden tensor dump written by argus_diff_diag: 40-byte header {type, ne[0..3]} + raw bytes.
static bool load_golden_tensor_f32(const std::string & path, std::vector<float> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { return false; }
    const std::streamsize sz = f.tellg();
    if (sz <= 40) { return false; }
    f.seekg(0, std::ios::beg);
    int64_t hdr[5]{};
    if (!f.read(reinterpret_cast<char *>(hdr), sizeof(hdr))) { return false; }
    if (hdr[0] != static_cast<int64_t>(GGML_TYPE_F32)) { return false; }
    const size_t payload = static_cast<size_t>(sz - 40);
    if ((payload % sizeof(float)) != 0) { return false; }
    out.resize(payload / sizeof(float));
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(payload)));
}

static DiffMetrics compute_diff(const std::string & stage, const float * a, const float * b, size_t n) {
    DiffMetrics m{};
    m.stage   = stage;
    m.n_elems = n;
    double sum_abs = 0.0, sum_sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    bool exact = true;
    for (size_t i = 0; i < n; ++i) {
        const float va = a[i], vb = b[i];
        if (!std::isfinite(va)) { ++m.nan_inf; exact = false; continue; }
        if (std::memcmp(&va, &vb, sizeof(float)) != 0) { exact = false; }
        const double d = std::abs(static_cast<double>(va) - static_cast<double>(vb));
        if (d > m.max_abs) { m.max_abs = d; }
        sum_abs += d;
        sum_sq  += d * d;
        dot     += static_cast<double>(va) * static_cast<double>(vb);
        na      += static_cast<double>(va) * static_cast<double>(va);
        nb      += static_cast<double>(vb) * static_cast<double>(vb);
    }
    m.mean_abs  = n > 0 ? sum_abs / static_cast<double>(n) : 0.0;
    m.rmse      = n > 0 ? std::sqrt(sum_sq / static_cast<double>(n)) : 0.0;
    m.rel_err   = std::sqrt(sum_sq) / std::max(std::sqrt(nb), 1e-12);
    m.cosine    = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    m.bit_exact = exact;
    return m;
}

static std::vector<int32_t> parse_csv_i32(const std::string & csv) {
    std::vector<int32_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) { out.push_back(std::stoi(item)); }
    }
    return out;
}

static ggml_type parse_kv_type(const std::string & s) {
    if (s == "q8_0") { return GGML_TYPE_Q8_0; }
    if (s == "q4_0") { return GGML_TYPE_Q4_0; }
    if (s == "f32")  { return GGML_TYPE_F32; }
    return GGML_TYPE_F16;
}

static ggml_backend_dev_t find_gpu_device(int ngl) {
    ggml_backend_load_all();
    if (ngl <= 0) { return nullptr; }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return d;
        }
    }
    return nullptr;
}

static std::string map_native_to_golden_file(const std::string & name) {
    if (name == "inp_embd")      { return "inp_embd__occ0.bin"; }
    if (name == "result_norm")   { return "result_norm__occ0.bin"; }
    if (name == "result_output") { return "result_output__occ0.bin"; }
    const auto dash = name.rfind('-');
    if (dash == std::string::npos) { return ""; }
    const std::string prefix = name.substr(0, dash);
    const std::string idx    = name.substr(dash + 1);
    if (prefix == "attn_norm")  { return "attn_norm-" + idx + "__occ0.bin"; }
    if (prefix == "Qcur_proj")  { return "Qcur-" + idx + "__occ1.bin"; }
    if (prefix == "Qcur")       { return "Qcur-" + idx + "__occ3.bin"; }
    if (prefix == "Kcur_proj")  { return "Kcur-" + idx + "__occ1.bin"; }
    if (prefix == "Kcur")       { return "Kcur-" + idx + "__occ3.bin"; }
    if (prefix == "Vcur")       { return "Vcur-" + idx + "__occ1.bin"; }
    if (prefix == "__fattn__")  { return "kqv_out-" + idx + "__occ0.bin"; }
    if (prefix == "ffn_inp")    { return "ffn_inp-" + idx + "__occ0.bin"; }
    if (prefix == "ffn_norm")   { return "ffn_norm-" + idx + "__occ0.bin"; }
    if (prefix == "ffn_out")    { return "ffn_out-" + idx + "__occ0.bin"; }
    if (prefix == "l_out")      { return "l_out-" + idx + "__occ0.bin"; }
    return "";
}

static int run_layer_diff(int argc, char ** argv) {
    if (argc < 7) {
        std::cerr << "Usage: --layer-diff <model> <golden_dir> <ngl> <use_fa> <out_json>\n";
        return 2;
    }
    const std::string model_path = argv[2];
    const std::string golden_dir = argv[3];
    const int         ngl        = std::atoi(argv[4]);
    const bool        use_fa     = std::atoi(argv[5]) != 0;
    const std::string out_json   = argv[6];

    // Read golden prompt_ids.txt (comma- or whitespace-separated)
    std::vector<int32_t> prompt_ids;
    {
        std::ifstream pf(golden_dir + "/prompt_ids.txt");
        std::string line;
        while (std::getline(pf, line)) {
            for (char & c : line) { if (c == ' ' || c == '\t' || c == '\r') { c = ','; } }
            auto part = parse_csv_i32(line);
            prompt_ids.insert(prompt_ids.end(), part.begin(), part.end());
        }
    }
    if (prompt_ids.empty()) {
        std::cerr << "FAIL reading prompt_ids.txt from " << golden_dir << "\n";
        return 1;
    }

    ggml_backend_dev_t gpu_dev = find_gpu_device(ngl);
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = ngl;
    wopt.gpu_device   = gpu_dev;
    std::unique_ptr<NativeWeightModel> model;
    auto wr = NativeWeightModel::load(model_path, wopt, model);
    if (!wr.ok) { std::cerr << "FAIL load: " << wr.error << "\n"; return 1; }

    Qwen2ContextConfig ccfg{};
    ccfg.n_ctx         = 2048;
    ccfg.n_ubatch      = 512;
    ccfg.kv_type_k     = GGML_TYPE_F16;
    ccfg.kv_type_v     = GGML_TYPE_F16;
    ccfg.kv_offload    = (gpu_dev != nullptr);
    ccfg.attn_dispatch = use_fa ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;

    std::unique_ptr<Qwen2Runner> runner;
    auto cr = Qwen2Runner::create(*model, ccfg, runner);
    if (!cr.ok()) { std::cerr << "FAIL runner: " << cr.error << "\n"; return 1; }

    std::vector<DiffMetrics> results;
    std::string first_diverging;
    double worst_max_abs = 0.0;
    int bit_exact_count = 0;

    runner->set_node_observer([&](const std::string & name, const ggml_tensor * t) {
        const std::string gfile = map_native_to_golden_file(name);
        if (gfile.empty() || t->type != GGML_TYPE_F32) { return; }
        const std::string full_path = golden_dir + "/tensors/" + gfile;
        std::vector<float> ref_buf;
        if (!load_golden_tensor_f32(full_path, ref_buf)) { return; }
        const size_t n = static_cast<size_t>(ggml_nelements(t));
        if (n != ref_buf.size()) { return; }
        std::vector<float> nat_buf(n);
        ggml_backend_tensor_get(t, nat_buf.data(), 0, n * sizeof(float));
        DiffMetrics m = compute_diff(name, nat_buf.data(), ref_buf.data(), n);
        if (m.bit_exact) { ++bit_exact_count; }
        if (m.max_abs > worst_max_abs) { worst_max_abs = m.max_abs; }
        if (first_diverging.empty() && !m.bit_exact) {
            first_diverging = name + " (max_abs=" + std::to_string(m.max_abs) + ")";
        }
        results.push_back(std::move(m));
    }, [](const std::string & name) {
        return !map_native_to_golden_file(name).empty();
    });

    auto er = runner->eval_tokens(prompt_ids.data(), prompt_ids.size(), 0, true);
    if (!er.ok()) { std::cerr << "FAIL eval: " << er.error << "\n"; return 1; }

    // Also verify post-prefill F16 KV cache state against golden Kcur (post-RoPE) & Vcur across all 24 layers!
    double kv_k_worst_max_abs = 0.0, kv_v_worst_max_abs = 0.0;
    int kv_layers_verified = 0;
    for (int32_t il = 0; il < static_cast<int32_t>(model->arch().n_layers); ++il) {
        std::vector<uint8_t> k_raw, v_raw;
        std::vector<float> k_ref, v_ref;
        const std::string kfile = golden_dir + "/tensors/Kcur-" + std::to_string(il) + "__occ3.bin";
        const std::string vfile = golden_dir + "/tensors/Vcur-" + std::to_string(il) + "__occ1.bin";
        if (!runner->kv_cache().copy_layer_k_to_host(il, static_cast<int32_t>(prompt_ids.size()), k_raw)) { continue; }
        if (!runner->kv_cache().copy_layer_v_to_host(il, static_cast<int32_t>(prompt_ids.size()), v_raw)) { continue; }
        if (!load_golden_tensor_f32(kfile, k_ref) || !load_golden_tensor_f32(vfile, v_ref)) { continue; }

        // Reference KV cache stores F16(Kcur) and F16(Vcur); compare F16-quantized golden vs actual F16 KV bytes!
        const auto * k_f16 = reinterpret_cast<const ggml_fp16_t *>(k_raw.data());
        const auto * v_f16 = reinterpret_cast<const ggml_fp16_t *>(v_raw.data());
        for (size_t i = 0; i < k_ref.size(); ++i) {
            const float kv_val = ggml_fp16_to_fp32(k_f16[i]);
            const float ref_f16_val = ggml_fp16_to_fp32(ggml_fp32_to_fp16(k_ref[i]));
            kv_k_worst_max_abs = std::max<double>(kv_k_worst_max_abs, std::abs(kv_val - ref_f16_val));
        }
        for (size_t i = 0; i < v_ref.size(); ++i) {
            const float kv_val = ggml_fp16_to_fp32(v_f16[i]);
            const float ref_f16_val = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v_ref[i]));
            kv_v_worst_max_abs = std::max<double>(kv_v_worst_max_abs, std::abs(kv_val - ref_f16_val));
        }
        ++kv_layers_verified;
    }

    // Compare final logits against golden logits_step0.bin
    std::vector<float> ref_logits;
    load_f32_bin(golden_dir + "/logits_step0.bin", ref_logits);
    DiffMetrics logits_m = compute_diff("logits_step0", runner->logits_data(-1), ref_logits.data(), ref_logits.size());

    int32_t nat_top1 = -1;
    runner->sample_greedy(-1, nat_top1);
    int32_t ref_top1 = static_cast<int32_t>(
        std::distance(ref_logits.begin(), std::max_element(ref_logits.begin(), ref_logits.end())));

    std::ofstream jf(out_json);
    jf << std::setprecision(8);
    jf << "{\n"
       << "  \"model_filename\": \"" << fs::path(model_path).filename().string() << "\",\n"
       << "  \"ngl\": " << ngl << ",\n"
       << "  \"flash_attn\": " << (runner->stats().using_flash_attn ? "true" : "false") << ",\n"
       << "  \"stages_compared\": " << results.size() << ",\n"
       << "  \"bit_exact_stages\": " << bit_exact_count << ",\n"
       << "  \"worst_stage_max_abs\": " << worst_max_abs << ",\n"
       << "  \"first_diverging_op\": \"" << first_diverging << "\",\n"
       << "  \"kv_layers_verified\": " << kv_layers_verified << ",\n"
       << "  \"kv_k_f16_max_abs\": " << kv_k_worst_max_abs << ",\n"
       << "  \"kv_v_f16_max_abs\": " << kv_v_worst_max_abs << ",\n"
       << "  \"logits_step0\": {\n"
       << "    \"native_top1\": " << nat_top1 << ",\n"
       << "    \"ref_top1\": " << ref_top1 << ",\n"
       << "    \"bit_exact\": " << (logits_m.bit_exact ? "true" : "false") << ",\n"
       << "    \"max_abs\": " << logits_m.max_abs << ",\n"
       << "    \"mean_abs\": " << logits_m.mean_abs << ",\n"
       << "    \"rel_err\": " << logits_m.rel_err << ",\n"
       << "    \"rmse\": " << logits_m.rmse << ",\n"
       << "    \"cosine\": " << logits_m.cosine << ",\n"
       << "    \"nan_inf\": " << logits_m.nan_inf << "\n"
       << "  },\n"
       << "  \"stages\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto & s = results[i];
        jf << "    {\"stage\": \"" << s.stage << "\", \"n\": " << s.n_elems
           << ", \"bit_exact\": " << (s.bit_exact ? "true" : "false")
           << ", \"max_abs\": " << s.max_abs << ", \"mean_abs\": " << s.mean_abs
           << ", \"rel_err\": " << s.rel_err << ", \"rmse\": " << s.rmse
           << ", \"cosine\": " << s.cosine << ", \"nan_inf\": " << s.nan_inf << "}"
           << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";

    std::cout << "LAYER_DIFF [" << fs::path(model_path).filename().string()
              << " ngl=" << ngl << " fa=" << use_fa << "]: "
              << bit_exact_count << "/" << results.size() << " bit-exact stages, "
              << "worst_max_abs=" << worst_max_abs
              << ", kv_layers=" << kv_layers_verified << " (K_max=" << kv_k_worst_max_abs << ", V_max=" << kv_v_worst_max_abs << ")"
              << ", logits_max_abs=" << logits_m.max_abs << ", top1=" << nat_top1 << "/" << ref_top1
              << ", first_div=" << (first_diverging.empty() ? "NONE" : first_diverging) << "\n";
    return (nat_top1 == ref_top1 && logits_m.nan_inf == 0) ? 0 : 1;
}

static int run_decode_trace(int argc, char ** argv) {
    if (argc < 10) {
        std::cerr << "Usage: --decode-trace <model> <prompt_csv> <turn2_csv> <n_steps> <ngl> <use_fa> <kv_type> <out_dir> [teacher_ids_csv]\n";
        return 2;
    }
    const std::string model_path = argv[2];
    const auto prompt_ids        = parse_csv_i32(argv[3]);
    const auto turn2_ids         = parse_csv_i32(argv[4]);
    const int  n_steps           = std::atoi(argv[5]);
    const int  ngl               = std::atoi(argv[6]);
    const bool use_fa            = std::atoi(argv[7]) != 0;
    const ggml_type kv_t         = parse_kv_type(argv[8]);
    const std::string out_dir    = argv[9];
    const auto teacher_ids       = (argc >= 11 && argv[10][0] != '\0') ? parse_csv_i32(argv[10]) : std::vector<int32_t>{};

    fs::create_directories(out_dir);
    ggml_backend_dev_t gpu_dev = find_gpu_device(ngl);

    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = ngl;
    wopt.gpu_device   = gpu_dev;
    std::unique_ptr<NativeWeightModel> model;
    auto wr = NativeWeightModel::load(model_path, wopt, model);
    if (!wr.ok) { std::cerr << "FAIL load: " << wr.error << "\n"; return 1; }

    Qwen2ContextConfig ccfg{};
    ccfg.n_ctx         = 2048;
    ccfg.n_ubatch      = 512;
    ccfg.kv_type_k     = kv_t;
    ccfg.kv_type_v     = kv_t;
    ccfg.kv_offload    = (gpu_dev != nullptr);
    ccfg.attn_dispatch = use_fa ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;

    std::unique_ptr<Qwen2Runner> runner;
    auto cr = Qwen2Runner::create(*model, ccfg, runner);
    if (!cr.ok()) { std::cerr << "FAIL runner: " << cr.error << "\n"; return 1; }

    auto save_logits = [&](const std::string & fn) {
        std::ofstream f(out_dir + "/" + fn, std::ios::binary);
        f.write(reinterpret_cast<const char *>(runner->logits_data(-1)),
                static_cast<std::streamsize>(runner->vocab_size() * sizeof(float)));
    };

    // 1. Free-running N-step greedy decode
    std::vector<int32_t> free_ids;
    std::vector<float>   free_top1_logits;
    auto er = runner->eval_tokens(prompt_ids.data(), prompt_ids.size(), 0, true);
    if (!er.ok()) { std::cerr << "FAIL prefill: " << er.error << "\n"; return 1; }
    save_logits("free_logits_step0.bin");

    int32_t pos = static_cast<int32_t>(prompt_ids.size());
    for (int step = 0; step < n_steps; ++step) {
        int32_t tok = -1;
        runner->sample_greedy(-1, tok);
        free_ids.push_back(tok);
        free_top1_logits.push_back(runner->logits_data(-1)[tok]);
        if (step == 31) { save_logits("free_logits_step31.bin"); }
        if (step == n_steps - 1) { save_logits("free_logits_last.bin"); }
        if (step + 1 < n_steps) {
            auto dr = runner->eval_tokens(&tok, 1, pos, true);
            if (!dr.ok()) { std::cerr << "FAIL decode step " << step << ": " << dr.error << "\n"; return 1; }
            ++pos;
        }
    }

    // 2. Multi-turn context reuse: continue Turn 2 on SAME KV cache (after Turn 1's first 16 tokens via rollback!)
    // Roll back KV cleanly to prompt + 16 generated tokens, append turn2_ids, then generate 32 tokens!
    std::vector<int32_t> turn2_gen;
    if (!turn2_ids.empty()) {
        const int32_t turn1_keep = static_cast<int32_t>(prompt_ids.size()) + std::min<int32_t>(16, n_steps);
        // Ensure we keep exact Turn-1 token at turn1_keep - 1 in KV (note: free loop didn't feed last token if n_steps==16)
        runner->kv_rollback(turn1_keep, -1);
        auto t2r = runner->eval_tokens(turn2_ids.data(), turn2_ids.size(), runner->kv_n_used(), true);
        if (!t2r.ok()) { std::cerr << "FAIL turn2 prefill: " << t2r.error << "\n"; return 1; }
        save_logits("turn2_logits_step0.bin");
        int32_t t2_pos = runner->kv_n_used();
        for (int s = 0; s < 32; ++s) {
            int32_t tok = -1;
            runner->sample_greedy(-1, tok);
            turn2_gen.push_back(tok);
            if (s + 1 < 32) {
                auto dr = runner->eval_tokens(&tok, 1, t2_pos, true);
                if (!dr.ok()) { std::cerr << "FAIL turn2 decode: " << dr.error << "\n"; return 1; }
                ++t2_pos;
            }
        }
    }

    // 3. Optional Teacher-Forced decode over reference tokens
    std::vector<int32_t> tf_preds;
    std::vector<float>   tf_top1_logits;
    if (!teacher_ids.empty()) {
        runner->reset();
        auto r0 = runner->eval_tokens(prompt_ids.data(), prompt_ids.size(), 0, true);
        if (!r0.ok()) { std::cerr << "FAIL tf prefill: " << r0.error << "\n"; return 1; }
        int32_t tpos = static_cast<int32_t>(prompt_ids.size());
        for (size_t s = 0; s < teacher_ids.size(); ++s) {
            int32_t pred = -1;
            runner->sample_greedy(-1, pred);
            tf_preds.push_back(pred);
            tf_top1_logits.push_back(runner->logits_data(-1)[pred]);
            if (s == teacher_ids.size() - 1) { save_logits("tf_logits_last.bin"); }
            if (s + 1 < teacher_ids.size()) {
                const int32_t ref_tok = teacher_ids[s];
                auto dr = runner->eval_tokens(&ref_tok, 1, tpos, true);
                if (!dr.ok()) { std::cerr << "FAIL tf step: " << dr.error << "\n"; return 1; }
                ++tpos;
            }
        }
    }

    std::ofstream jf(out_dir + "/trace.json");
    jf << std::setprecision(8);
    jf << "{\n  \"free_ids\": [";
    for (size_t i = 0; i < free_ids.size(); ++i) { jf << (i ? "," : "") << free_ids[i]; }
    jf << "],\n  \"free_top1_logits\": [";
    for (size_t i = 0; i < free_top1_logits.size(); ++i) { jf << (i ? "," : "") << free_top1_logits[i]; }
    jf << "],\n  \"turn2_ids\": [";
    for (size_t i = 0; i < turn2_gen.size(); ++i) { jf << (i ? "," : "") << turn2_gen[i]; }
    jf << "],\n  \"tf_preds\": [";
    for (size_t i = 0; i < tf_preds.size(); ++i) { jf << (i ? "," : "") << tf_preds[i]; }
    jf << "],\n  \"tf_top1_logits\": [";
    for (size_t i = 0; i < tf_top1_logits.size(); ++i) { jf << (i ? "," : "") << tf_top1_logits[i]; }
    jf << "]\n}\n";
    std::cout << "NATIVE_TRACE ok: free=" << free_ids.size() << " turn2=" << turn2_gen.size()
              << " tf=" << tf_preds.size() << " -> " << out_dir << "\n";
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "Usage: argus_g3_native_diff (--layer-diff | --decode-trace) ...\n";
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "--layer-diff")   { return run_layer_diff(argc, argv); }
    if (mode == "--decode-trace") { return run_decode_trace(argc, argv); }
    std::cerr << "Unknown mode: " << mode << "\n";
    return 2;
}
