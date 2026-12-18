// Z0.2 KV Prefix Byte Integrity & Attention Output Differential Probe.
// Links against libzwaan_native_runtime + libzwaan_native_core + libggml (zero libllama).

#include "zwaan_backend.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace zwaan::native;

namespace {

struct AttnProbe {
    std::vector<float> layer0_attn;
    std::vector<float> mid_attn;
    std::string        observed_op = "standard";
};

bool copy_all_kv(const Qwen2Runner & runner, int32_t n_rows, int32_t n_layers,
                 std::vector<std::vector<uint8_t>> & out) {
    out.resize(static_cast<size_t>(n_layers) * 2);
    for (int32_t l = 0; l < n_layers; ++l) {
        if (!runner.kv_cache().copy_layer_k_to_host(l, n_rows, out[static_cast<size_t>(l) * 2]) ||
            !runner.kv_cache().copy_layer_v_to_host(l, n_rows, out[static_cast<size_t>(l) * 2 + 1])) {
            return false;
        }
    }
    return true;
}

void diff_vec(const std::vector<float> & a, const std::vector<float> & b,
              double & max_abs, double & rel_l2) {
    max_abs = 0.0;
    rel_l2  = 0.0;
    if (a.size() != b.size() || a.empty()) { return; }
    double sum_d2 = 0.0, sum_a2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        max_abs = std::max(max_abs, std::abs(d));
        sum_d2 += d * d;
        sum_a2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    rel_l2 = std::sqrt(sum_d2 / std::max(sum_a2, 1e-24));
}

ggml_backend_dev_t find_cuda_dev(const std::string & pci) {
    const std::string want = zwaan_normalize_pci_bus_id(pci.c_str());
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!d || !zwaan_backend_is_gpu_dev(d)) { continue; }
        const auto caps = zwaan_backend_classify_dev(d);
        if (caps.kind != ZWAAN_BACKEND_CUDA) { continue; }
        if (want.empty() || caps.pci_bus_id == want) { return d; }
    }
    return nullptr;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 7) {
        std::cerr << "Usage: z02_kv_probe <model> <cpu|cuda> <f16|q8_0|q4_0> <fa:0|1> <n_prompt> <prompt_name> [--pci ID]\n";
        return 2;
    }
    const std::string model_path  = argv[1];
    const std::string backend     = argv[2];
    const std::string kv_str      = argv[3];
    const bool        flash_attn  = (std::atoi(argv[4]) != 0);
    const int32_t     n_prompt    = std::atoi(argv[5]);
    const std::string prompt_name = argv[6];
    std::string pci;
    for (int i = 7; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--pci") { pci = argv[i + 1]; }
    }

    ensure_ggml_backends_loaded();
    ggml_backend_dev_t gpu = (backend == "cuda") ? find_cuda_dev(pci) : nullptr;
    if (backend == "cuda" && !gpu) {
        std::cerr << "No CUDA device available\n";
        return 2;
    }

    WeightMaterializeOptions wopt{};
    wopt.gpu_device   = gpu;
    wopt.n_gpu_layers = gpu ? 99 : 0;
    std::unique_ptr<NativeWeightModel> model;
    auto wr = NativeWeightModel::load(model_path, wopt, model);
    if (!wr.ok) { std::cerr << wr.error << "\n"; return 1; }

    std::unique_ptr<ZwaanTokenizer> tok;
    auto tr = ZwaanTokenizer::load(model->gguf(), tok);
    if (!tr.ok) { std::cerr << tr.error << "\n"; return 1; }

    std::string body_s = "The observatory log lists weather, telescope repairs, and handwritten measurements. ";
    std::string tail_s = "The calibration code is ORBIT-7319. What is the calibration code?";
    if (prompt_name == "code_lookup") {
        body_s = "def compute_hash(seed, count):\n    acc = seed ^ 0x9E3779B9\n    return acc\n";
        tail_s = "What hex constant XORs seed in compute_hash?";
    } else if (prompt_name == "multilingual_turkish") {
        body_s = "İstanbul gözlemevi kayıtları hava durumu, teleskop onarımları ve el yazısı ölçümleri içerir. ";
        tail_s = "Doğrulama kodu KUZEY-4821 olarak kaydedildi. Doğrulama kodu:";
    }
    auto body = tok->encode(body_s, false, false);
    auto tail = tok->encode(tail_s, false, false);
    std::vector<int32_t> tokens;
    while (static_cast<int32_t>(tokens.size() + tail.size()) < n_prompt) {
        tokens.insert(tokens.end(), body.begin(), body.end());
    }
    tokens.resize(static_cast<size_t>(std::max<int32_t>(1, n_prompt - static_cast<int32_t>(tail.size()))));
    tokens.insert(tokens.end(), tail.begin(), tail.end());
    const int32_t total = static_cast<int32_t>(tokens.size());
    const int32_t mid_layer = std::max<int32_t>(0, static_cast<int32_t>(model->arch().n_layers / 2));

    Qwen2ContextConfig cfg{};
    cfg.n_ctx         = std::max<int32_t>(512, total + 32);
    cfg.n_ubatch      = total;
    cfg.kv_offload    = (gpu != nullptr);
    cfg.attn_dispatch = flash_attn ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;
    cfg.kv_type_k     = cfg.kv_type_v = (kv_str == "q4_0") ? GGML_TYPE_Q4_0
                                      : (kv_str == "q8_0") ? GGML_TYPE_Q8_0
                                                           : GGML_TYPE_F16;

    auto attach_observer = [&](Qwen2Runner & r, AttnProbe & probe, int32_t chunk_len, bool is_last) {
        const std::string l0 = flash_attn ? "__fattn__-0" : "attn_out-0";
        const std::string lm = (flash_attn ? "__fattn__-" : "attn_out-") + std::to_string(mid_layer);
        if (flash_attn) { probe.observed_op = "ggml_flash_attn_ext"; }
        r.set_node_observer(
            [&, chunk_len, is_last, l0, lm](const std::string & name, const ggml_tensor * t) {
                if (!is_last || !t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { return; }
                const int64_t width = (name.rfind("__fattn__", 0) == 0)
                    ? (t->ne[0] * t->ne[1])
                    : t->ne[0];
                if (width <= 0) { return; }
                const int64_t row_idx = std::max<int64_t>(0, chunk_len - 1);
                const size_t bytes = static_cast<size_t>(width) * sizeof(float);
                if (name == l0) {
                    probe.layer0_attn.resize(static_cast<size_t>(width));
                    ggml_backend_tensor_get(t, probe.layer0_attn.data(), static_cast<size_t>(row_idx) * bytes, bytes);
                } else if (name == lm) {
                    probe.mid_attn.resize(static_cast<size_t>(width));
                    ggml_backend_tensor_get(t, probe.mid_attn.data(), static_cast<size_t>(row_idx) * bytes, bytes);
                }
            },
            [l0, lm](const std::string & name) { return name == l0 || name == lm; });
    };

    // 1. Cold full prefill
    AttnProbe cold_probe{};
    {
        std::unique_ptr<Qwen2Runner> r;
        auto cr = Qwen2Runner::create(*model, cfg, r);
        if (!cr.ok()) { std::cerr << cr.error << "\n"; return 1; }
        attach_observer(*r, cold_probe, total, true);
        auto er = r->eval_tokens(tokens.data(), tokens.size(), 0, true);
        if (!er.ok()) { std::cerr << er.error << "\n"; return 1; }
    }

    // 2. Incremental prefix (total - 1) -> snapshot prefix KV -> append 1 token -> verify prefix bytes unchanged!
    const int32_t prefix = total - 1;
    AttnProbe inc_probe{};
    bool prefix_bytes_identical = false;
    int32_t altered_tensors = 0;
    {
        Qwen2ContextConfig icfg = cfg;
        icfg.n_ubatch = std::min<int32_t>(64, prefix);
        std::unique_ptr<Qwen2Runner> r;
        auto cr = Qwen2Runner::create(*model, icfg, r);
        if (!cr.ok()) { std::cerr << cr.error << "\n"; return 1; }
        auto er1 = r->eval_tokens(tokens.data(), static_cast<size_t>(prefix), 0, false);
        if (!er1.ok()) { std::cerr << er1.error << "\n"; return 1; }
        std::vector<std::vector<uint8_t>> before_kv, after_kv;
        if (!copy_all_kv(*r, prefix, static_cast<int32_t>(model->arch().n_layers), before_kv)) {
            std::cerr << "copy_all_kv before failed\n";
            return 1;
        }
        attach_observer(*r, inc_probe, 1, true);
        auto er2 = r->eval_tokens(tokens.data() + prefix, 1, prefix, true);
        if (!er2.ok()) { std::cerr << er2.error << "\n"; return 1; }
        if (!copy_all_kv(*r, prefix, static_cast<int32_t>(model->arch().n_layers), after_kv)) {
            std::cerr << "copy_all_kv after failed\n";
            return 1;
        }
        for (size_t i = 0; i < before_kv.size(); ++i) {
            if (before_kv[i] != after_kv[i]) { ++altered_tensors; }
        }
        prefix_bytes_identical = (altered_tensors == 0);
    }

    double l0_max = 0.0, l0_rel = 0.0, mid_max = 0.0, mid_rel = 0.0;
    diff_vec(cold_probe.layer0_attn, inc_probe.layer0_attn, l0_max, l0_rel);
    diff_vec(cold_probe.mid_attn, inc_probe.mid_attn, mid_max, mid_rel);

    std::cout << "{"
              << "\"kv_dtype\":\"" << kv_str << "\","
              << "\"backend\":\"" << backend << "\","
              << "\"observed_attention_op\":\"" << cold_probe.observed_op << "\","
              << "\"n_prompt\":" << total << ","
              << "\"prefix_tokens\":" << prefix << ","
              << "\"prefix_bytes_identical\":" << (prefix_bytes_identical ? "true" : "false") << ","
              << "\"altered_kv_tensors\":" << altered_tensors << ","
              << "\"layer0_attn_max_abs_delta\":" << l0_max << ","
              << "\"layer0_attn_rel_l2\":" << l0_rel << ","
              << "\"mid_layer\":" << mid_layer << ","
              << "\"mid_layer_attn_max_abs_delta\":" << mid_max << ","
              << "\"mid_layer_attn_rel_l2\":" << mid_rel
              << "}\n";
    return 0;
}
