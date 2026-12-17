// G3 M1 Standalone Verification: Architecture Descriptor + Weight Materialization.
// Built and linked WITHOUT libllama.so (links ONLY argus_native_runtime + argus_native_core + ggml).

#include "argus_arch_desc.h"
#include "argus_weight_loader.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace argus::native;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg)  \
                      << std::endl;                                                \
        }                                                                          \
    } while (0)

static ggml_backend_dev_t find_gpu_device() {
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return d;
        }
    }
    return nullptr;
}

static size_t query_gpu_free_bytes(ggml_backend_dev_t dev) {
    if (!dev) { return 0; }
    size_t f = 0, tot = 0;
    ggml_backend_dev_memory(dev, &f, &tot);
    return f;
}

static void verify_model_variant(const std::string & path, const std::string & label, ggml_backend_dev_t gpu_dev) {
    std::cout << "\n=== M1 Variant: " << label << " (" << path << ") ===\n";

    // 1. CPU zero-copy mmap load
    WeightMaterializeOptions cpu_opt{};
    cpu_opt.n_gpu_layers = 0;
    cpu_opt.use_mmap     = true;
    std::unique_ptr<NativeWeightModel> cpu_model;
    auto res = NativeWeightModel::load(path, cpu_opt, cpu_model);
    CHECK(res.ok && cpu_model != nullptr, label + ": CPU mmap materialize failed: " + res.error);
    if (!res.ok || !cpu_model) { return; }

    const auto & arch  = cpu_model->arch();
    const auto & stats = cpu_model->stats();
    CHECK(arch.kind == ArchKind::Qwen2Dense, label + ": expected ArchKind::Qwen2Dense");
    CHECK(arch.n_layers == 24 && arch.n_embd == 896 && arch.n_ff == 4864, label + ": arch dims mismatch");
    CHECK(arch.n_head == 14 && arch.n_head_kv == 2 && arch.head_dim_k == 64, label + ": GQA dims mismatch");
    CHECK(arch.rope_mode == RopeMode::Neox && arch.rope_dim == 64, label + ": RoPE mode mismatch");
    CHECK(arch.any_qkv_bias && !arch.any_wo_bias, label + ": QKV/Wo bias flags mismatch");
    CHECK(!arch.tie_word_embeddings, label + ": Qwen2.5-0.5B GGUF has explicit output.weight");
    CHECK(stats.cpu_zero_copy_tensors == 291, label + ": expected 291 CPU zero-copy tensors");
    CHECK(stats.cpu_copied_tensors == 0, label + ": expected 0 host copies in mmap mode");
    CHECK(cpu_model->weight_store().host_weight_bytes() == 0, label + ": host_weight_bytes must be 0 for mmap zero-copy");
    CHECK(cpu_model->weight_store().gpu_weight_bytes() == 0, label + ": gpu_weight_bytes must be 0 for ngl=0");

    // Verify exact pointer equality for every CPU tensor (true zero-copy proof!)
    int ptr_matches = 0;
    auto check_ptr = [&](const std::string & name, ggml_tensor * t) {
        const TensorDesc * td = cpu_model->gguf().find_tensor(name);
        if (td && t && t->data == static_cast<const void *>(cpu_model->gguf().tensor_data(*td))) {
            ++ptr_matches;
        }
    };
    check_ptr("token_embd.weight", cpu_model->tok_embd());
    check_ptr("output_norm.weight", cpu_model->output_norm());
    check_ptr("output.weight", cpu_model->output());
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const auto & lw = cpu_model->layers()[static_cast<size_t>(il)];
        check_ptr(p + "attn_norm.weight", lw.attn_norm);
        check_ptr(p + "attn_q.weight", lw.wq);
        check_ptr(p + "attn_q.bias", lw.bq);
        check_ptr(p + "attn_k.weight", lw.wk);
        check_ptr(p + "attn_k.bias", lw.bk);
        check_ptr(p + "attn_v.weight", lw.wv);
        check_ptr(p + "attn_v.bias", lw.bv);
        check_ptr(p + "attn_output.weight", lw.wo);
        check_ptr(p + "ffn_norm.weight", lw.ffn_norm);
        check_ptr(p + "ffn_gate.weight", lw.ffn_gate);
        check_ptr(p + "ffn_up.weight", lw.ffn_up);
        check_ptr(p + "ffn_down.weight", lw.ffn_down);
    }
    CHECK(ptr_matches == 291, label + ": expected 291/291 exact zero-copy mmap pointers, got " + std::to_string(ptr_matches));

    // Verify mixed quantization preserved (never upcasted to F16)
    if (label == "q4_k_m") {
        CHECK(arch.tensor_dtype_counts.size() >= 4, "q4_k_m must preserve mixed dtypes (Q5_0/Q6_K/Q4_K/Q8_0/F32)");
        CHECK(cpu_model->tok_embd()->type == GGML_TYPE_Q5_0, "q4_k_m tok_embd must stay Q5_0");
        CHECK(cpu_model->output()->type == GGML_TYPE_Q8_0, "q4_k_m output must stay Q8_0");
        CHECK(cpu_model->layers()[0].ffn_down->type == GGML_TYPE_Q6_K, "q4_k_m blk.0.ffn_down must stay Q6_K");
        CHECK(cpu_model->layers()[0].ffn_gate->type == GGML_TYPE_Q5_0, "q4_k_m blk.0.ffn_gate must stay Q5_0");
    } else if (label == "q4_0") {
        CHECK(cpu_model->tok_embd()->type == GGML_TYPE_Q4_0, "q4_0 tok_embd must stay Q4_0");
        CHECK(cpu_model->output()->type == GGML_TYPE_Q8_0, "q4_0 output must stay Q8_0");
    } else if (label == "f16") {
        CHECK(cpu_model->tok_embd()->type == GGML_TYPE_F16, "f16 tok_embd must stay F16");
    }

    std::cout << "  CPU zero-copy: " << stats.cpu_zero_copy_tensors << " tensors, "
              << (stats.cpu_zero_copy_bytes / (1024.0 * 1024.0)) << " MiB, "
              << stats.materialize_ms << " ms, dtypes=" << arch.tensor_dtype_counts.size() << "\n";
    cpu_model.reset();

    if (!gpu_dev) {
        std::cout << "  [SKIP] No GPU device found for GPU materialization checks.\n";
        return;
    }

    // 2. GPU admission failure rollback check (tight 8 MiB budget must reject cleanly with 0 VRAM leak)
    const size_t free_before_reject = query_gpu_free_bytes(gpu_dev);
    {
        WeightMaterializeOptions tight{};
        tight.n_gpu_layers      = 99;
        tight.gpu_device        = gpu_dev;
        tight.vram_budget_bytes = 8ULL << 20;
        std::unique_ptr<NativeWeightModel> bad;
        auto r = NativeWeightModel::load(path, tight, bad);
        CHECK(!r.ok && bad == nullptr, label + ": tight VRAM budget should reject cleanly");
    }
    const size_t free_after_reject = query_gpu_free_bytes(gpu_dev);
    const int64_t reject_delta_mib =
        static_cast<int64_t>(free_before_reject - free_after_reject) / (1024 * 1024);
    CHECK(std::abs(reject_delta_mib) <= 4, label + ": VRAM leaked on rejected admission");

    // 3. Full GPU offload (ngl=99: 24 layers + output_norm + output on GPU; tok_embd zero-copy on CPU)
    const size_t free_before = query_gpu_free_bytes(gpu_dev);
    {
        WeightMaterializeOptions gpu_opt{};
        gpu_opt.n_gpu_layers      = 99;
        gpu_opt.gpu_device        = gpu_dev;
        gpu_opt.use_mmap          = true;
        gpu_opt.reclaim_offloaded = true;
        std::unique_ptr<NativeWeightModel> gm;
        auto gr = NativeWeightModel::load(path, gpu_opt, gm);
        CHECK(gr.ok && gm != nullptr, label + ": GPU materialize failed: " + gr.error);
        if (gr.ok && gm) {
            const auto & gs = gm->stats();
            CHECK(gs.offloaded_layers == 24, label + ": expected 24 offloaded layers");
            CHECK(gs.output_on_gpu && !gs.tok_embd_on_gpu, label + ": expected output on GPU, untied tok_embd on CPU");
            CHECK(gs.gpu_tensors == 290 && gs.cpu_zero_copy_tensors == 1, label + ": expected 290 GPU + 1 CPU tensor");
            CHECK(gs.gpu_transfer_bytes > 0 && gs.gpu_alloc_bytes >= gs.gpu_transfer_bytes,
                  label + ": invalid GPU transfer/alloc bytes");

            // Bit-exact GPU readback spot check against mmap bytes (blk.0.wq, blk.23.ffn_down, output.weight)
            for (auto [tname, tptr] : std::vector<std::pair<std::string, ggml_tensor *>>{
                    {"blk.0.attn_q.weight", gm->layers()[0].wq},
                    {"blk.23.ffn_down.weight", gm->layers()[23].ffn_down},
                    {"output.weight", gm->output()}}) {
                const TensorDesc * td = gm->gguf().find_tensor(tname);
                const size_t check_len = std::min<size_t>(td->nbytes, 65536);
                std::vector<uint8_t> gpu_rb(check_len);
                ggml_backend_tensor_get(tptr, gpu_rb.data(), 0, check_len);
                const uint8_t * mmap_p = gm->gguf().tensor_data(*td);
                CHECK(std::memcmp(gpu_rb.data(), mmap_p, check_len) == 0,
                      label + ": GPU readback mismatch on " + tname);
            }

            std::cout << "  GPU ngl=99: " << gs.gpu_tensors << " GPU tensors ("
                      << (gs.gpu_alloc_bytes / (1024.0 * 1024.0)) << " MiB alloc, "
                      << (gs.gpu_transfer_bytes / (1024.0 * 1024.0)) << " MiB H2D, "
                      << (gs.host_reclaimed_bytes / (1024.0 * 1024.0)) << " MiB reclaimed), "
                      << gs.materialize_ms << " ms\n";
        }
    }
    const size_t free_after = query_gpu_free_bytes(gpu_dev);
    const int64_t leak_mib = static_cast<int64_t>(free_before - free_after) / (1024 * 1024);
    CHECK(std::abs(leak_mib) <= 8, label + ": VRAM leak after GPU model destroy: " + std::to_string(leak_mib) + " MiB");
}

int main() {
    ggml_backend_dev_t gpu_dev = find_gpu_device();
    if (gpu_dev) {
        std::cout << "Detected GPU device: " << ggml_backend_dev_name(gpu_dev)
                  << " (" << ggml_backend_dev_description(gpu_dev) << ")\n";
    }

    const std::string base = "scratch/models/qwen2.5-0.5b/";
    verify_model_variant(base + "qwen2.5-0.5b-instruct-fp16.gguf",   "f16",    gpu_dev);
    verify_model_variant(base + "qwen2.5-0.5b-instruct-q4_0.gguf",   "q4_0",   gpu_dev);
    verify_model_variant(base + "qwen2.5-0.5b-instruct-q4_k_m.gguf", "q4_k_m", gpu_dev);

    // Unsupported architecture rejection checks (Gemma-4 / Qwen4 MoE if present locally)
    for (const std::string & other : {
            std::string("scratch/models/gemma-4-E4B-it-Q4_K_M.gguf"),
            std::string("scratch/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")}) {
        if (fs::exists(other)) {
            WeightMaterializeOptions opt{};
            std::unique_ptr<NativeWeightModel> m;
            auto r = NativeWeightModel::load(other, opt, m);
            CHECK(!r.ok && m == nullptr, "Expected unsupported arch rejection for " + other);
            std::cout << "  Rejected unsupported arch cleanly: " << r.error << "\n";
        }
    }

    // Synthetic tied-embedding & shape-mismatch validation (libggml-base only, zero libllama)
    {
        auto build_tiny_qwen2 = [](const std::string & out_path, bool omit_output, bool bad_wq_shape) {
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "qwen2");
            gguf_set_val_u32(g, "qwen2.block_count", 1);
            gguf_set_val_u32(g, "qwen2.context_length", 128);
            gguf_set_val_u32(g, "qwen2.embedding_length", 64);
            gguf_set_val_u32(g, "qwen2.feed_forward_length", 128);
            gguf_set_val_u32(g, "qwen2.attention.head_count", 2);
            gguf_set_val_u32(g, "qwen2.attention.head_count_kv", 1);
            gguf_set_val_u32(g, "qwen2.vocab_size", 32);
            gguf_set_val_f32(g, "qwen2.rope.freq_base", 10000.0f);
            gguf_set_val_f32(g, "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);

            ggml_init_params gp{64ULL * 1024 * 1024, nullptr, false};
            ggml_context * ctx = ggml_init(gp);
            auto add1d = [&](const char * nm, int64_t n0) {
                ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
                ggml_set_name(t, nm);
                std::memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(g, t);
            };
            auto add2d = [&](const char * nm, int64_t n0, int64_t n1) {
                ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n0, n1);
                ggml_set_name(t, nm);
                std::memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(g, t);
            };
            add2d("token_embd.weight", 64, 32);
            add1d("output_norm.weight", 64);
            if (!omit_output) { add2d("output.weight", 64, 32); }
            add1d("blk.0.attn_norm.weight", 64);
            add2d("blk.0.attn_q.weight", 64, bad_wq_shape ? 32 : 64);
            add2d("blk.0.attn_k.weight", 64, 32);
            add2d("blk.0.attn_v.weight", 64, 32);
            add2d("blk.0.attn_output.weight", 64, 64);
            add1d("blk.0.ffn_norm.weight", 64);
            add2d("blk.0.ffn_gate.weight", 64, 128);
            add2d("blk.0.ffn_up.weight", 64, 128);
            add2d("blk.0.ffn_down.weight", 128, 64);
            gguf_write_to_file(g, out_path.c_str(), false);
            gguf_free(g);
            ggml_free(ctx);
        };

        const std::string tied_path = "/tmp/argus_g3_tiny_tied.gguf";
        const std::string bad_path  = "/tmp/argus_g3_tiny_badshape.gguf";
        build_tiny_qwen2(tied_path, true, false);
        build_tiny_qwen2(bad_path,  false, true);

        WeightMaterializeOptions opt{};
        std::unique_ptr<NativeWeightModel> tm;
        auto tr = NativeWeightModel::load(tied_path, opt, tm);
        CHECK(tr.ok && tm != nullptr, "Synthetic tied-embedding Qwen2 failed: " + tr.error);
        if (tr.ok && tm) {
            CHECK(tm->arch().tie_word_embeddings, "Synthetic tied model must set tie_word_embeddings=true");
            CHECK(tm->output() == tm->tok_embd(), "Tied output tensor must alias tok_embd directly (zero copy)");
            CHECK(tm->stats().tied_output_weight, "Stats must report tied_output_weight=true");
            CHECK(!tm->arch().any_qkv_bias, "Optional QKV biases must be false when absent");
        }

        std::unique_ptr<NativeWeightModel> bm;
        auto br = NativeWeightModel::load(bad_path, opt, bm);
        CHECK(!br.ok && bm == nullptr, "Corrupted blk.0.attn_q.weight shape must be rejected");
        std::cout << "  Rejected bad tensor shape cleanly: " << br.error << "\n";

        std::remove(tied_path.c_str());
        std::remove(bad_path.c_str());
    }

    std::cout << "\nM1 SUMMARY: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
