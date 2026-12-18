// Zwaan Native Model Architecture Descriptor & Pre-Load Validator implementation (G3.1).
// Zero llama.cpp dependencies (links against zwaan_native_core + libggml-base only).

#include "zwaan_arch_desc.h"
#include "ggml.h"

#include <cmath>
#include <sstream>

namespace zwaan::native {

const char * arch_kind_name(ArchKind kind) {
    switch (kind) {
        case ArchKind::Qwen2Dense:  return "qwen2_dense";
        case ArchKind::Unsupported: return "unsupported";
    }
    return "unsupported";
}

namespace {

ArchValidationResult fail(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

bool is_valid_ggml_weight_type(int32_t type_id) {
    if (type_id < 0 || type_id >= static_cast<int32_t>(GGML_TYPE_COUNT)) {
        return false;
    }
    const auto t = static_cast<ggml_type>(type_id);
    if (ggml_type_size(t) == 0 || ggml_blck_size(t) <= 0) {
        return false;
    }
    return true;
}

bool is_valid_norm_or_bias_type(int32_t type_id) {
    if (!is_valid_ggml_weight_type(type_id)) { return false; }
    const auto t = static_cast<ggml_type>(type_id);
    // Norms and biases must be dense floating-point (GGML rms_norm/mul/add require non-quantized 1D weights).
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

ArchValidationResult check_tensor_1d(
        const NativeGgufModel &          model,
        const std::string &              name,
        int64_t                          expected_ne0,
        bool                             required,
        bool                             must_be_dense_float,
        bool &                           out_present,
        std::map<std::string, uint32_t> & dtype_counts) {
    out_present = false;
    const TensorDesc * td = model.find_tensor(name);
    if (!td) {
        if (required) {
            return fail("missing required tensor '" + name + "'");
        }
        return {true, {}};
    }
    if (td->n_dims != 1 || td->ne[0] != expected_ne0) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' shape mismatch: expected [" << expected_ne0
            << "] (1D), got n_dims=" << td->n_dims << " [" << td->ne[0] << ", " << td->ne[1] << "]";
        return fail(oss.str());
    }
    if (must_be_dense_float ? !is_valid_norm_or_bias_type(td->quant.type_id)
                            : !is_valid_ggml_weight_type(td->quant.type_id)) {
        return fail("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    out_present = true;
    dtype_counts[td->quant.type_name]++;
    return {true, {}};
}

ArchValidationResult check_tensor_2d(
        const NativeGgufModel &           model,
        const std::string &               name,
        int64_t                           expected_ne0,
        int64_t                           expected_ne1,
        bool                              required,
        bool &                            out_present,
        int32_t &                         out_dtype,
        std::map<std::string, uint32_t> & dtype_counts) {
    out_present = false;
    out_dtype   = -1;
    const TensorDesc * td = model.find_tensor(name);
    if (!td) {
        if (required) {
            return fail("missing required tensor '" + name + "'");
        }
        return {true, {}};
    }
    if (td->n_dims != 2 || td->ne[0] != expected_ne0 || td->ne[1] != expected_ne1) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' shape mismatch: expected [" << expected_ne0
            << ", " << expected_ne1 << "] (2D), got n_dims=" << td->n_dims
            << " [" << td->ne[0] << ", " << td->ne[1] << "]";
        return fail(oss.str());
    }
    if (!is_valid_ggml_weight_type(td->quant.type_id)) {
        return fail("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    const int64_t blck = ggml_blck_size(static_cast<ggml_type>(td->quant.type_id));
    if (blck <= 0 || (expected_ne0 % blck) != 0) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' ne[0]=" << expected_ne0
            << " is not divisible by dtype '" << td->quant.type_name << "' block size " << blck;
        return fail(oss.str());
    }
    out_present = true;
    out_dtype   = td->quant.type_id;
    dtype_counts[td->quant.type_name]++;
    return {true, {}};
}

} // namespace

ArchValidationResult extract_and_validate_arch(
        const NativeGgufModel & model,
        ModelArchDesc &         out_desc) {
    out_desc = ModelArchDesc{};
    const ModelMetadata & meta = model.metadata();

    if (meta.architecture.empty()) {
        return fail("GGUF missing required metadata key 'general.architecture'");
    }
    out_desc.arch_name = meta.architecture;

    // Metadata-based architecture dispatch (G3 supports Qwen2 dense subset only).
    if (meta.architecture != "qwen2") {
        return fail("unsupported native architecture '" + meta.architecture +
                    "' (G3 native runtime supports dense 'qwen2' only)");
    }

    // Reject MoE, recurrent, sparse indexer, per-layer embeddings, or sliding window outside G3 dense scope.
    if (meta.expert_count > 0 || meta.expert_used_count > 0) {
        return fail("qwen2 model declares MoE experts (expert_count=" +
                    std::to_string(meta.expert_count) + "); MoE is outside G3 dense scope");
    }
    if (meta.has_recurrent) {
        return fail("qwen2 model declares recurrent/SSM layers; outside G3 dense scope");
    }
    if (meta.has_sparse_indexer) {
        return fail("qwen2 model declares sparse attention indexer; outside G3 dense scope");
    }
    if (meta.has_per_layer_embd) {
        return fail("qwen2 model declares per-layer embeddings; outside G3 dense scope");
    }
    if (meta.sliding_window > 0) {
        return fail("qwen2 model declares sliding_window=" + std::to_string(meta.sliding_window) +
                    "; sliding-window attention is outside G3 dense scope");
    }
    if (!meta.head_count_kv_per_layer.empty()) {
        for (size_t i = 1; i < meta.head_count_kv_per_layer.size(); ++i) {
            if (meta.head_count_kv_per_layer[i] != meta.head_count_kv_per_layer[0]) {
                return fail("heterogeneous per-layer head_count_kv is unsupported in G3 dense Qwen2");
            }
        }
    }

    // Validate required scalar hyperparameters from GGUF metadata (no hardcoded fallback sizes).
    if (meta.block_count <= 0 || meta.block_count > 512) {
        return fail("invalid or missing qwen2.block_count: " + std::to_string(meta.block_count));
    }
    if (meta.embedding_length <= 0) {
        return fail("invalid or missing qwen2.embedding_length: " + std::to_string(meta.embedding_length));
    }
    if (meta.feed_forward_length <= 0) {
        return fail("invalid or missing qwen2.feed_forward_length: " + std::to_string(meta.feed_forward_length));
    }
    if (meta.head_count <= 0) {
        return fail("invalid or missing qwen2.attention.head_count: " + std::to_string(meta.head_count));
    }
    if (meta.head_count_kv <= 0 || meta.head_count_kv > meta.head_count ||
        (meta.head_count % meta.head_count_kv) != 0) {
        return fail("invalid qwen2 GQA head_count/head_count_kv: " +
                    std::to_string(meta.head_count) + "/" + std::to_string(meta.head_count_kv));
    }
    if (meta.context_length <= 0) {
        return fail("invalid or missing qwen2.context_length: " + std::to_string(meta.context_length));
    }
    if (meta.vocab_size <= 0) {
        return fail("invalid or missing vocabulary size in GGUF metadata");
    }
    if (meta.key_length <= 0 || meta.value_length <= 0 || meta.key_length != meta.value_length) {
        return fail("invalid qwen2 attention head_dim (key_length=" + std::to_string(meta.key_length) +
                    ", value_length=" + std::to_string(meta.value_length) + ")");
    }
    if (meta.head_count * meta.key_length != meta.embedding_length) {
        return fail("qwen2 head_count * head_dim (" + std::to_string(meta.head_count * meta.key_length) +
                    ") != embedding_length (" + std::to_string(meta.embedding_length) + ")");
    }
    if (!(meta.rms_norm_eps > 0.0f) || !std::isfinite(meta.rms_norm_eps)) {
        return fail("invalid or missing qwen2.attention.layer_norm_rms_epsilon");
    }

    const float freq_base = meta.rope_freq_base > 0.0f ? meta.rope_freq_base : 10000.0f;
    const int64_t rope_dim = meta.rope_dim_count > 0 ? meta.rope_dim_count : meta.key_length;
    if (rope_dim != meta.key_length) {
        return fail("partial RoPE (rope_dim=" + std::to_string(rope_dim) +
                    " != head_dim=" + std::to_string(meta.key_length) + ") is unsupported in G3 Qwen2");
    }

    // Check optional linear RoPE scaling if present in GGUF metadata.
    float rope_freq_scale = 1.0f;
    if (auto scale_type = model.kv_string("qwen2.rope.scaling.type")) {
        if (*scale_type == "linear") {
            if (auto factor = model.kv_f64("qwen2.rope.scaling.factor")) {
                if (*factor > 0.0) {
                    rope_freq_scale = static_cast<float>(1.0 / *factor);
                }
            }
        } else if (*scale_type != "none" && !scale_type->empty()) {
            return fail("unsupported qwen2.rope.scaling.type '" + *scale_type + "' in G3");
        }
    }

    out_desc.kind            = ArchKind::Qwen2Dense;
    out_desc.n_layers        = meta.block_count;
    out_desc.n_embd          = meta.embedding_length;
    out_desc.n_ff            = meta.feed_forward_length;
    out_desc.n_head          = meta.head_count;
    out_desc.n_head_kv       = meta.head_count_kv;
    out_desc.head_dim_k      = meta.key_length;
    out_desc.head_dim_v      = meta.value_length;
    out_desc.n_embd_k_gqa    = meta.head_count_kv * meta.key_length;
    out_desc.n_embd_v_gqa    = meta.head_count_kv * meta.value_length;
    out_desc.n_vocab         = meta.vocab_size;
    out_desc.n_ctx_train     = meta.context_length;
    out_desc.rope_mode       = RopeMode::Neox; // Qwen2 uses NeoX half-split RoPE
    out_desc.rope_dim        = rope_dim;
    out_desc.rope_freq_base  = freq_base;
    out_desc.rope_freq_scale = rope_freq_scale;
    out_desc.rms_norm_eps    = meta.rms_norm_eps;
    out_desc.sliding_window  = meta.sliding_window;

    out_desc.bos_token_id    = static_cast<int32_t>(meta.bos_token_id);
    out_desc.eos_token_id    = static_cast<int32_t>(meta.eos_token_id);
    out_desc.pad_token_id    = static_cast<int32_t>(model.kv_i64("tokenizer.ggml.padding_token_id").value_or(-1));
    out_desc.add_bos_token   = model.kv_bool("tokenizer.ggml.add_bos_token").value_or(false);
    out_desc.tokenizer_model = model.kv_string("tokenizer.ggml.model").value_or("");
    out_desc.tokenizer_pre   = model.kv_string("tokenizer.ggml.pre").value_or("");

    // Validate global tensors before any allocation.
    bool present = false;
    int32_t dtype_tmp = -1;
    auto r = check_tensor_2d(model, "token_embd.weight", out_desc.n_embd, out_desc.n_vocab,
                             true, present, out_desc.token_embd_dtype, out_desc.tensor_dtype_counts);
    if (!r) { return r; }

    r = check_tensor_1d(model, "output_norm.weight", out_desc.n_embd, true, true,
                        present, out_desc.tensor_dtype_counts);
    if (!r) { return r; }

    bool has_output_w = false;
    r = check_tensor_2d(model, "output.weight", out_desc.n_embd, out_desc.n_vocab,
                        false, has_output_w, out_desc.output_dtype, out_desc.tensor_dtype_counts);
    if (!r) { return r; }
    if (!has_output_w) {
        out_desc.tie_word_embeddings = true;
        out_desc.output_dtype = out_desc.token_embd_dtype;
    }

    r = check_tensor_1d(model, "output.bias", out_desc.n_vocab, false, true,
                        out_desc.has_output_bias, out_desc.tensor_dtype_counts);
    if (!r) { return r; }

    // Validate every transformer layer's tensors.
    out_desc.layer_biases.resize(static_cast<size_t>(out_desc.n_layers));
    for (int64_t il = 0; il < out_desc.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bf = out_desc.layer_biases[static_cast<size_t>(il)];

        r = check_tensor_1d(model, p + "attn_norm.weight", out_desc.n_embd, true, true,
                            present, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        r = check_tensor_2d(model, p + "attn_q.weight", out_desc.n_embd, out_desc.n_embd,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, p + "attn_q.bias", out_desc.n_embd, false, true,
                            bf.has_q_bias, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        r = check_tensor_2d(model, p + "attn_k.weight", out_desc.n_embd, out_desc.n_embd_k_gqa,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, p + "attn_k.bias", out_desc.n_embd_k_gqa, false, true,
                            bf.has_k_bias, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        r = check_tensor_2d(model, p + "attn_v.weight", out_desc.n_embd, out_desc.n_embd_v_gqa,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, p + "attn_v.bias", out_desc.n_embd_v_gqa, false, true,
                            bf.has_v_bias, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        r = check_tensor_2d(model, p + "attn_output.weight", out_desc.n_embd, out_desc.n_embd,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, p + "attn_output.bias", out_desc.n_embd, false, true,
                            bf.has_o_bias, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        r = check_tensor_1d(model, p + "ffn_norm.weight", out_desc.n_embd, true, true,
                            present, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        r = check_tensor_2d(model, p + "ffn_gate.weight", out_desc.n_embd, out_desc.n_ff,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        r = check_tensor_2d(model, p + "ffn_up.weight", out_desc.n_embd, out_desc.n_ff,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        r = check_tensor_2d(model, p + "ffn_down.weight", out_desc.n_ff, out_desc.n_embd,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        if (bf.has_q_bias || bf.has_k_bias || bf.has_v_bias) {
            out_desc.any_qkv_bias = true;
        }
        if (bf.has_o_bias) {
            out_desc.any_wo_bias = true;
        }
    }

    return {true, {}};
}

} // namespace zwaan::native
