#pragma once
// Zwaan Native Model Architecture Descriptor & Pre-Load Validator (G3.1).
//
// Zero llama.cpp dependencies (operates solely on NativeGgufModel + GGML type metadata).
// Extracts architectural parameters strictly from GGUF KV metadata and validates every
// required tensor's presence, shape, and dtype before any weight buffer allocation occurs.
// Never hardcodes model sizes or dispatches on filenames / marketing names.

#include "zwaan_gguf_loader.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace zwaan::native {

enum class ArchKind : uint8_t {
    Unsupported = 0,
    Qwen2Dense  = 1,
};

const char * arch_kind_name(ArchKind kind);

// GGML RoPE type constants (kept backend-independent; matches GGML_ROPE_TYPE_*).
enum class RopeMode : int32_t {
    Normal = 0,
    Neox   = 2,
};

struct LayerBiasFlags {
    bool has_q_bias = false;
    bool has_k_bias = false;
    bool has_v_bias = false;
    bool has_o_bias = false;
};

struct ModelArchDesc {
    ArchKind    kind                  = ArchKind::Unsupported;
    std::string arch_name;            // e.g. "qwen2"

    // Dimensions extracted strictly from GGUF metadata
    int64_t     n_layers              = 0;
    int64_t     n_embd                = 0;
    int64_t     n_ff                  = 0;
    int64_t     n_head                = 0;
    int64_t     n_head_kv             = 0;
    int64_t     head_dim_k            = 0;
    int64_t     head_dim_v            = 0;
    int64_t     n_embd_k_gqa          = 0; // n_head_kv * head_dim_k
    int64_t     n_embd_v_gqa          = 0; // n_head_kv * head_dim_v
    int64_t     n_vocab               = 0;
    int64_t     n_ctx_train           = 0;

    // RoPE & normalization hyperparameters
    RopeMode    rope_mode             = RopeMode::Normal;
    int64_t     rope_dim              = 0;
    float       rope_freq_base        = 10000.0f;
    float       rope_freq_scale       = 1.0f;
    float       rms_norm_eps          = 1e-6f;
    int64_t     sliding_window        = 0;

    // Structural flags inferred from GGUF tensor table (never hardcoded)
    bool        tie_word_embeddings   = false;
    bool        has_output_bias       = false;
    bool        any_qkv_bias          = false;
    bool        any_wo_bias           = false;
    std::vector<LayerBiasFlags> layer_biases;

    // Tokenizer metadata summary (for info/validation)
    int32_t     bos_token_id          = -1;
    int32_t     eos_token_id          = -1;
    int32_t     pad_token_id          = -1;
    bool        add_bos_token         = false;
    std::string tokenizer_model;      // e.g. "gpt2"
    std::string tokenizer_pre;        // e.g. "qwen2"

    // Observed tensor dtype histogram across validated model tensors
    std::map<std::string, uint32_t> tensor_dtype_counts;
    int32_t     token_embd_dtype      = -1;
    int32_t     output_dtype          = -1;
};

struct ArchValidationResult {
    bool        ok = false;
    std::string error;

    explicit operator bool() const { return ok; }
};

// Inspect `model` metadata and validate every required tensor shape & dtype for a
// supported native architecture (G3: Qwen2 dense subset).
// Returns ok=false with a clear diagnostic on unsupported architecture, missing metadata,
// MoE/recurrent/sliding-window features outside G3 scope, or shape/dtype mismatch.
ArchValidationResult extract_and_validate_arch(
    const NativeGgufModel & model,
    ModelArchDesc &         out_desc);

} // namespace zwaan::native
