// Zwaan Native C ABI v1: Execution, Logits, Sampling, KV, Telemetry & Tokenizer (G3.9).
// Zero libllama dependency.

#include "zwaan_native_abi_internal.h"
#include "ggml-backend.h"

#include <cstring>
#include <exception>
#include <vector>

using namespace zwaan::native;
using namespace zwaan_native_abi_detail;

extern "C" {

ZWAAN_API zwaan_status_t zwaan_kv_rollback(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id,
        zwaan_pos_t       pos_min,
        zwaan_pos_t       pos_max) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (seq_id != 0 && seq_id != -1) {
            set_last_error("G3 native runtime supports seq_id=0 only");
            return ZWAAN_STATUS_UNSUPPORTED;
        }
        auto r = ctx->runner->kv_rollback(pos_min, pos_max);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_kv_rollback");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_kv_seq_pos_max(
        const zwaan_context_t * ctx,
        zwaan_seq_id_t          seq_id,
        zwaan_pos_t *           out_pos) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_pos) { set_last_error("out_pos is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (seq_id != 0) {
            set_last_error("G3 native runtime supports seq_id=0 only");
            return ZWAAN_STATUS_UNSUPPORTED;
        }
        *out_pos = ctx->runner->kv_pos_max();
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_kv_seq_pos_max");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_eval_prefill(
        zwaan_context_t *     ctx,
        zwaan_seq_id_t        seq_id,
        const zwaan_token_t * tokens,
        size_t                n_tokens,
        zwaan_pos_t           pos_start,
        bool                  compute_last_logits) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (seq_id != 0) {
            set_last_error("G3 native runtime supports seq_id=0 only");
            return ZWAAN_STATUS_UNSUPPORTED;
        }
        auto r = ctx->runner->eval_tokens(tokens, n_tokens, pos_start, compute_last_logits);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_eval_prefill");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_eval_decode(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id,
        zwaan_token_t     token,
        zwaan_pos_t       pos,
        bool              compute_logits) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (seq_id != 0) {
            set_last_error("G3 native runtime supports seq_id=0 only");
            return ZWAAN_STATUS_UNSUPPORTED;
        }
        auto r = ctx->runner->eval_tokens(&token, 1, pos, compute_logits);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_eval_decode");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_eval_batch(
        zwaan_context_t *          ctx,
        const zwaan_batch_view_t * batch) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!batch) { set_last_error("null batch"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (!validate_pod_in(batch, "zwaan_batch_view_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        if (!batch->tokens || !batch->positions || batch->n_tokens == 0) {
            set_last_error("empty batch or null tokens/positions");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < batch->n_tokens; ++i) {
            if (batch->seq_ids && batch->seq_ids[i] != 0) {
                set_last_error("G3 native runtime supports seq_id=0 only");
                return ZWAAN_STATUS_UNSUPPORTED;
            }
            if (i > 0 && batch->positions[i] != batch->positions[i - 1] + 1) {
                set_last_error("G3 native runtime requires contiguous ascending positions within a batch");
                return ZWAAN_STATUS_UNSUPPORTED;
            }
        }
        auto r = ctx->runner->eval_tokens_masked(
            batch->tokens, batch->n_tokens, batch->positions[0], batch->logits_mask);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_eval_batch");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_context_get_logits_view(
        const zwaan_context_t * ctx,
        int32_t                 output_index,
        zwaan_logits_view_t *   out_view) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_view, "zwaan_logits_view_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        if (ctx->runner->is_invalid()) {
            set_last_error("context is invalidated");
            return ZWAAN_STATUS_CONTEXT_INVALID;
        }
        const float * ptr = ctx->runner->logits_data(output_index);
        if (!ptr) {
            set_last_error("no logits computed for requested output_index");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
        std::memset(out_view, 0, sizeof(*out_view));
        out_view->struct_size = sizeof(zwaan_logits_view_t);
        out_view->abi_version = ZWAAN_ENGINE_ABI_VERSION;
        out_view->data        = ptr;
        out_view->vocab_size  = ctx->runner->vocab_size();
        out_view->generation  = ctx->runner->logits_generation();
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_context_get_logits_view");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_sample_next(
        zwaan_context_t *               ctx,
        int32_t                         output_index,
        const zwaan_sampling_params_t * params,
        const zwaan_token_t *           /*recent_tokens*/,
        size_t                          /*n_recent_tokens*/,
        zwaan_token_t *                 out_token) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_token) { set_last_error("out_token is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (!validate_pod_in(params, "zwaan_sampling_params_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        if (ctx->runner->is_invalid()) {
            set_last_error("context is invalidated");
            return ZWAAN_STATUS_CONTEXT_INVALID;
        }
        const zwaan_sampling_params_t eff = params ? *params : zwaan_sampling_default_params();
        // G3.7 contract: deterministic greedy first; NEVER silently ignore unsupported stochastic options!
        const bool is_greedy = (eff.temperature <= 0.0f || eff.top_k == 1);
        if (!is_greedy) {
            set_last_error("stochastic sampling (temperature > 0 with top_k != 1) is unsupported in G3 native runtime; use temperature=0 for greedy");
            return ZWAAN_STATUS_UNSUPPORTED;
        }
        if (eff.repeat_penalty > 1.0f && eff.repeat_last_n > 0) {
            set_last_error("repeat_penalty > 1.0 is unsupported in G3 native greedy sampling");
            return ZWAAN_STATUS_UNSUPPORTED;
        }
        int32_t tok = -1;
        auto r = ctx->runner->sample_greedy(output_index, tok);
        if (!r.ok()) { set_last_error(r.error); return map_exec_status(r.status); }
        *out_token = tok;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_sample_next");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_context_get_telemetry(
        const zwaan_context_t * ctx,
        zwaan_telemetry_t *     out_telemetry) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_telemetry, "zwaan_telemetry_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        const auto s = ctx->runner->stats();
        std::memset(out_telemetry, 0, sizeof(*out_telemetry));
        out_telemetry->struct_size         = sizeof(zwaan_telemetry_t);
        out_telemetry->abi_version         = ZWAAN_ENGINE_ABI_VERSION;
        out_telemetry->eval_prefill_calls  = s.eval_prefill_calls;
        out_telemetry->eval_decode_calls   = s.eval_decode_calls;
        out_telemetry->tokens_prefilled    = s.tokens_prefilled;
        out_telemetry->tokens_decoded      = s.tokens_decoded;
        out_telemetry->last_eval_us        = s.last_compute_us;
        out_telemetry->last_logits_view_us = s.last_logits_d2h_us;
        out_telemetry->last_cancel_us      = s.last_cancel_us;
        out_telemetry->kv_mirror_cells     = 0;
        out_telemetry->kv_total_cells      = static_cast<uint64_t>(ctx->runner->kv_cache().n_ctx());
        out_telemetry->p3_ready            = false;
        out_telemetry->context_invalid     = s.context_invalid;
        if (ctx->model && ctx->model->weights && ctx->model->weights->gpu_device()) {
            size_t vf = 0, vt = 0;
            ggml_backend_dev_memory(ctx->model->weights->gpu_device(), &vf, &vt);
            out_telemetry->vram_free_bytes  = vf;
            out_telemetry->vram_total_bytes = vt;
        }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_context_get_telemetry");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_tokenize(
        const zwaan_model_t * model,
        const char *          text,
        size_t                text_len,
        bool                  add_special,
        bool                  parse_special,
        zwaan_token_t *       out_tokens,
        size_t                max_tokens,
        size_t *              out_n_tokens) {
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_n_tokens) { set_last_error("out_n_tokens is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        const std::string s = (text && text_len > 0) ? std::string(text, text_len) : std::string{};
        const auto ids = model->tokenizer->encode(s, add_special, parse_special);
        *out_n_tokens = ids.size();
        if (!out_tokens || max_tokens < ids.size()) {
            return ids.empty() ? ZWAAN_STATUS_OK : ZWAAN_STATUS_BUFFER_TOO_SMALL;
        }
        if (!ids.empty()) {
            std::memcpy(out_tokens, ids.data(), ids.size() * sizeof(zwaan_token_t));
        }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_tokenize");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_token_to_piece(
        const zwaan_model_t * model,
        zwaan_token_t         token,
        bool                  special,
        char *                out_buf,
        size_t                buf_size,
        size_t *              out_len) {
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_len) { set_last_error("out_len is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        const std::string p = model->tokenizer->token_to_piece(token, special);
        *out_len = p.size();
        if (!out_buf || buf_size < p.size()) {
            return p.empty() ? ZWAAN_STATUS_OK : ZWAAN_STATUS_BUFFER_TOO_SMALL;
        }
        if (!p.empty()) { std::memcpy(out_buf, p.data(), p.size()); }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_token_to_piece");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_detokenize(
        const zwaan_model_t * model,
        const zwaan_token_t * tokens,
        size_t                n_tokens,
        bool                  remove_special,
        bool                  unparse_special,
        char *                out_buf,
        size_t                buf_size,
        size_t *              out_len) {
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_len) { set_last_error("out_len is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        const std::string s = model->tokenizer->decode(tokens, n_tokens, remove_special, unparse_special);
        *out_len = s.size();
        if (!out_buf || buf_size < s.size()) {
            return s.empty() ? ZWAAN_STATUS_OK : ZWAAN_STATUS_BUFFER_TOO_SMALL;
        }
        if (!s.empty()) { std::memcpy(out_buf, s.data(), s.size()); }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_detokenize");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API bool zwaan_token_is_eog(const zwaan_model_t * model, zwaan_token_t token) {
    if (!model || !model->tokenizer) { return false; }
    return model->tokenizer->is_eog(token);
}

ZWAAN_API zwaan_status_t zwaan_apply_chat_template(
        const zwaan_model_t *        model,
        const char *                 tmpl_override,
        const zwaan_chat_message_t * messages,
        size_t                       n_messages,
        bool                         add_assistant,
        char *                       out_buf,
        size_t                       buf_size,
        size_t *                     out_len) {
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_len) { set_last_error("out_len is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (n_messages > 0 && !messages) { set_last_error("messages is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }

        std::vector<ChatMessage> vec;
        vec.reserve(n_messages);
        for (size_t i = 0; i < n_messages; ++i) {
            vec.push_back(ChatMessage{
                messages[i].role ? messages[i].role : "",
                messages[i].content ? messages[i].content : ""
            });
        }
        std::string rendered;
        auto r = model->tokenizer->apply_chat_template(
            vec, add_assistant, tmpl_override ? tmpl_override : "", rendered);
        if (!r.ok) {
            set_last_error(r.error);
            return ZWAAN_STATUS_UNSUPPORTED;
        }
        *out_len = rendered.size();
        if (!out_buf || buf_size < rendered.size()) {
            return rendered.empty() ? ZWAAN_STATUS_OK : ZWAAN_STATUS_BUFFER_TOO_SMALL;
        }
        if (!rendered.empty()) { std::memcpy(out_buf, rendered.data(), rendered.size()); }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_apply_chat_template");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
