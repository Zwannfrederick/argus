// Private reference engine adapter: coarse-grained execution (prefill/decode/batch),
// zero-copy borrowed logits view, native sampling, telemetry, and temporary G1
// libllama-backed tokenizer / chat-template helpers.
#define ZWAAN_ENGINE_BUILD 1
#include "llama_ref_internal.h"

#include <cmath>
#include <stdexcept>

namespace {

using namespace zwaan_ref;

zwaan_status_t translate_process_rc(zwaan_context * ctx, int32_t rc, uint64_t t0_us) {
    if (rc == 0) {
        return ZWAAN_STATUS_OK;
    }
    if (rc == 2) {
        if (ctx->enable_timing) {
            ctx->last_cancel_us = now_us() - t0_us;
        }
        return fail(ZWAAN_STATUS_CANCELLED, "execution cancelled and state rolled back");
    }
    if (rc == -3 || is_ctx_invalid(ctx)) {
        ctx->invalidated_local = true;
        return fail(ZWAAN_STATUS_CONTEXT_INVALID, "context invalidated after unrecoverable rollback; recreate context");
    }
    if (rc == -2) {
        return fail(ZWAAN_STATUS_ADMISSION_REJECTED, "pre-execution VRAM/RAM admission rejected batch before state mutation");
    }
    if (rc == 1) {
        return fail(ZWAAN_STATUS_OUT_OF_MEMORY, "KV cache full: could not allocate cells for batch");
    }
    return fail(ZWAAN_STATUS_INTERNAL_ERROR, "backend decode failed with code " + std::to_string(rc));
}

} // namespace

extern "C" {

/* ---------- Coarse-Grained Execution & Logits ---------- */

ZWAAN_API zwaan_status_t zwaan_eval_prefill(
        zwaan_context_t *     ctx,
        zwaan_seq_id_t        seq_id,
        const zwaan_token_t * tokens,
        size_t                n_tokens,
        zwaan_pos_t           pos_start,
        bool                  compute_last_logits) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx || !ctx->reusable_batch) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        if (is_ctx_invalid(ctx)) {
            return fail(ZWAAN_STATUS_CONTEXT_INVALID, "context is invalid; recreate before calling zwaan_eval_prefill");
        }
        if (n_tokens == 0) {
            return ZWAAN_STATUS_OK;
        }
        if (!tokens) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "tokens is NULL while n_tokens > 0");
        }
        if (ctx->cancel_flag.load(std::memory_order_acquire)) {
            return fail(ZWAAN_STATUS_CANCELLED, "cancelled before prefill start");
        }

        ContextThreadScope thread_scope(ctx);
        const uint64_t t0 = ctx->enable_timing ? now_us() : 0;
        llama_set_argus_exec_phase(ctx->lctx, 1 /* ARGUS_PHASE_PREFILL */);
        llama_batch_ext_clear(ctx->reusable_batch);
        for (size_t i = 0; i < n_tokens; ++i) {
            const int32_t idx = llama_batch_ext_add_token(ctx->reusable_batch, seq_id, tokens[i]);
            if (idx < 0) {
                return fail(ZWAAN_STATUS_OUT_OF_MEMORY, "batch buffer exceeded n_batch during prefill");
            }
            llama_pos pos = pos_start + static_cast<llama_pos>(i);
            llama_batch_ext_set_pos(ctx->reusable_batch, idx, &pos);
            if (compute_last_logits && i + 1 == n_tokens) {
                llama_batch_ext_set_output_logits(ctx->reusable_batch, idx, true);
            }
        }
        const int32_t rc = llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, ctx->reusable_batch);
        ++ctx->generation;
        if (rc == 0) {
            ++ctx->eval_prefill_calls;
            ctx->tokens_prefilled += n_tokens;
            if (ctx->enable_timing) { ctx->last_eval_us = now_us() - t0; }
        }
        return translate_process_rc(ctx, rc, t0);
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_eval_prefill");
    }
}

ZWAAN_API zwaan_status_t zwaan_eval_decode(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id,
        zwaan_token_t     token,
        zwaan_pos_t       pos,
        bool              compute_logits) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx || !ctx->reusable_batch) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        if (is_ctx_invalid(ctx)) {
            return fail(ZWAAN_STATUS_CONTEXT_INVALID, "context is invalid; recreate before calling zwaan_eval_decode");
        }
        if (ctx->cancel_flag.load(std::memory_order_acquire)) {
            return fail(ZWAAN_STATUS_CANCELLED, "cancelled before decode step");
        }

        ContextThreadScope thread_scope(ctx);
        const uint64_t t0 = ctx->enable_timing ? now_us() : 0;
        // Zero-allocation single-token hot path: reuses pre-allocated llama_batch_ext.
        llama_set_argus_exec_phase(ctx->lctx, 2 /* ARGUS_PHASE_DECODE */);
        llama_batch_ext_clear(ctx->reusable_batch);
        const int32_t idx = llama_batch_ext_add_token(ctx->reusable_batch, seq_id, token);
        if (idx < 0) {
            return fail(ZWAAN_STATUS_INTERNAL_ERROR, "failed to add decode token to reusable batch");
        }
        llama_pos lpos = pos;
        llama_batch_ext_set_pos(ctx->reusable_batch, idx, &lpos);
        if (compute_logits) {
            llama_batch_ext_set_output_logits(ctx->reusable_batch, idx, true);
        }
        const int32_t rc = llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, ctx->reusable_batch);
        ++ctx->generation;
        if (rc == 0) {
            ++ctx->eval_decode_calls;
            ctx->tokens_decoded += 1;
            if (ctx->enable_timing) { ctx->last_eval_us = now_us() - t0; }
        }
        return translate_process_rc(ctx, rc, t0);
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_eval_decode");
    }
}

ZWAAN_API zwaan_status_t zwaan_eval_batch(
        zwaan_context_t *          ctx,
        const zwaan_batch_view_t * batch) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx || !ctx->reusable_batch) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        if (!check_abi_struct(batch, sizeof(zwaan_batch_view_t), "zwaan_batch_view_t")) {
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        if (is_ctx_invalid(ctx)) {
            return fail(ZWAAN_STATUS_CONTEXT_INVALID, "context is invalid");
        }
        if (batch->n_tokens == 0) {
            return ZWAAN_STATUS_OK;
        }
        if (!batch->tokens || !batch->positions) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "batch tokens or positions is NULL");
        }
        if (ctx->cancel_flag.load(std::memory_order_acquire)) {
            return fail(ZWAAN_STATUS_CANCELLED, "cancelled before batch eval");
        }

        ContextThreadScope thread_scope(ctx);
        const uint64_t t0 = ctx->enable_timing ? now_us() : 0;
        llama_set_argus_exec_phase(ctx->lctx, batch->n_tokens == 1 ? 2 : 1);
        llama_batch_ext_clear(ctx->reusable_batch);
        for (size_t i = 0; i < batch->n_tokens; ++i) {
            const llama_seq_id sid = batch->seq_ids ? batch->seq_ids[i] : 0;
            const int32_t idx = llama_batch_ext_add_token(ctx->reusable_batch, sid, batch->tokens[i]);
            if (idx < 0) {
                return fail(ZWAAN_STATUS_OUT_OF_MEMORY, "batch exceeded context n_batch");
            }
            llama_pos lpos = batch->positions[i];
            llama_batch_ext_set_pos(ctx->reusable_batch, idx, &lpos);
            const bool want_logits = batch->logits_mask ? (batch->logits_mask[i] != 0) : (i + 1 == batch->n_tokens);
            if (want_logits) {
                llama_batch_ext_set_output_logits(ctx->reusable_batch, idx, true);
            }
        }
        const int32_t rc = llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, ctx->reusable_batch);
        ++ctx->generation;
        if (rc == 0) {
            if (batch->n_tokens == 1) {
                ++ctx->eval_decode_calls;
                ctx->tokens_decoded += 1;
            } else {
                ++ctx->eval_prefill_calls;
                ctx->tokens_prefilled += batch->n_tokens;
            }
            if (ctx->enable_timing) { ctx->last_eval_us = now_us() - t0; }
        }
        return translate_process_rc(ctx, rc, t0);
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_eval_batch");
    }
}

ZWAAN_API zwaan_status_t zwaan_context_get_logits_view(
        const zwaan_context_t * ctx,
        int32_t                 output_index,
        zwaan_logits_view_t *   out_view) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx || !ctx->model) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        if (!check_abi_struct(out_view, sizeof(zwaan_logits_view_t), "zwaan_logits_view_t")) {
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        if (is_ctx_invalid(ctx)) {
            return fail(ZWAAN_STATUS_CONTEXT_INVALID, "cannot borrow logits from an invalidated context");
        }
        const uint64_t t0 = ctx->enable_timing ? now_us() : 0;
        const float * ptr = llama_get_logits_ith(ctx->lctx, output_index);
        if (!ptr) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "no logits available for output_index");
        }
        out_view->data       = ptr;
        out_view->vocab_size = ctx->model->vocab_size;
        out_view->generation = ctx->generation;
        if (ctx->enable_timing) {
            const_cast<zwaan_context_t *>(ctx)->last_logits_view_us = now_us() - t0;
        }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_context_get_logits_view");
    }
}

ZWAAN_API zwaan_status_t zwaan_sample_next(
        zwaan_context_t *               ctx,
        int32_t                         output_index,
        const zwaan_sampling_params_t * params,
        const zwaan_token_t *           recent_tokens,
        size_t                          n_recent_tokens,
        zwaan_token_t *                 out_token) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx || !ctx->model) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        if (!out_token) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "out_token is NULL");
        }
        if (is_ctx_invalid(ctx)) {
            return fail(ZWAAN_STATUS_CONTEXT_INVALID, "cannot sample from an invalidated context");
        }
        zwaan_sampling_params_t eff = zwaan_sampling_default_params();
        if (params) {
            if (!check_abi_struct(params, sizeof(zwaan_sampling_params_t), "zwaan_sampling_params_t")) {
                return ZWAAN_STATUS_ABI_MISMATCH;
            }
            eff = *params;
        }
        const float * logits = llama_get_logits_ith(ctx->lctx, output_index);
        const int32_t n_vocab = ctx->model->vocab_size;
        if (!logits || n_vocab <= 0) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "no logits available to sample");
        }

        const bool has_rep = (eff.repeat_penalty > 1.0f) && recent_tokens && n_recent_tokens > 0 && eff.repeat_last_n > 0;
        const bool is_greedy = (eff.temperature <= 0.0f) || (eff.top_k == 1);

        if (is_greedy && !has_rep) {
            int32_t best_id = 0;
            float best_val = logits[0];
            for (int32_t i = 1; i < n_vocab; ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id  = i;
                }
            }
            *out_token = best_id;
            return ZWAAN_STATUS_OK;
        }

        ctx->sample_scratch.resize(static_cast<size_t>(n_vocab));
        for (int32_t i = 0; i < n_vocab; ++i) {
            ctx->sample_scratch[static_cast<size_t>(i)] = {logits[i], i};
        }
        if (has_rep) {
            const size_t window = std::min(n_recent_tokens, static_cast<size_t>(eff.repeat_last_n));
            const size_t start  = n_recent_tokens - window;
            for (size_t j = start; j < n_recent_tokens; ++j) {
                const int32_t tok = recent_tokens[j];
                if (tok >= 0 && tok < n_vocab) {
                    float & v = ctx->sample_scratch[static_cast<size_t>(tok)].first;
                    v = (v > 0.0f) ? (v / eff.repeat_penalty) : (v * eff.repeat_penalty);
                }
            }
        }
        if (is_greedy) {
            auto it = std::max_element(ctx->sample_scratch.begin(), ctx->sample_scratch.end(),
                [](const auto & a, const auto & b) { return a.first < b.first; });
            *out_token = it->second;
            return ZWAAN_STATUS_OK;
        }

        size_t k = static_cast<size_t>(n_vocab);
        if (eff.top_k > 0 && static_cast<size_t>(eff.top_k) < k) {
            k = static_cast<size_t>(eff.top_k);
            std::partial_sort(ctx->sample_scratch.begin(), ctx->sample_scratch.begin() + static_cast<ptrdiff_t>(k),
                ctx->sample_scratch.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        } else {
            std::sort(ctx->sample_scratch.begin(), ctx->sample_scratch.end(),
                [](const auto & a, const auto & b) { return a.first > b.first; });
        }

        const float inv_t = 1.0f / eff.temperature;
        const float max_l = ctx->sample_scratch[0].first;
        double sum = 0.0;
        for (size_t i = 0; i < k; ++i) {
            const double p = std::exp(static_cast<double>((ctx->sample_scratch[i].first - max_l) * inv_t));
            ctx->sample_scratch[i].first = static_cast<float>(p);
            sum += p;
        }
        if (sum <= 0.0) {
            *out_token = ctx->sample_scratch[0].second;
            return ZWAAN_STATUS_OK;
        }
        const float p_max = static_cast<float>(ctx->sample_scratch[0].first / sum);
        size_t keep = k;
        if (eff.min_p > 0.0f && eff.min_p < 1.0f) {
            const float thresh = p_max * eff.min_p;
            keep = 1;
            while (keep < k && (ctx->sample_scratch[keep].first / static_cast<float>(sum)) >= thresh) {
                ++keep;
            }
        }
        if (eff.top_p > 0.0f && eff.top_p < 1.0f) {
            double cum = 0.0;
            size_t top_p_keep = 0;
            for (size_t i = 0; i < keep; ++i) {
                cum += static_cast<double>(ctx->sample_scratch[i].first) / sum;
                ++top_p_keep;
                if (cum >= static_cast<double>(eff.top_p)) { break; }
            }
            keep = std::max<size_t>(1, top_p_keep);
        }

        double keep_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) { keep_sum += ctx->sample_scratch[i].first; }
        if (!ctx->rng_seeded || ctx->last_seed != eff.seed) {
            ctx->rng.seed(eff.seed);
            ctx->last_seed = eff.seed;
            ctx->rng_seeded = true;
        }
        std::uniform_real_distribution<double> dist(0.0, keep_sum);
        double r = dist(ctx->rng);
        for (size_t i = 0; i < keep; ++i) {
            r -= ctx->sample_scratch[i].first;
            if (r <= 0.0) {
                *out_token = ctx->sample_scratch[i].second;
                return ZWAAN_STATUS_OK;
            }
        }
        *out_token = ctx->sample_scratch[keep - 1].second;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_sample_next");
    }
}

ZWAAN_API zwaan_status_t zwaan_sample_next_ex(
        zwaan_context_t *                  ctx,
        int32_t                            output_index,
        const zwaan_sampling_ex_params_t * params,
        const zwaan_token_t *              recent_tokens,
        size_t                             n_recent_tokens,
        zwaan_token_t *                    out_token) {
    if (params && !check_abi_struct(params, sizeof(zwaan_sampling_ex_params_t), "zwaan_sampling_ex_params_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    if (params && (params->frequency_penalty != 0.0f || params->presence_penalty != 0.0f)) {
        return fail(ZWAAN_STATUS_UNSUPPORTED, "frequency/presence penalties require zwaan_native_engine");
    }
    const zwaan_status_t st = zwaan_sample_next(
        ctx, output_index, params ? &params->base : nullptr, recent_tokens, n_recent_tokens, out_token);
    if (st == ZWAAN_STATUS_OK && params && params->out_stopped && out_token) {
        bool stopped = ctx && ctx->model && zwaan_token_is_eog(ctx->model, *out_token);
        if (!stopped && params->stop_tokens && params->n_stop_tokens > 0) {
            for (size_t i = 0; i < params->n_stop_tokens; ++i) {
                if (params->stop_tokens[i] == *out_token) { stopped = true; break; }
            }
        }
        *params->out_stopped = stopped;
    }
    return st;
}

ZWAAN_API zwaan_status_t zwaan_seq_create(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    /*requested_seq_id*/,
        zwaan_seq_id_t *  out_seq_id) {
    if (!valid_context(ctx)) { return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle"); }
    if (!out_seq_id) { return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "out_seq_id is NULL"); }
    return fail(ZWAAN_STATUS_UNSUPPORTED, "zwaan_seq_create requires zwaan_native_engine");
}

ZWAAN_API zwaan_status_t zwaan_seq_destroy(zwaan_context_t * ctx, zwaan_seq_id_t /*seq_id*/) {
    if (!valid_context(ctx)) { return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle"); }
    return fail(ZWAAN_STATUS_UNSUPPORTED, "zwaan_seq_destroy requires zwaan_native_engine");
}

ZWAAN_API zwaan_status_t zwaan_seq_reset(zwaan_context_t * ctx, zwaan_seq_id_t /*seq_id*/) {
    if (!valid_context(ctx)) { return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle"); }
    return fail(ZWAAN_STATUS_UNSUPPORTED, "zwaan_seq_reset requires zwaan_native_engine");
}

ZWAAN_API zwaan_status_t zwaan_seq_set_seed(zwaan_context_t * ctx, zwaan_seq_id_t /*seq_id*/, uint32_t /*seed*/) {
    if (!valid_context(ctx)) { return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle"); }
    return fail(ZWAAN_STATUS_UNSUPPORTED, "zwaan_seq_set_seed requires zwaan_native_engine");
}

ZWAAN_API zwaan_status_t zwaan_context_get_telemetry(
        const zwaan_context_t * ctx,
        zwaan_telemetry_t *     out_telemetry) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        if (!check_abi_struct(out_telemetry, sizeof(zwaan_telemetry_t), "zwaan_telemetry_t")) {
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        ContextThreadScope thread_scope(ctx);
        uint64_t kv_mirror = 0, kv_total = 0, p3_calls = 0, p3_arena = 0;
        int32_t p3_bufs = 0;
        bool p3_ready = false;
        llama_argus_get_telemetry_raw(&kv_mirror, &kv_total, &p3_calls, &p3_arena, &p3_bufs, &p3_ready);
        out_telemetry->eval_prefill_calls  = ctx->eval_prefill_calls;
        out_telemetry->eval_decode_calls   = ctx->eval_decode_calls;
        out_telemetry->tokens_prefilled    = ctx->tokens_prefilled;
        out_telemetry->tokens_decoded      = ctx->tokens_decoded;
        out_telemetry->last_eval_us        = ctx->last_eval_us;
        out_telemetry->last_logits_view_us = ctx->last_logits_view_us;
        out_telemetry->last_cancel_us      = ctx->last_cancel_us;
        out_telemetry->kv_mirror_cells     = kv_mirror;
        out_telemetry->kv_total_cells      = kv_total;
        out_telemetry->p3_calls            = p3_calls;
        out_telemetry->p3_arena_bytes      = p3_arena;
        out_telemetry->p3_buffers_active   = p3_bufs;
        out_telemetry->p3_ready            = p3_ready;
        out_telemetry->context_invalid     = is_ctx_invalid(ctx);
        size_t free_v = 0, total_v = 0;
        if (ctx->primary_gpu) {
            ggml_backend_dev_memory(ctx->primary_gpu, &free_v, &total_v);
        }
        out_telemetry->vram_free_bytes  = free_v;
        out_telemetry->vram_total_bytes = total_v;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_context_get_telemetry");
    }
}

/* ---------- Tokenizer & Chat Template (Temporary libllama Backing in G1) ---------- */

ZWAAN_API zwaan_status_t zwaan_tokenize(
        const zwaan_model_t * model,
        const char *          text,
        size_t                text_len,
        bool                  add_special,
        bool                  parse_special,
        zwaan_token_t *       out_tokens,
        size_t                max_tokens,
        size_t *              out_n_tokens) {
    try {
        clear_err();
        if (!valid_model(model) || !model->vocab) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_model_t handle");
        }
        if (!out_n_tokens || (!text && text_len > 0)) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "invalid tokenize buffer arguments");
        }
        const int32_t rc = llama_tokenize(
            model->vocab, text ? text : "", static_cast<int32_t>(text_len),
            out_tokens, static_cast<int32_t>(max_tokens), add_special, parse_special);
        if (rc < 0) {
            *out_n_tokens = static_cast<size_t>(-rc);
            return fail(ZWAAN_STATUS_BUFFER_TOO_SMALL, "out_tokens buffer too small");
        }
        *out_n_tokens = static_cast<size_t>(rc);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_tokenize");
    }
}

ZWAAN_API zwaan_status_t zwaan_token_to_piece(
        const zwaan_model_t * model,
        zwaan_token_t         token,
        bool                  special,
        char *                out_buf,
        size_t                buf_size,
        size_t *              out_len) {
    try {
        clear_err();
        if (!valid_model(model) || !model->vocab) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_model_t handle");
        }
        if (!out_len) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "out_len is NULL");
        }
        const int32_t rc = llama_token_to_piece(
            model->vocab, token, out_buf, static_cast<int32_t>(buf_size), 0, special);
        if (rc < 0) {
            *out_len = static_cast<size_t>(-rc);
            return fail(ZWAAN_STATUS_BUFFER_TOO_SMALL, "out_buf too small for token piece");
        }
        *out_len = static_cast<size_t>(rc);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_token_to_piece");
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
    try {
        clear_err();
        if (!valid_model(model) || !model->vocab) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_model_t handle");
        }
        if (!out_len || (!tokens && n_tokens > 0)) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "invalid detokenize arguments");
        }
        const int32_t rc = llama_detokenize(
            model->vocab, tokens, static_cast<int32_t>(n_tokens),
            out_buf, static_cast<int32_t>(buf_size), remove_special, unparse_special);
        if (rc < 0) {
            *out_len = static_cast<size_t>(-rc);
            return fail(ZWAAN_STATUS_BUFFER_TOO_SMALL, "out_buf too small for detokenize");
        }
        *out_len = static_cast<size_t>(rc);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_detokenize");
    }
}

ZWAAN_API bool zwaan_token_is_eog(
        const zwaan_model_t * model,
        zwaan_token_t         token) {
    try {
        if (!valid_model(model) || !model->vocab) { return true; }
        return llama_vocab_is_eog(model->vocab, token);
    } catch (...) {
        return true;
    }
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
    try {
        clear_err();
        if (!valid_model(model) || !model->lmodel) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_model_t handle");
        }
        if (!out_len || (!messages && n_messages > 0)) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "invalid chat template arguments");
        }
        const char * tmpl = (tmpl_override && *tmpl_override)
            ? tmpl_override
            : llama_model_chat_template(model->lmodel, nullptr);
        std::vector<llama_chat_message> lmsgs;
        lmsgs.reserve(n_messages);
        for (size_t i = 0; i < n_messages; ++i) {
            lmsgs.push_back({messages[i].role ? messages[i].role : "user",
                             messages[i].content ? messages[i].content : ""});
        }
        const int32_t rc = llama_chat_apply_template(
            tmpl, lmsgs.data(), lmsgs.size(), add_assistant, out_buf, static_cast<int32_t>(buf_size));
        if (rc >= 0) {
            *out_len = static_cast<size_t>(rc);
            if (!out_buf || buf_size <= static_cast<size_t>(rc)) {
                return fail(ZWAAN_STATUS_BUFFER_TOO_SMALL, "out_buf too small for formatted chat prompt");
            }
            out_buf[rc] = '\0';
            return ZWAAN_STATUS_OK;
        }

        // Deterministic template-marker fallback when libllama's non-Jinja formatter rejects
        // extended Jinja templates (inspected strictly from template markers, never model names).
        if (!tmpl || !*tmpl) {
            return fail(ZWAAN_STATUS_UNSUPPORTED, "model has no embedded chat template");
        }
        const std::string tmpl_str(tmpl);
        std::string rendered;
        if (tmpl_str.find("<|turn>") != std::string::npos && tmpl_str.find("<turn|>") != std::string::npos) {
            for (const auto & m : lmsgs) {
                const std::string role = (std::strcmp(m.role, "assistant") == 0) ? "model" : m.role;
                rendered += "<|turn>";
                rendered += role;
                rendered += "\n";
                rendered += m.content;
                rendered += "<turn|>\n";
            }
            if (add_assistant) {
                rendered += "<|turn>model\n";
            }
        } else if (tmpl_str.find("<|im_start|>") != std::string::npos) {
            for (const auto & m : lmsgs) {
                rendered += "<|im_start|>";
                rendered += m.role;
                rendered += "\n";
                rendered += m.content;
                rendered += "<|im_end|>\n";
            }
            if (add_assistant) {
                rendered += "<|im_start|>assistant\n";
            }
        } else if (tmpl_str.find("<start_of_turn>") != std::string::npos) {
            for (const auto & m : lmsgs) {
                const std::string role = (std::strcmp(m.role, "assistant") == 0) ? "model" : m.role;
                rendered += "<start_of_turn>";
                rendered += role;
                rendered += "\n";
                rendered += m.content;
                rendered += "<end_of_turn>\n";
            }
            if (add_assistant) {
                rendered += "<start_of_turn>model\n";
            }
        } else if (tmpl_str.find("<|start_header_id|>") != std::string::npos) {
            for (const auto & m : lmsgs) {
                rendered += "<|start_header_id|>";
                rendered += m.role;
                rendered += "<|end_header_id|>\n\n";
                rendered += m.content;
                rendered += "<|eot_id|>";
            }
            if (add_assistant) {
                rendered += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
        } else {
            return fail(ZWAAN_STATUS_UNSUPPORTED, "chat template unsupported by reference formatter");
        }

        *out_len = rendered.size();
        if (!out_buf || buf_size <= rendered.size()) {
            return fail(ZWAAN_STATUS_BUFFER_TOO_SMALL, "out_buf too small for formatted chat prompt");
        }
        std::memcpy(out_buf, rendered.data(), rendered.size() + 1);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_apply_chat_template");
    }
}

} // extern "C"
