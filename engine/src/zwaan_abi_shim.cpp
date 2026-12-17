// Zwaan Inference Public C ABI (v1) forwarding shim.
// Exports canonical `zwaan_*` symbols with zero runtime allocation or copy
// overhead by statically asserting binary layout equivalence with the existing
// internal `argus_*` C ABI implementation during the ARGUS -> Zwaan transition.

#include "zwaan_engine.h"
#include "argus_engine.h"

#include <cstddef>
#include <cstring>

static_assert(ZWAAN_ENGINE_ABI_VERSION == ARGUS_ENGINE_ABI_VERSION, "ABI version mismatch");
static_assert(sizeof(zwaan_engine_params_t) == sizeof(argus_engine_params_t), "engine_params size mismatch");
static_assert(sizeof(zwaan_engine_capabilities_t) == sizeof(argus_engine_capabilities_t), "engine_capabilities size mismatch");
static_assert(sizeof(zwaan_device_info_t) == sizeof(argus_device_info_t), "device_info size mismatch");
static_assert(sizeof(zwaan_model_params_t) == sizeof(argus_model_params_t), "model_params size mismatch");
static_assert(sizeof(zwaan_model_info_t) == sizeof(argus_model_info_t), "model_info size mismatch");
static_assert(sizeof(zwaan_context_params_t) == sizeof(argus_context_params_t), "context_params size mismatch");
static_assert(sizeof(zwaan_batch_view_t) == sizeof(argus_batch_view_t), "batch_view size mismatch");
static_assert(sizeof(zwaan_logits_view_t) == sizeof(argus_logits_view_t), "logits_view size mismatch");
static_assert(sizeof(zwaan_sampling_params_t) == sizeof(argus_sampling_params_t), "sampling_params size mismatch");
static_assert(sizeof(zwaan_chat_message_t) == sizeof(argus_chat_message_t), "chat_message size mismatch");
static_assert(sizeof(zwaan_telemetry_t) == sizeof(argus_telemetry_t), "telemetry size mismatch");

static_assert(offsetof(zwaan_context_params_t, auto_policy) == offsetof(argus_context_params_t, argus_auto), "auto_policy offset mismatch");
static_assert(offsetof(zwaan_context_params_t, p3_min_tokens_by_k) == offsetof(argus_context_params_t, p3_min_tokens_by_k), "p3_min_tokens_by_k offset mismatch");
static_assert(offsetof(zwaan_device_info_t, name) == offsetof(argus_device_info_t, name), "device_info.name offset mismatch");
static_assert(offsetof(zwaan_model_info_t, arch_name) == offsetof(argus_model_info_t, arch_name), "model_info.arch_name offset mismatch");
static_assert(offsetof(zwaan_telemetry_t, vram_total_bytes) == offsetof(argus_telemetry_t, vram_total_bytes), "telemetry.vram_total_bytes offset mismatch");

extern "C" {

ZWAAN_API zwaan_engine_params_t zwaan_engine_default_params(void) {
    argus_engine_params_t src = argus_engine_default_params();
    zwaan_engine_params_t dst{};
    std::memcpy(&dst, &src, sizeof(dst));
    return dst;
}

ZWAAN_API zwaan_model_params_t zwaan_model_default_params(void) {
    argus_model_params_t src = argus_model_default_params();
    zwaan_model_params_t dst{};
    std::memcpy(&dst, &src, sizeof(dst));
    return dst;
}

ZWAAN_API zwaan_context_params_t zwaan_context_default_params(void) {
    argus_context_params_t src = argus_context_default_params();
    zwaan_context_params_t dst{};
    std::memcpy(&dst, &src, sizeof(dst));
    return dst;
}

ZWAAN_API zwaan_sampling_params_t zwaan_sampling_default_params(void) {
    argus_sampling_params_t src = argus_sampling_default_params();
    zwaan_sampling_params_t dst{};
    std::memcpy(&dst, &src, sizeof(dst));
    return dst;
}

ZWAAN_API uint32_t zwaan_engine_abi_version(void) {
    return argus_engine_abi_version();
}

ZWAAN_API const char * zwaan_status_name(zwaan_status_t status) {
    switch (status) {
        case ZWAAN_STATUS_OK:                 return "ZWAAN_STATUS_OK";
        case ZWAAN_STATUS_INVALID_ARGUMENT:   return "ZWAAN_STATUS_INVALID_ARGUMENT";
        case ZWAAN_STATUS_INVALID_HANDLE:     return "ZWAAN_STATUS_INVALID_HANDLE";
        case ZWAAN_STATUS_ABI_MISMATCH:       return "ZWAAN_STATUS_ABI_MISMATCH";
        case ZWAAN_STATUS_OUT_OF_MEMORY:      return "ZWAAN_STATUS_OUT_OF_MEMORY";
        case ZWAAN_STATUS_ADMISSION_REJECTED: return "ZWAAN_STATUS_ADMISSION_REJECTED";
        case ZWAAN_STATUS_CANCELLED:          return "ZWAAN_STATUS_CANCELLED";
        case ZWAAN_STATUS_CONTEXT_INVALID:    return "ZWAAN_STATUS_CONTEXT_INVALID";
        case ZWAAN_STATUS_UNSUPPORTED:        return "ZWAAN_STATUS_UNSUPPORTED";
        case ZWAAN_STATUS_BUFFER_TOO_SMALL:   return "ZWAAN_STATUS_BUFFER_TOO_SMALL";
        case ZWAAN_STATUS_INTERNAL_ERROR:     return "ZWAAN_STATUS_INTERNAL_ERROR";
        default:                              return "ZWAAN_STATUS_UNKNOWN";
    }
}

ZWAAN_API const char * zwaan_last_error_message(void) {
    return argus_last_error_message();
}

ZWAAN_API void zwaan_clear_last_error(void) {
    argus_clear_last_error();
}

ZWAAN_API zwaan_status_t zwaan_engine_create(
    const zwaan_engine_params_t * params,
    zwaan_engine_t **             out_engine) {
    return static_cast<zwaan_status_t>(argus_engine_create(
        reinterpret_cast<const argus_engine_params_t *>(params),
        reinterpret_cast<argus_engine_t **>(out_engine)));
}

ZWAAN_API void zwaan_engine_free(zwaan_engine_t * engine) {
    argus_engine_free(reinterpret_cast<argus_engine_t *>(engine));
}

ZWAAN_API zwaan_status_t zwaan_engine_get_capabilities(
    const zwaan_engine_t *        engine,
    zwaan_engine_capabilities_t * out_caps) {
    const zwaan_status_t st = static_cast<zwaan_status_t>(argus_engine_get_capabilities(
        reinterpret_cast<const argus_engine_t *>(engine),
        reinterpret_cast<argus_engine_capabilities_t *>(out_caps)));
    if (st == ZWAAN_STATUS_OK && out_caps != nullptr &&
        std::strcmp(out_caps->implementation_name, "argus_native") == 0) {
        std::strncpy(out_caps->implementation_name, "zwaan_native", sizeof(out_caps->implementation_name) - 1);
        out_caps->implementation_name[sizeof(out_caps->implementation_name) - 1] = '\0';
    }
    return st;
}

ZWAAN_API zwaan_status_t zwaan_engine_discover_devices(
    const zwaan_engine_t * engine,
    zwaan_device_info_t *  out_devices,
    size_t                 max_devices,
    size_t *               out_count) {
    return static_cast<zwaan_status_t>(argus_engine_discover_devices(
        reinterpret_cast<const argus_engine_t *>(engine),
        reinterpret_cast<argus_device_info_t *>(out_devices),
        max_devices,
        out_count));
}

ZWAAN_API zwaan_status_t zwaan_model_load(
    zwaan_engine_t *             engine,
    const char *                 model_path,
    const zwaan_model_params_t * params,
    zwaan_model_t **             out_model) {
    return static_cast<zwaan_status_t>(argus_model_load(
        reinterpret_cast<argus_engine_t *>(engine),
        model_path,
        reinterpret_cast<const argus_model_params_t *>(params),
        reinterpret_cast<argus_model_t **>(out_model)));
}

ZWAAN_API void zwaan_model_free(zwaan_model_t * model) {
    argus_model_free(reinterpret_cast<argus_model_t *>(model));
}

ZWAAN_API zwaan_status_t zwaan_model_get_info(
    const zwaan_model_t * model,
    zwaan_model_info_t *  out_info) {
    return static_cast<zwaan_status_t>(argus_model_get_info(
        reinterpret_cast<const argus_model_t *>(model),
        reinterpret_cast<argus_model_info_t *>(out_info)));
}

ZWAAN_API zwaan_status_t zwaan_context_create(
    zwaan_model_t *                model,
    const zwaan_context_params_t * params,
    zwaan_context_t **             out_ctx) {
    return static_cast<zwaan_status_t>(argus_context_create(
        reinterpret_cast<argus_model_t *>(model),
        reinterpret_cast<const argus_context_params_t *>(params),
        reinterpret_cast<argus_context_t **>(out_ctx)));
}

ZWAAN_API void zwaan_context_free(zwaan_context_t * ctx) {
    argus_context_free(reinterpret_cast<argus_context_t *>(ctx));
}

ZWAAN_API bool zwaan_context_is_invalid(const zwaan_context_t * ctx) {
    return argus_context_is_invalid(reinterpret_cast<const argus_context_t *>(ctx));
}

ZWAAN_API zwaan_status_t zwaan_context_reset(zwaan_context_t * ctx) {
    return static_cast<zwaan_status_t>(argus_context_reset(
        reinterpret_cast<argus_context_t *>(ctx)));
}

ZWAAN_API void zwaan_context_cancel(zwaan_context_t * ctx) {
    argus_context_cancel(reinterpret_cast<argus_context_t *>(ctx));
}

ZWAAN_API void zwaan_context_reset_cancel(zwaan_context_t * ctx) {
    argus_context_reset_cancel(reinterpret_cast<argus_context_t *>(ctx));
}

ZWAAN_API zwaan_status_t zwaan_context_set_abort_callback(
    zwaan_context_t *       ctx,
    zwaan_abort_callback_fn callback,
    void *                  user_data) {
    return static_cast<zwaan_status_t>(argus_context_set_abort_callback(
        reinterpret_cast<argus_context_t *>(ctx),
        callback,
        user_data));
}

ZWAAN_API zwaan_status_t zwaan_kv_rollback(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    seq_id,
    zwaan_pos_t       pos_min,
    zwaan_pos_t       pos_max) {
    return static_cast<zwaan_status_t>(argus_kv_rollback(
        reinterpret_cast<argus_context_t *>(ctx),
        seq_id,
        pos_min,
        pos_max));
}

ZWAAN_API zwaan_status_t zwaan_kv_seq_pos_max(
    const zwaan_context_t * ctx,
    zwaan_seq_id_t          seq_id,
    zwaan_pos_t *           out_pos) {
    return static_cast<zwaan_status_t>(argus_kv_seq_pos_max(
        reinterpret_cast<const argus_context_t *>(ctx),
        seq_id,
        out_pos));
}

ZWAAN_API zwaan_status_t zwaan_eval_prefill(
    zwaan_context_t *     ctx,
    zwaan_seq_id_t        seq_id,
    const zwaan_token_t * tokens,
    size_t                n_tokens,
    zwaan_pos_t           pos_start,
    bool                  compute_last_logits) {
    return static_cast<zwaan_status_t>(argus_eval_prefill(
        reinterpret_cast<argus_context_t *>(ctx),
        seq_id,
        tokens,
        n_tokens,
        pos_start,
        compute_last_logits));
}

ZWAAN_API zwaan_status_t zwaan_eval_decode(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    seq_id,
    zwaan_token_t     token,
    zwaan_pos_t       pos,
    bool              compute_logits) {
    return static_cast<zwaan_status_t>(argus_eval_decode(
        reinterpret_cast<argus_context_t *>(ctx),
        seq_id,
        token,
        pos,
        compute_logits));
}

ZWAAN_API zwaan_status_t zwaan_eval_batch(
    zwaan_context_t *          ctx,
    const zwaan_batch_view_t * batch) {
    return static_cast<zwaan_status_t>(argus_eval_batch(
        reinterpret_cast<argus_context_t *>(ctx),
        reinterpret_cast<const argus_batch_view_t *>(batch)));
}

ZWAAN_API zwaan_status_t zwaan_context_get_logits_view(
    const zwaan_context_t * ctx,
    int32_t                 output_index,
    zwaan_logits_view_t *   out_view) {
    return static_cast<zwaan_status_t>(argus_context_get_logits_view(
        reinterpret_cast<const argus_context_t *>(ctx),
        output_index,
        reinterpret_cast<argus_logits_view_t *>(out_view)));
}

ZWAAN_API zwaan_status_t zwaan_sample_next(
    zwaan_context_t *               ctx,
    int32_t                         output_index,
    const zwaan_sampling_params_t * params,
    const zwaan_token_t *           recent_tokens,
    size_t                          n_recent_tokens,
    zwaan_token_t *                 out_token) {
    return static_cast<zwaan_status_t>(argus_sample_next(
        reinterpret_cast<argus_context_t *>(ctx),
        output_index,
        reinterpret_cast<const argus_sampling_params_t *>(params),
        recent_tokens,
        n_recent_tokens,
        out_token));
}

ZWAAN_API zwaan_status_t zwaan_context_get_telemetry(
    const zwaan_context_t * ctx,
    zwaan_telemetry_t *     out_telemetry) {
    return static_cast<zwaan_status_t>(argus_context_get_telemetry(
        reinterpret_cast<const argus_context_t *>(ctx),
        reinterpret_cast<argus_telemetry_t *>(out_telemetry)));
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
    return static_cast<zwaan_status_t>(argus_tokenize(
        reinterpret_cast<const argus_model_t *>(model),
        text,
        text_len,
        add_special,
        parse_special,
        out_tokens,
        max_tokens,
        out_n_tokens));
}

ZWAAN_API zwaan_status_t zwaan_token_to_piece(
    const zwaan_model_t * model,
    zwaan_token_t         token,
    bool                  special,
    char *                out_buf,
    size_t                buf_size,
    size_t *              out_len) {
    return static_cast<zwaan_status_t>(argus_token_to_piece(
        reinterpret_cast<const argus_model_t *>(model),
        token,
        special,
        out_buf,
        buf_size,
        out_len));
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
    return static_cast<zwaan_status_t>(argus_detokenize(
        reinterpret_cast<const argus_model_t *>(model),
        tokens,
        n_tokens,
        remove_special,
        unparse_special,
        out_buf,
        buf_size,
        out_len));
}

ZWAAN_API bool zwaan_token_is_eog(
    const zwaan_model_t * model,
    zwaan_token_t         token) {
    return argus_token_is_eog(
        reinterpret_cast<const argus_model_t *>(model),
        token);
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
    return static_cast<zwaan_status_t>(argus_apply_chat_template(
        reinterpret_cast<const argus_model_t *>(model),
        tmpl_override,
        reinterpret_cast<const argus_chat_message_t *>(messages),
        n_messages,
        add_assistant,
        out_buf,
        buf_size,
        out_len));
}

} // extern "C"
