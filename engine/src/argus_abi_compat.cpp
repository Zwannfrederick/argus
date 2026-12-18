// Transitional Legacy ARGUS C ABI v1 compatibility forwarding shim.
// Compiled ONLY when `-DZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON` to preserve
// binary/source compatibility for legacy `argus_*` consumers while
// canonical `libzwaan_native_engine.so` exports `zwaan_*` symbols cleanly.

#include "argus_engine.h"
#include "zwaan_engine.h"

#include <cstddef>
#include <cstring>

static_assert(ARGUS_ENGINE_ABI_VERSION == ZWAAN_ENGINE_ABI_VERSION, "ABI version mismatch");
static_assert(sizeof(argus_engine_params_t) == sizeof(zwaan_engine_params_t), "engine_params size mismatch");
static_assert(sizeof(argus_engine_capabilities_t) == sizeof(zwaan_engine_capabilities_t), "engine_capabilities size mismatch");
static_assert(sizeof(argus_device_info_t) == sizeof(zwaan_device_info_t), "device_info size mismatch");
static_assert(sizeof(argus_model_params_t) == sizeof(zwaan_model_params_t), "model_params size mismatch");
static_assert(sizeof(argus_model_info_t) == sizeof(zwaan_model_info_t), "model_info size mismatch");
static_assert(sizeof(argus_context_params_t) == sizeof(zwaan_context_params_t), "context_params size mismatch");
static_assert(sizeof(argus_batch_view_t) == sizeof(zwaan_batch_view_t), "batch_view size mismatch");
static_assert(sizeof(argus_logits_view_t) == sizeof(zwaan_logits_view_t), "logits_view size mismatch");
static_assert(sizeof(argus_sampling_params_t) == sizeof(zwaan_sampling_params_t), "sampling_params size mismatch");
static_assert(sizeof(argus_chat_message_t) == sizeof(zwaan_chat_message_t), "chat_message size mismatch");
static_assert(sizeof(argus_telemetry_t) == sizeof(zwaan_telemetry_t), "telemetry size mismatch");

static_assert(offsetof(argus_context_params_t, argus_auto) == offsetof(zwaan_context_params_t, auto_policy), "argus_auto offset mismatch");
static_assert(offsetof(argus_context_params_t, p3_min_tokens_by_k) == offsetof(zwaan_context_params_t, p3_min_tokens_by_k), "p3_min_tokens_by_k offset mismatch");
static_assert(offsetof(argus_device_info_t, name) == offsetof(zwaan_device_info_t, name), "device_info.name offset mismatch");
static_assert(offsetof(argus_model_info_t, arch_name) == offsetof(zwaan_model_info_t, arch_name), "model_info.arch_name offset mismatch");
static_assert(offsetof(argus_telemetry_t, vram_total_bytes) == offsetof(zwaan_telemetry_t, vram_total_bytes), "telemetry.vram_total_bytes offset mismatch");

extern "C" {

ARGUS_API argus_engine_params_t argus_engine_default_params(void) {
    zwaan_engine_params_t src = zwaan_engine_default_params();
    argus_engine_params_t dst{};
    std::memcpy(&dst, &src, sizeof(dst));
    return dst;
}

ARGUS_API argus_model_params_t argus_model_default_params(void) {
    zwaan_model_params_t src = zwaan_model_default_params();
    argus_model_params_t dst{};
    std::memcpy(&dst, &src, sizeof(dst));
    return dst;
}

ARGUS_API argus_context_params_t argus_context_default_params(void) {
    zwaan_context_params_t src = zwaan_context_default_params();
    argus_context_params_t dst{};
    std::memcpy(&dst, &src, sizeof(dst));
    return dst;
}

ARGUS_API argus_sampling_params_t argus_sampling_default_params(void) {
    zwaan_sampling_params_t src = zwaan_sampling_default_params();
    argus_sampling_params_t dst{};
    std::memcpy(&dst, &src, sizeof(dst));
    return dst;
}

ARGUS_API uint32_t argus_engine_abi_version(void) {
    return zwaan_engine_abi_version();
}

ARGUS_API const char * argus_status_name(argus_status_t status) {
    switch (status) {
        case ARGUS_STATUS_OK:                 return "OK";
        case ARGUS_STATUS_INVALID_ARGUMENT:   return "INVALID_ARGUMENT";
        case ARGUS_STATUS_INVALID_HANDLE:     return "INVALID_HANDLE";
        case ARGUS_STATUS_ABI_MISMATCH:       return "ABI_MISMATCH";
        case ARGUS_STATUS_OUT_OF_MEMORY:      return "OUT_OF_MEMORY";
        case ARGUS_STATUS_ADMISSION_REJECTED: return "ADMISSION_REJECTED";
        case ARGUS_STATUS_CANCELLED:          return "CANCELLED";
        case ARGUS_STATUS_CONTEXT_INVALID:    return "CONTEXT_INVALID";
        case ARGUS_STATUS_UNSUPPORTED:        return "UNSUPPORTED";
        case ARGUS_STATUS_BUFFER_TOO_SMALL:   return "BUFFER_TOO_SMALL";
        case ARGUS_STATUS_INTERNAL_ERROR:     return "INTERNAL_ERROR";
        default:                              return "UNKNOWN";
    }
}

ARGUS_API const char * argus_last_error_message(void) {
    return zwaan_last_error_message();
}

ARGUS_API void argus_clear_last_error(void) {
    zwaan_clear_last_error();
}

ARGUS_API argus_status_t argus_engine_create(
    const argus_engine_params_t * params,
    argus_engine_t **             out_engine) {
    return static_cast<argus_status_t>(zwaan_engine_create(
        reinterpret_cast<const zwaan_engine_params_t *>(params),
        reinterpret_cast<zwaan_engine_t **>(out_engine)));
}

ARGUS_API void argus_engine_free(argus_engine_t * engine) {
    zwaan_engine_free(reinterpret_cast<zwaan_engine_t *>(engine));
}

ARGUS_API argus_status_t argus_engine_get_capabilities(
    const argus_engine_t *        engine,
    argus_engine_capabilities_t * out_caps) {
    return static_cast<argus_status_t>(zwaan_engine_get_capabilities(
        reinterpret_cast<const zwaan_engine_t *>(engine),
        reinterpret_cast<zwaan_engine_capabilities_t *>(out_caps)));
}

ARGUS_API argus_status_t argus_engine_discover_devices(
    const argus_engine_t * engine,
    argus_device_info_t *  out_devices,
    size_t                 max_devices,
    size_t *               out_count) {
    return static_cast<argus_status_t>(zwaan_engine_discover_devices(
        reinterpret_cast<const zwaan_engine_t *>(engine),
        reinterpret_cast<zwaan_device_info_t *>(out_devices),
        max_devices,
        out_count));
}

ARGUS_API argus_status_t argus_model_load(
    argus_engine_t *             engine,
    const char *                 model_path,
    const argus_model_params_t * params,
    argus_model_t **             out_model) {
    return static_cast<argus_status_t>(zwaan_model_load(
        reinterpret_cast<zwaan_engine_t *>(engine),
        model_path,
        reinterpret_cast<const zwaan_model_params_t *>(params),
        reinterpret_cast<zwaan_model_t **>(out_model)));
}

ARGUS_API void argus_model_free(argus_model_t * model) {
    zwaan_model_free(reinterpret_cast<zwaan_model_t *>(model));
}

ARGUS_API argus_status_t argus_model_get_info(
    const argus_model_t * model,
    argus_model_info_t *  out_info) {
    return static_cast<argus_status_t>(zwaan_model_get_info(
        reinterpret_cast<const zwaan_model_t *>(model),
        reinterpret_cast<zwaan_model_info_t *>(out_info)));
}

ARGUS_API argus_status_t argus_context_create(
    argus_model_t *                model,
    const argus_context_params_t * params,
    argus_context_t **             out_ctx) {
    return static_cast<argus_status_t>(zwaan_context_create(
        reinterpret_cast<zwaan_model_t *>(model),
        reinterpret_cast<const zwaan_context_params_t *>(params),
        reinterpret_cast<zwaan_context_t **>(out_ctx)));
}

ARGUS_API void argus_context_free(argus_context_t * ctx) {
    zwaan_context_free(reinterpret_cast<zwaan_context_t *>(ctx));
}

ARGUS_API bool argus_context_is_invalid(const argus_context_t * ctx) {
    return zwaan_context_is_invalid(reinterpret_cast<const zwaan_context_t *>(ctx));
}

ARGUS_API argus_status_t argus_context_reset(argus_context_t * ctx) {
    return static_cast<argus_status_t>(zwaan_context_reset(
        reinterpret_cast<zwaan_context_t *>(ctx)));
}

ARGUS_API void argus_context_cancel(argus_context_t * ctx) {
    zwaan_context_cancel(reinterpret_cast<zwaan_context_t *>(ctx));
}

ARGUS_API void argus_context_reset_cancel(argus_context_t * ctx) {
    zwaan_context_reset_cancel(reinterpret_cast<zwaan_context_t *>(ctx));
}

ARGUS_API argus_status_t argus_context_set_abort_callback(
    argus_context_t *       ctx,
    argus_abort_callback_fn callback,
    void *                  user_data) {
    return static_cast<argus_status_t>(zwaan_context_set_abort_callback(
        reinterpret_cast<zwaan_context_t *>(ctx),
        callback,
        user_data));
}

ARGUS_API argus_status_t argus_kv_rollback(
    argus_context_t * ctx,
    argus_seq_id_t    seq_id,
    argus_pos_t       pos_min,
    argus_pos_t       pos_max) {
    return static_cast<argus_status_t>(zwaan_kv_rollback(
        reinterpret_cast<zwaan_context_t *>(ctx),
        seq_id,
        pos_min,
        pos_max));
}

ARGUS_API argus_status_t argus_kv_seq_pos_max(
    const argus_context_t * ctx,
    argus_seq_id_t          seq_id,
    argus_pos_t *           out_pos) {
    return static_cast<argus_status_t>(zwaan_kv_seq_pos_max(
        reinterpret_cast<const zwaan_context_t *>(ctx),
        seq_id,
        out_pos));
}

ARGUS_API argus_status_t argus_eval_prefill(
    argus_context_t *     ctx,
    argus_seq_id_t        seq_id,
    const argus_token_t * tokens,
    size_t                n_tokens,
    argus_pos_t           pos_start,
    bool                  compute_last_logits) {
    return static_cast<argus_status_t>(zwaan_eval_prefill(
        reinterpret_cast<zwaan_context_t *>(ctx),
        seq_id,
        tokens,
        n_tokens,
        pos_start,
        compute_last_logits));
}

ARGUS_API argus_status_t argus_eval_decode(
    argus_context_t * ctx,
    argus_seq_id_t    seq_id,
    argus_token_t     token,
    argus_pos_t       pos,
    bool              compute_logits) {
    return static_cast<argus_status_t>(zwaan_eval_decode(
        reinterpret_cast<zwaan_context_t *>(ctx),
        seq_id,
        token,
        pos,
        compute_logits));
}

ARGUS_API argus_status_t argus_eval_batch(
    argus_context_t *          ctx,
    const argus_batch_view_t * batch) {
    return static_cast<argus_status_t>(zwaan_eval_batch(
        reinterpret_cast<zwaan_context_t *>(ctx),
        reinterpret_cast<const zwaan_batch_view_t *>(batch)));
}

ARGUS_API argus_status_t argus_context_get_logits_view(
    const argus_context_t * ctx,
    int32_t                 output_index,
    argus_logits_view_t *   out_view) {
    return static_cast<argus_status_t>(zwaan_context_get_logits_view(
        reinterpret_cast<const zwaan_context_t *>(ctx),
        output_index,
        reinterpret_cast<zwaan_logits_view_t *>(out_view)));
}

ARGUS_API argus_status_t argus_sample_next(
    argus_context_t *               ctx,
    int32_t                         output_index,
    const argus_sampling_params_t * params,
    const argus_token_t *           recent_tokens,
    size_t                          n_recent_tokens,
    argus_token_t *                 out_token) {
    return static_cast<argus_status_t>(zwaan_sample_next(
        reinterpret_cast<zwaan_context_t *>(ctx),
        output_index,
        reinterpret_cast<const zwaan_sampling_params_t *>(params),
        recent_tokens,
        n_recent_tokens,
        out_token));
}

ARGUS_API argus_status_t argus_context_get_telemetry(
    const argus_context_t * ctx,
    argus_telemetry_t *     out_telemetry) {
    return static_cast<argus_status_t>(zwaan_context_get_telemetry(
        reinterpret_cast<const zwaan_context_t *>(ctx),
        reinterpret_cast<zwaan_telemetry_t *>(out_telemetry)));
}

ARGUS_API argus_status_t argus_tokenize(
    const argus_model_t * model,
    const char *          text,
    size_t                text_len,
    bool                  add_special,
    bool                  parse_special,
    argus_token_t *       out_tokens,
    size_t                max_tokens,
    size_t *              out_n_tokens) {
    return static_cast<argus_status_t>(zwaan_tokenize(
        reinterpret_cast<const zwaan_model_t *>(model),
        text,
        text_len,
        add_special,
        parse_special,
        out_tokens,
        max_tokens,
        out_n_tokens));
}

ARGUS_API argus_status_t argus_token_to_piece(
    const argus_model_t * model,
    argus_token_t         token,
    bool                  special,
    char *                out_buf,
    size_t                buf_size,
    size_t *              out_len) {
    return static_cast<argus_status_t>(zwaan_token_to_piece(
        reinterpret_cast<const zwaan_model_t *>(model),
        token,
        special,
        out_buf,
        buf_size,
        out_len));
}

ARGUS_API argus_status_t argus_detokenize(
    const argus_model_t * model,
    const argus_token_t * tokens,
    size_t                n_tokens,
    bool                  remove_special,
    bool                  unparse_special,
    char *                out_buf,
    size_t                buf_size,
    size_t *              out_len) {
    return static_cast<argus_status_t>(zwaan_detokenize(
        reinterpret_cast<const zwaan_model_t *>(model),
        tokens,
        n_tokens,
        remove_special,
        unparse_special,
        out_buf,
        buf_size,
        out_len));
}

ARGUS_API bool argus_token_is_eog(
    const argus_model_t * model,
    argus_token_t         token) {
    return zwaan_token_is_eog(
        reinterpret_cast<const zwaan_model_t *>(model),
        token);
}

ARGUS_API argus_status_t argus_apply_chat_template(
    const argus_model_t *        model,
    const char *                 tmpl_override,
    const argus_chat_message_t * messages,
    size_t                       n_messages,
    bool                         add_assistant,
    char *                       out_buf,
    size_t                       buf_size,
    size_t *                     out_len) {
    return static_cast<argus_status_t>(zwaan_apply_chat_template(
        reinterpret_cast<const zwaan_model_t *>(model),
        tmpl_override,
        reinterpret_cast<const zwaan_chat_message_t *>(messages),
        n_messages,
        add_assistant,
        out_buf,
        buf_size,
        out_len));
}

} // extern "C"
