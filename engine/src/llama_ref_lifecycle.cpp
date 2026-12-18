// Private reference engine adapter: defaults, diagnostics, hardware discovery,
// engine/model/context lifecycle, cancellation, abort callback barrier, and KV rollback.
#define ZWAAN_ENGINE_BUILD 1
#include "llama_ref_internal.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace zwaan_ref {

std::string & tls_error_storage() {
    thread_local std::string buf;
    return buf;
}

const char * & tls_remote_pci_storage() {
    thread_local const char * pci = nullptr;
    return pci;
}

} // namespace zwaan_ref

namespace {

using namespace zwaan_ref;

// Ref-counted process-level llama_backend_init / llama_backend_free guard.
std::mutex g_backend_mu;
int32_t    g_engine_count = 0;

void quiet_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR && text) {
        std::fputs(text, stderr);
    }
}

ggml_type map_kv_dtype(uint32_t dt) {
    switch (static_cast<zwaan_kv_dtype_t>(dt)) {
        case ZWAAN_KV_DTYPE_F32:  return GGML_TYPE_F32;
        case ZWAAN_KV_DTYPE_F16:  return GGML_TYPE_F16;
        case ZWAAN_KV_DTYPE_BF16: return GGML_TYPE_BF16;
        case ZWAAN_KV_DTYPE_Q8_0: return GGML_TYPE_Q8_0;
        case ZWAAN_KV_DTYPE_Q5_0: return GGML_TYPE_Q5_0;
        case ZWAAN_KV_DTYPE_Q5_1: return GGML_TYPE_Q5_1;
        case ZWAAN_KV_DTYPE_Q4_0: return GGML_TYPE_Q4_0;
        case ZWAAN_KV_DTYPE_Q4_1: return GGML_TYPE_Q4_1;
        case ZWAAN_KV_DTYPE_AUTO:
        default:                  return GGML_TYPE_F16;
    }
}

zwaan_backend_kind_t map_backend_kind(ArgusBackendKind k) {
    switch (k) {
        case ARGUS_BACKEND_CPU:    return ZWAAN_BACKEND_KIND_CPU;
        case ARGUS_BACKEND_CUDA:   return ZWAAN_BACKEND_KIND_CUDA;
        case ARGUS_BACKEND_ROCM:   return ZWAAN_BACKEND_KIND_ROCM;
        case ARGUS_BACKEND_VULKAN: return ZWAAN_BACKEND_KIND_VULKAN;
        case ARGUS_BACKEND_METAL:  return ZWAAN_BACKEND_KIND_METAL;
        default:                   return ZWAAN_BACKEND_KIND_UNKNOWN;
    }
}

bool llama_abort_trampoline(void * raw) {
    auto * ctx = static_cast<zwaan_context *>(raw);
    if (!ctx) { return false; }
    if (ctx->cancel_flag.load(std::memory_order_acquire)) {
        return true;
    }
    if (!ctx->has_user_cb.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(ctx->abort_cb_mu);
    if (ctx->abort_cb) {
        return ctx->abort_cb(ctx->abort_ud);
    }
    return false;
}

ArgusConfig build_argus_config_from_params(const zwaan_context_params_t & p) {
    ArgusConfig cfg{};
    cfg.auto_mode = p.auto_policy;
    if (p.auto_policy) {
        cfg.k1_enabled      = true;
        cfg.vram_auto       = true;
        cfg.prefill_on_gpu  = true;
        cfg.layer_prefill   = true;
        cfg.madv_random     = false;
        cfg.mmap_policy     = 1;
        cfg.hetero_sched    = true;
        cfg.hetero_overlap  = true;
        cfg.hea_parallel    = true;
    }
    switch (static_cast<zwaan_prefill_mode_t>(p.prefill_mode)) {
        case ZWAAN_PREFILL_MODE_BATCH_MAJOR:
            cfg.layer_prefill = false;
            cfg.layer_prefill_explicit = false;
            break;
        case ZWAAN_PREFILL_MODE_LAYER_MAJOR_P3:
            cfg.layer_prefill = true;
            cfg.layer_prefill_explicit = true;
            break;
        case ZWAAN_PREFILL_MODE_AUTO:
        default:
            break;
    }
    cfg.p3_buffers = static_cast<int>(p.p3_buffers);
    if (p.p3_min_tokens > 0) {
        cfg.p3_adaptive = false;
        cfg.p3_min_tokens = static_cast<int64_t>(p.p3_min_tokens);
    } else {
        cfg.p3_adaptive = true;
    }
    if (p.p3_min_tokens_by_k && *p.p3_min_tokens_by_k) {
        cfg.p3_min_tokens_by_k = argus_detail::parse_p3_min_tokens_by_k(p.p3_min_tokens_by_k);
    }
    if (p.p3_chunk_mib >= 1 && p.p3_chunk_mib <= 16) {
        cfg.p3_chunk_bytes = static_cast<size_t>(p.p3_chunk_mib) << 20;
    }
    if (p.vram_margin_bytes > 0) {
        cfg.vram_margin = static_cast<size_t>(p.vram_margin_bytes);
        cfg.margin_explicit = true;
    } else {
        cfg.margin_explicit = false;
    }
    if (p.ram_reserve_bytes > 0) {
        cfg.ram_reserve_bytes = static_cast<size_t>(p.ram_reserve_bytes);
        cfg.ram_reserve_explicit = true;
    } else {
        cfg.ram_reserve_explicit = false;
    }
    cfg.dynamic_ram   = p.dynamic_ram;
    cfg.p3_log        = p.p3_log;
    cfg.rs_gpu_opt    = p.rs_gpu_opt;
    cfg.idx_gpu_opt   = p.idx_gpu_opt;
    cfg.moe_split_opt = p.moe_split_opt;
    cfg.adaptive_mtp  = p.adaptive_mtp;
    return cfg;
}

} // namespace

extern "C" {

/* ---------- Default Initializers ---------- */

ZWAAN_API zwaan_engine_params_t zwaan_engine_default_params(void) {
    zwaan_engine_params_t p{};
    p.struct_size   = sizeof(zwaan_engine_params_t);
    p.abi_version   = ZWAAN_ENGINE_ABI_VERSION;
    p.quiet_logs    = false;
    p.enable_timing = false;
    return p;
}

ZWAAN_API zwaan_model_params_t zwaan_model_default_params(void) {
    zwaan_model_params_t p{};
    p.struct_size        = sizeof(zwaan_model_params_t);
    p.abi_version        = ZWAAN_ENGINE_ABI_VERSION;
    p.n_gpu_layers       = 99;
    p.n_cpu_moe          = -1;
    p.load_mode          = ZWAAN_LOAD_MODE_MMAP;
    p.lazy_mode          = ZWAAN_LAZY_MODE_AUTO;
    p.no_host            = false;
    p.use_mlock          = false;
    p.pci_bus_id         = nullptr;
    p.tensor_overrides   = nullptr;
    p.n_tensor_overrides = 0;
    return p;
}

ZWAAN_API zwaan_context_params_t zwaan_context_default_params(void) {
    zwaan_context_params_t p{};
    p.struct_size        = sizeof(zwaan_context_params_t);
    p.abi_version        = ZWAAN_ENGINE_ABI_VERSION;
    p.n_ctx              = 4096;
    p.n_batch            = 0;
    p.n_ubatch           = 512;
    p.n_seq_max          = 1;
    p.n_threads          = 4;
    p.n_threads_batch    = 8;
    p.kv_offload         = true;
    p.flash_attn         = true;
    p.force_ubatch       = false;
    p.p3_log             = false;
    p.kv_type_k          = ZWAAN_KV_DTYPE_F16;
    p.kv_type_v          = ZWAAN_KV_DTYPE_F16;
    p.prefill_mode       = ZWAAN_PREFILL_MODE_AUTO;
    p.p3_buffers         = 0;
    p.p3_min_tokens      = 0;
    p.p3_chunk_mib       = 0;
    p.vram_margin_bytes  = 0;
    p.ram_reserve_bytes  = 0;
    p.auto_policy         = true;
    p.dynamic_ram        = true;
    p.rs_gpu_opt         = true;
    p.idx_gpu_opt        = true;
    p.moe_split_opt      = true;
    p.adaptive_mtp       = false;
    p.pci_bus_id         = nullptr;
    p.p3_min_tokens_by_k = nullptr;
    return p;
}

ZWAAN_API zwaan_sampling_params_t zwaan_sampling_default_params(void) {
    zwaan_sampling_params_t p{};
    p.struct_size    = sizeof(zwaan_sampling_params_t);
    p.abi_version    = ZWAAN_ENGINE_ABI_VERSION;
    p.temperature    = 0.0f;
    p.top_k          = 40;
    p.top_p          = 0.95f;
    p.min_p          = 0.0f;
    p.repeat_penalty = 1.0f;
    p.repeat_last_n  = 64;
    p.seed           = 42u;
    return p;
}

ZWAAN_API zwaan_sampling_ex_params_t zwaan_sampling_ex_default_params(void) {
    zwaan_sampling_ex_params_t p{};
    p.struct_size       = sizeof(zwaan_sampling_ex_params_t);
    p.abi_version       = ZWAAN_ENGINE_ABI_VERSION;
    p.base              = zwaan_sampling_default_params();
    p.frequency_penalty = 0.0f;
    p.presence_penalty  = 0.0f;
    p.stop_tokens       = nullptr;
    p.n_stop_tokens     = 0;
    p.out_stopped       = nullptr;
    return p;
}

/* ---------- Diagnostics & Error Handling ---------- */

ZWAAN_API uint32_t zwaan_engine_abi_version(void) {
    return ZWAAN_ENGINE_ABI_VERSION;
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
    return tls_error_storage().c_str();
}

ZWAAN_API void zwaan_clear_last_error(void) {
    tls_error_storage().clear();
}

/* ---------- Engine Lifecycle & Discovery ---------- */

ZWAAN_API zwaan_status_t zwaan_engine_create(
        const zwaan_engine_params_t * params,
        zwaan_engine_t **             out_engine) {
    try {
        clear_err();
        if (!out_engine) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "out_engine is NULL");
        }
        *out_engine = nullptr;
        zwaan_engine_params_t eff = zwaan_engine_default_params();
        if (params) {
            if (!check_abi_struct(params, sizeof(zwaan_engine_params_t), "zwaan_engine_params_t")) {
                return ZWAAN_STATUS_ABI_MISMATCH;
            }
            eff = *params;
        }
        {
            std::lock_guard<std::mutex> lk(g_backend_mu);
            if (eff.quiet_logs) {
                llama_log_set(quiet_log_cb, nullptr);
            }
            if (g_engine_count == 0) {
                llama_backend_init();
            }
            ++g_engine_count;
        }
        auto * eng = new zwaan_engine();
        eng->quiet_logs    = eff.quiet_logs;
        eng->enable_timing = eff.enable_timing;
        *out_engine = eng;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_engine_create");
    }
}

ZWAAN_API void zwaan_engine_free(zwaan_engine_t * engine) {
    try {
        if (!engine) { return; }
        if (engine->magic != kMagicEngine) {
            fail(ZWAAN_STATUS_INVALID_HANDLE, "zwaan_engine_free called with invalid handle");
            return;
        }
        if (engine->active_models.load(std::memory_order_acquire) != 0) {
            std::fprintf(stderr, "ZWAAN ENGINE WARNING: zwaan_engine_free called while %d model(s) still active\n",
                         engine->active_models.load(std::memory_order_relaxed));
        }
        engine->magic = 0;
        delete engine;
        std::lock_guard<std::mutex> lk(g_backend_mu);
        if (g_engine_count > 0 && --g_engine_count == 0) {
            llama_backend_free();
        }
    } catch (...) {
    }
}

ZWAAN_API zwaan_status_t zwaan_engine_get_capabilities(
        const zwaan_engine_t *        engine,
        zwaan_engine_capabilities_t * out_caps) {
    try {
        clear_err();
        if (!valid_engine(engine)) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_engine_t handle");
        }
        if (!check_abi_struct(out_caps, sizeof(zwaan_engine_capabilities_t), "zwaan_engine_capabilities_t")) {
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        uint32_t flags = ZWAAN_CAP_FLASH_ATTN | ZWAAN_CAP_TOKENIZER | ZWAAN_CAP_CHAT_TEMPLATE |
                         ZWAAN_CAP_MID_PREFILL_ABORT | ZWAAN_CAP_ADAPTIVE_MTP | ZWAAN_CAP_VOC_GATE;
        if (ggml_backend_dev_t gpu = argus_backend_find_primary_gpu()) {
            const ArgusBackendCaps bc = argus_backend_classify_dev(gpu);
            if (!bc.is_uma) {
                flags |= ZWAAN_CAP_P3_LAYER_MAJOR | ZWAAN_CAP_KV_HOST_MIRROR;
            }
            if (bc.has_async_p3_dma) {
                flags |= ZWAAN_CAP_P3_ASYNC_DMA;
            }
        }
        out_caps->capability_flags = flags;
        copy_cstr(out_caps->implementation_name, sizeof(out_caps->implementation_name), "llama_ref_engine");
        copy_cstr(out_caps->backend_name, sizeof(out_caps->backend_name), argus_backend_compiled_name());
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_engine_get_capabilities");
    }
}

ZWAAN_API zwaan_status_t zwaan_engine_discover_devices(
        const zwaan_engine_t * engine,
        zwaan_device_info_t *  out_devices,
        size_t                 max_devices,
        size_t *               out_count) {
    try {
        clear_err();
        if (!valid_engine(engine)) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_engine_t handle");
        }
        if (!out_count) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        }
        const size_t n = ggml_backend_dev_count();
        std::vector<ArgusBackendCandidate> gpu_cands;
        std::vector<ggml_backend_dev_t> cpu_devs;
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!dev) { continue; }
            if (argus_backend_is_gpu_dev(dev)) {
                gpu_cands.push_back({i, argus_backend_classify_dev(dev)});
            } else {
                cpu_devs.push_back(dev);
            }
        }
        const auto dedup_gpus = argus_dedup_physical_gpus(gpu_cands);
        const size_t total = dedup_gpus.size() + (cpu_devs.empty() ? 0 : 1);
        *out_count = total;

        if (!out_devices || max_devices == 0) {
            return ZWAAN_STATUS_OK;
        }
        size_t written = 0;
        for (const auto & cand : dedup_gpus) {
            if (written >= max_devices) { break; }
            zwaan_device_info_t & dst = out_devices[written++];
            dst = {};
            dst.struct_size          = sizeof(zwaan_device_info_t);
            dst.abi_version          = ZWAAN_ENGINE_ABI_VERSION;
            dst.device_kind          = cand.caps.is_uma ? ZWAAN_DEVICE_INTEGRATED_UMA : ZWAAN_DEVICE_DISCRETE_GPU;
            dst.backend_kind         = map_backend_kind(cand.caps.kind);
            dst.supports_async       = cand.caps.supports_async;
            dst.supports_events      = cand.caps.supports_events;
            dst.supports_pinned_host = cand.caps.supports_pinned_host;
            dst.supports_p3_async_dma = cand.caps.has_async_p3_dma;
            dst.free_vram_bytes      = cand.caps.free_mem;
            dst.total_vram_bytes     = cand.caps.total_mem;
            copy_cstr(dst.pci_bus_id, sizeof(dst.pci_bus_id), cand.caps.pci_bus_id.c_str());
            ggml_backend_dev_t dev = ggml_backend_dev_get(cand.orig_index);
            const char * desc = dev ? ggml_backend_dev_description(dev) : cand.caps.name;
            copy_cstr(dst.name, sizeof(dst.name), desc ? desc : cand.caps.name);
        }
        if (!cpu_devs.empty() && written < max_devices) {
            zwaan_device_info_t & dst = out_devices[written++];
            dst = {};
            dst.struct_size  = sizeof(zwaan_device_info_t);
            dst.abi_version  = ZWAAN_ENGINE_ABI_VERSION;
            dst.device_kind  = ZWAAN_DEVICE_CPU;
            dst.backend_kind = ZWAAN_BACKEND_KIND_CPU;
            const char * desc = ggml_backend_dev_description(cpu_devs[0]);
            copy_cstr(dst.name, sizeof(dst.name), desc ? desc : "CPU");
        }
        if (max_devices < total) {
            return fail(ZWAAN_STATUS_BUFFER_TOO_SMALL, "out_devices capacity smaller than discovered device count");
        }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_engine_discover_devices");
    }
}

/* ---------- Model Lifecycle & Metadata ---------- */

ZWAAN_API zwaan_status_t zwaan_model_load(
        zwaan_engine_t *             engine,
        const char *                 model_path,
        const zwaan_model_params_t * params,
        zwaan_model_t **             out_model) {
    try {
        clear_err();
        if (!valid_engine(engine)) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_engine_t handle");
        }
        if (!model_path || !*model_path || !out_model) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "model_path or out_model is NULL/empty");
        }
        *out_model = nullptr;
        zwaan_model_params_t eff = zwaan_model_default_params();
        if (params) {
            if (!check_abi_struct(params, sizeof(zwaan_model_params_t), "zwaan_model_params_t")) {
                return ZWAAN_STATUS_ABI_MISMATCH;
            }
            eff = *params;
        }
        if (eff.n_tensor_overrides > 0 && !eff.tensor_overrides) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "n_tensor_overrides > 0 but tensor_overrides is NULL");
        }

        ArgusDeviceScope local_dev_scope(eff.pci_bus_id);
        RemoteDeviceScope remote_dev_scope(eff.pci_bus_id);
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = eff.n_gpu_layers;
        mp.no_host      = eff.no_host;

        switch (static_cast<zwaan_load_mode_t>(eff.load_mode)) {
            case ZWAAN_LOAD_MODE_NONE:
                mp.load_mode = eff.use_mlock ? LLAMA_LOAD_MODE_MLOCK : LLAMA_LOAD_MODE_NONE;
                break;
            case ZWAAN_LOAD_MODE_MMAP:
                mp.load_mode = eff.use_mlock ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MMAP;
                break;
            case ZWAAN_LOAD_MODE_AUTO:
            default:
                mp.load_mode = LLAMA_LOAD_MODE_AUTO;
                break;
        }
        switch (static_cast<zwaan_lazy_mode_t>(eff.lazy_mode)) {
            case ZWAAN_LAZY_MODE_ON:   mp.lazy_mode = LLAMA_LAZY_MODE_ON; break;
            case ZWAAN_LAZY_MODE_OFF:  mp.lazy_mode = LLAMA_LAZY_MODE_OFF; break;
            case ZWAAN_LAZY_MODE_AUTO:
            default:                   mp.lazy_mode = LLAMA_LAZY_MODE_AUTO; break;
        }

        std::vector<ggml_backend_dev_t> pinned_devs;
        if (eff.n_gpu_layers > 0 && eff.pci_bus_id && *eff.pci_bus_id) {
            if (ggml_backend_dev_t gpu = argus_backend_find_primary_gpu()) {
                pinned_devs.push_back(gpu);
                pinned_devs.push_back(nullptr);
                mp.devices = pinned_devs.data();
            }
        }

        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_type_t cpu_buft = cpu_dev ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        std::vector<std::string> owned_patterns;
        std::vector<llama_model_tensor_buft_override> ovs;
        if (eff.n_cpu_moe > 0 && cpu_buft) {
            owned_patterns.reserve(static_cast<size_t>(eff.n_cpu_moe) + eff.n_tensor_overrides);
            for (int32_t il = 0; il < eff.n_cpu_moe; ++il) {
                owned_patterns.push_back("blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
            }
        }
        for (size_t i = 0; i < eff.n_tensor_overrides; ++i) {
            const char * raw = eff.tensor_overrides[i];
            if (!raw || !*raw) { continue; }
            std::string entry(raw);
            const size_t eq = entry.rfind('=');
            if (eq != std::string::npos) {
                const std::string target = entry.substr(eq + 1);
                if (target != "CPU") {
                    return fail(ZWAAN_STATUS_UNSUPPORTED, "unsupported tensor override target: " + target);
                }
                entry.resize(eq);
            }
            owned_patterns.push_back(std::move(entry));
        }
        if (!owned_patterns.empty() && cpu_buft) {
            ovs.reserve(owned_patterns.size() + 1);
            for (const auto & pat : owned_patterns) {
                ovs.push_back({pat.c_str(), cpu_buft});
            }
            ovs.push_back({nullptr, nullptr});
            mp.tensor_buft_overrides = ovs.data();
        }

        llama_model * lmodel = llama_model_load_from_file(model_path, mp);
        if (!lmodel) {
            return fail(ZWAAN_STATUS_INTERNAL_ERROR, std::string("failed to load GGUF model: ") + model_path);
        }

        auto * m = new zwaan_model();
        m->engine     = engine;
        m->lmodel     = lmodel;
        m->vocab      = llama_model_get_vocab(lmodel);
        m->vocab_size = m->vocab ? llama_vocab_n_tokens(m->vocab) : 0;
        if (eff.pci_bus_id && *eff.pci_bus_id) {
            m->pci_bus_id = argus_normalize_pci_bus_id(eff.pci_bus_id);
        }
        char abuf[64]{};
        if (llama_model_meta_val_str(lmodel, "general.architecture", abuf, sizeof(abuf)) > 0) {
            m->arch_name = abuf;
        }
        engine->active_models.fetch_add(1, std::memory_order_acq_rel);
        *out_model = m;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_model_load");
    }
}

ZWAAN_API void zwaan_model_free(zwaan_model_t * model) {
    try {
        if (!model) { return; }
        if (model->magic != kMagicModel) {
            fail(ZWAAN_STATUS_INVALID_HANDLE, "zwaan_model_free called with invalid handle");
            return;
        }
        if (model->active_contexts.load(std::memory_order_acquire) != 0) {
            std::fprintf(stderr, "ZWAAN ENGINE WARNING: zwaan_model_free called while %d context(s) still active\n",
                         model->active_contexts.load(std::memory_order_relaxed));
        }
        if (model->lmodel) {
            llama_model_free(model->lmodel);
            model->lmodel = nullptr;
        }
        if (model->engine && model->engine->magic == kMagicEngine) {
            model->engine->active_models.fetch_sub(1, std::memory_order_acq_rel);
        }
        model->magic = 0;
        delete model;
    } catch (...) {
    }
}

ZWAAN_API zwaan_status_t zwaan_model_get_info(
        const zwaan_model_t * model,
        zwaan_model_info_t *  out_info) {
    try {
        clear_err();
        if (!valid_model(model) || !model->lmodel) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_model_t handle");
        }
        if (!check_abi_struct(out_info, sizeof(zwaan_model_info_t), "zwaan_model_info_t")) {
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        out_info->vocab_size          = model->vocab_size;
        out_info->n_layers            = llama_model_n_layer(model->lmodel);
        out_info->n_embd              = llama_model_n_embd(model->lmodel);
        out_info->n_ctx_train         = llama_model_n_ctx_train(model->lmodel);
        out_info->n_experts_used      = llama_model_n_expert_used(model->lmodel);
        out_info->bos_token           = model->vocab ? llama_vocab_bos(model->vocab) : -1;
        out_info->eos_token           = model->vocab ? llama_vocab_eos(model->vocab) : -1;
        out_info->model_size_bytes    = llama_model_size(model->lmodel);
        out_info->has_chat_template   = (llama_model_chat_template(model->lmodel, nullptr) != nullptr);
        out_info->has_recurrent_state = llama_model_is_recurrent(model->lmodel) || llama_model_is_hybrid(model->lmodel);
        copy_cstr(out_info->arch_name, sizeof(out_info->arch_name), model->arch_name.c_str());

        auto meta_u32 = [&](const std::string & suffix) -> int32_t {
            if (model->arch_name.empty()) { return 0; }
            char buf[64]{};
            const std::string key = model->arch_name + "." + suffix;
            if (llama_model_meta_val_str(model->lmodel, key.c_str(), buf, sizeof(buf)) > 0) {
                return std::atoi(buf);
            }
            return 0;
        };
        out_info->n_experts          = meta_u32("expert_count");
        out_info->has_sparse_indexer = meta_u32("attention.indexer.head_count") > 0;
        out_info->has_per_layer_embd = meta_u32("embedding_length_per_layer") > 0 ||
                                       meta_u32("embedding_length_per_layer_input") > 0;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_model_get_info");
    }
}

/* ---------- Context Lifecycle, Cancellation & KV Control ---------- */

ZWAAN_API zwaan_status_t zwaan_context_create(
        zwaan_model_t *                model,
        const zwaan_context_params_t * params,
        zwaan_context_t **             out_ctx) {
    try {
        clear_err();
        if (!valid_model(model) || !model->lmodel) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_model_t handle");
        }
        if (!out_ctx) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "out_ctx is NULL");
        }
        *out_ctx = nullptr;
        zwaan_context_params_t eff = zwaan_context_default_params();
        if (params) {
            if (!check_abi_struct(params, sizeof(zwaan_context_params_t), "zwaan_context_params_t")) {
                return ZWAAN_STATUS_ABI_MISMATCH;
            }
            eff = *params;
        }
        if (eff.p3_buffers > 2) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "p3_buffers must be 0 (auto), 1, or 2");
        }

        const char * target_pci = (eff.pci_bus_id && *eff.pci_bus_id)
            ? eff.pci_bus_id
            : (!model->pci_bus_id.empty() ? model->pci_bus_id.c_str() : nullptr);

        ArgusConfig acfg = build_argus_config_from_params(eff);
        ArgusConfigScope local_cfg_scope(&acfg);
        RemoteConfigScope remote_cfg_scope(&acfg);
        ArgusDeviceScope local_dev_scope(target_pci);
        RemoteDeviceScope remote_dev_scope(target_pci);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = eff.n_ctx > 0 ? eff.n_ctx : 4096u;
        cp.n_batch         = eff.n_batch > 0 ? eff.n_batch : cp.n_ctx;
        cp.n_ubatch        = eff.n_ubatch > 0 ? std::min(cp.n_batch, eff.n_ubatch) : std::min(cp.n_batch, 512u);
        cp.n_seq_max       = eff.n_seq_max > 0 ? eff.n_seq_max : 1u;
        cp.n_threads       = eff.n_threads > 0 ? eff.n_threads : 4;
        cp.n_threads_batch = eff.n_threads_batch > 0 ? eff.n_threads_batch : cp.n_threads;
        cp.offload_kqv     = eff.kv_offload;
        cp.swa_full        = false;
        cp.flash_attn_type = eff.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k          = map_kv_dtype(eff.kv_type_k);
        cp.type_v          = map_kv_dtype(eff.kv_type_v);

        llama_context * lctx = llama_init_from_model(model->lmodel, cp);
        if (!lctx) {
            return fail(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to create execution context (VRAM/RAM allocation failed)");
        }
        llama_batch_ext * rbatch = llama_batch_ext_init(lctx);
        if (!rbatch) {
            llama_free(lctx);
            return fail(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to allocate reusable batch buffer");
        }

        auto * ctx = new zwaan_context();
        ctx->model          = model;
        ctx->lctx           = lctx;
        ctx->reusable_batch = rbatch;
        ctx->primary_gpu    = argus_backend_find_primary_gpu();
        ctx->enable_timing  = model->engine ? model->engine->enable_timing : false;
        ctx->acfg           = acfg;
        if (target_pci && *target_pci) {
            ctx->pci_bus_id = argus_normalize_pci_bus_id(target_pci);
        }

        llama_set_abort_callback(lctx, llama_abort_trampoline, ctx);
        model->active_contexts.fetch_add(1, std::memory_order_acq_rel);
        *out_ctx = ctx;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_context_create");
    }
}

ZWAAN_API void zwaan_context_free(zwaan_context_t * ctx) {
    try {
        if (!ctx) { return; }
        if (ctx->magic != kMagicContext) {
            fail(ZWAAN_STATUS_INVALID_HANDLE, "zwaan_context_free called with invalid handle");
            return;
        }
        {
            ContextThreadScope thread_scope(ctx);
            {
                std::lock_guard<std::mutex> lk(ctx->abort_cb_mu);
                ctx->abort_cb = nullptr;
                ctx->abort_ud = nullptr;
                ctx->has_user_cb.store(false, std::memory_order_release);
            }
            if (ctx->lctx) {
                llama_set_abort_callback(ctx->lctx, nullptr, nullptr);
            }
            if (ctx->reusable_batch) {
                llama_batch_ext_free(ctx->reusable_batch);
                ctx->reusable_batch = nullptr;
            }
            if (ctx->lctx) {
                llama_free(ctx->lctx);
                ctx->lctx = nullptr;
            }
        }
        if (ctx->model && ctx->model->magic == kMagicModel) {
            ctx->model->active_contexts.fetch_sub(1, std::memory_order_acq_rel);
        }
        ctx->magic = 0;
        delete ctx;
    } catch (...) {
    }
}

ZWAAN_API bool zwaan_context_is_invalid(const zwaan_context_t * ctx) {
    return is_ctx_invalid(ctx);
}

ZWAAN_API zwaan_status_t zwaan_context_reset(zwaan_context_t * ctx) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        if (is_ctx_invalid(ctx)) {
            return fail(ZWAAN_STATUS_CONTEXT_INVALID, "cannot reset an invalidated context; recreate it");
        }
        ContextThreadScope thread_scope(ctx);
        ctx->cancel_flag.store(false, std::memory_order_release);
        llama_memory_t mem = llama_get_memory(ctx->lctx);
        if (mem) {
            llama_memory_clear(mem, true);
        }
        ++ctx->generation;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_context_reset");
    }
}

ZWAAN_API void zwaan_context_cancel(zwaan_context_t * ctx) {
    if (valid_context(ctx)) {
        ctx->cancel_flag.store(true, std::memory_order_release);
    }
}

ZWAAN_API void zwaan_context_reset_cancel(zwaan_context_t * ctx) {
    if (valid_context(ctx)) {
        ctx->cancel_flag.store(false, std::memory_order_release);
    }
}

ZWAAN_API zwaan_status_t zwaan_context_set_abort_callback(
        zwaan_context_t *       ctx,
        zwaan_abort_callback_fn callback,
        void *                  user_data) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        std::lock_guard<std::mutex> lk(ctx->abort_cb_mu);
        ctx->abort_cb = callback;
        ctx->abort_ud = callback ? user_data : nullptr;
        ctx->has_user_cb.store(callback != nullptr, std::memory_order_release);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_context_set_abort_callback");
    }
}

ZWAAN_API zwaan_status_t zwaan_kv_rollback(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id,
        zwaan_pos_t       pos_min,
        zwaan_pos_t       pos_max) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        if (is_ctx_invalid(ctx)) {
            return fail(ZWAAN_STATUS_CONTEXT_INVALID, "context is invalid");
        }
        ContextThreadScope thread_scope(ctx);
        llama_memory_t mem = llama_get_memory(ctx->lctx);
        if (!mem) {
            return ZWAAN_STATUS_OK;
        }
        if (!llama_memory_seq_rm(mem, seq_id, pos_min, pos_max)) {
            ctx->invalidated_local = true;
            return fail(ZWAAN_STATUS_CONTEXT_INVALID,
                        "KV/recurrent rollback unsupported for requested range; context marked invalid");
        }
        ++ctx->generation;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_kv_rollback");
    }
}

ZWAAN_API zwaan_status_t zwaan_kv_seq_pos_max(
        const zwaan_context_t * ctx,
        zwaan_seq_id_t          seq_id,
        zwaan_pos_t *           out_pos) {
    try {
        clear_err();
        if (!valid_context(ctx) || !ctx->lctx) {
            return fail(ZWAAN_STATUS_INVALID_HANDLE, "invalid zwaan_context_t handle");
        }
        if (!out_pos) {
            return fail(ZWAAN_STATUS_INVALID_ARGUMENT, "out_pos is NULL");
        }
        llama_memory_t mem = llama_get_memory(ctx->lctx);
        *out_pos = mem ? llama_memory_seq_pos_max(mem, seq_id) : -1;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & ex) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, ex.what());
    } catch (...) {
        return fail(ZWAAN_STATUS_INTERNAL_ERROR, "unknown exception in zwaan_kv_seq_pos_max");
    }
}

} // extern "C"
