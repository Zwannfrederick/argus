// ARGUS Native Inference Engine Public C ABI v1 Implementation (G3.9).
//
// Builds and links 100% WITHOUT libllama.so (`libargus_native_engine.so`).
// Implements all 35 symbols of `include/argus_engine.h` directly over ARGUS's own:
//   - NativeGgufModel / ModelArchDesc / NativeWeightModel (G2.1 / G3.1 / G3.2)
//   - ArgusBufferPool / ModelWeightStore / ResidencyController (G2.4 / G2.5)
//   - NativeKvCache + Qwen2Runner (G3.3 / G3.4 / G3.8 / G3.10)
//   - ArgusTokenizer + ChatML template (G3.6)
//   - Physical device discovery via argus_backend.h (G0.5)
//
// Zero silent fallback to libllama: unsupported models, KV dtypes, multi-seq, P3,
// custom Jinja templates, or non-greedy sampling return ARGUS_STATUS_UNSUPPORTED explicitly.

#include "argus_engine.h"
#include "argus_backend.h"
#include "argus_qwen2_runner.h"
#include "argus_tokenizer.h"
#include "argus_weight_loader.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace argus::native;

namespace {

thread_local std::string g_last_error;

void set_last_error(const std::string & msg) {
    g_last_error = msg;
}

void clear_last_error_impl() {
    g_last_error.clear();
}

template <typename T>
bool validate_pod_in(const T * p, const char * name) {
    if (!p) { return true; } // NULL means use defaults where permitted
    if (p->abi_version != ARGUS_ENGINE_ABI_VERSION || p->struct_size < sizeof(T)) {
        set_last_error(std::string("ABI mismatch in ") + name + " (abi=" +
                       std::to_string(p->abi_version) + ", size=" + std::to_string(p->struct_size) +
                       ", expected size>=" + std::to_string(sizeof(T)) + ")");
        return false;
    }
    return true;
}

template <typename T>
bool validate_pod_out(T * p, const char * name) {
    if (!p) {
        set_last_error(std::string("null output struct pointer: ") + name);
        return false;
    }
    if (p->abi_version != 0 && p->abi_version != ARGUS_ENGINE_ABI_VERSION) {
        set_last_error(std::string("ABI version mismatch in output ") + name);
        return false;
    }
    if (p->struct_size != 0 && p->struct_size < sizeof(T)) {
        set_last_error(std::string("struct_size too small in output ") + name);
        return false;
    }
    return true;
}

void copy_cstr(char * dst, size_t cap, const std::string & src) {
    if (!dst || cap == 0) { return; }
    const size_t n = std::min(src.size(), cap - 1);
    if (n > 0) { std::memcpy(dst, src.data(), n); }
    dst[n] = '\0';
}

argus_status_t map_exec_status(ExecStatus st) {
    switch (st) {
        case ExecStatus::Ok:              return ARGUS_STATUS_OK;
        case ExecStatus::InvalidArgument: return ARGUS_STATUS_INVALID_ARGUMENT;
        case ExecStatus::Unsupported:     return ARGUS_STATUS_UNSUPPORTED;
        case ExecStatus::OutOfMemory:     return ARGUS_STATUS_OUT_OF_MEMORY;
        case ExecStatus::ContextOverflow: return ARGUS_STATUS_INVALID_ARGUMENT;
        case ExecStatus::Cancelled:       return ARGUS_STATUS_CANCELLED;
        case ExecStatus::ContextInvalid:  return ARGUS_STATUS_CONTEXT_INVALID;
        case ExecStatus::InternalError:   return ARGUS_STATUS_INTERNAL_ERROR;
    }
    return ARGUS_STATUS_INTERNAL_ERROR;
}

bool map_kv_dtype(uint32_t abi_dtype, ggml_type & out_type, std::string & err) {
    switch (static_cast<argus_kv_dtype_t>(abi_dtype)) {
        case ARGUS_KV_DTYPE_AUTO:
        case ARGUS_KV_DTYPE_F16:  out_type = GGML_TYPE_F16;  return true;
        case ARGUS_KV_DTYPE_F32:  out_type = GGML_TYPE_F32;  return true;
        case ARGUS_KV_DTYPE_Q8_0: out_type = GGML_TYPE_Q8_0; return true;
        case ARGUS_KV_DTYPE_Q4_0: out_type = GGML_TYPE_Q4_0; return true;
        default:
            err = "unsupported KV dtype enum " + std::to_string(abi_dtype) +
                  " in G3 native runtime (supported: F16, Q8_0, Q4_0, F32)";
            return false;
    }
}

uint32_t map_backend_kind(const char * backend_name) {
    if (!backend_name) { return ARGUS_BACKEND_KIND_UNKNOWN; }
    if (std::strstr(backend_name, "CUDA") || std::strstr(backend_name, "cuda"))     { return ARGUS_BACKEND_KIND_CUDA; }
    if (std::strstr(backend_name, "ROCm") || std::strstr(backend_name, "HIP"))      { return ARGUS_BACKEND_KIND_ROCM; }
    if (std::strstr(backend_name, "Vulkan") || std::strstr(backend_name, "vulkan")) { return ARGUS_BACKEND_KIND_VULKAN; }
    if (std::strstr(backend_name, "Metal") || std::strstr(backend_name, "metal"))   { return ARGUS_BACKEND_KIND_METAL; }
    if (std::strstr(backend_name, "CPU") || std::strstr(backend_name, "cpu"))       { return ARGUS_BACKEND_KIND_CPU; }
    return ARGUS_BACKEND_KIND_UNKNOWN;
}

ggml_backend_dev_t select_gpu_device_dynamic(const char * pci_bus_id) {
    const size_t n = ggml_backend_dev_count();
    std::vector<ArgusBackendCandidate> cands;
    cands.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (d && argus_backend_is_gpu_dev(d)) {
            cands.push_back({i, argus_backend_classify_dev(d)});
        }
    }
    if (cands.empty()) { return nullptr; }
    const std::string want_pci = (pci_bus_id && pci_bus_id[0]) ? argus_normalize_pci_bus_id(pci_bus_id) : "";
    if (!want_pci.empty()) {
        for (const auto & c : argus_dedup_physical_gpus(cands)) {
            if (c.caps.pci_bus_id == want_pci) {
                return ggml_backend_dev_get(c.orig_index);
            }
        }
        return nullptr;
    }
    const size_t chosen = argus_select_primary_gpu_index(cands, nullptr);
    return (chosen < n) ? ggml_backend_dev_get(chosen) : nullptr;
}

void quiet_ggml_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= GGML_LOG_LEVEL_ERROR && text) {
        std::fputs(text, stderr);
    }
}

std::mutex g_init_mu;
int g_engine_refcount = 0;

} // namespace

struct argus_engine {
    bool        quiet_logs    = false;
    bool        enable_timing = false;
    std::string primary_backend_name = "cpu";
    uint32_t    capability_flags = 0;
};

struct argus_model {
    argus_engine *                     engine = nullptr;
    std::unique_ptr<NativeWeightModel> weights;
    std::unique_ptr<ArgusTokenizer>    tokenizer;
    std::string                        pci_bus_id;
};

struct argus_context {
    argus_model *                model = nullptr;
    std::unique_ptr<Qwen2Runner> runner;
    bool                         enable_timing = false;
    uint64_t                     last_logits_view_us = 0;
};

extern "C" {

ARGUS_API argus_engine_params_t argus_engine_default_params(void) {
    argus_engine_params_t p{};
    p.struct_size   = sizeof(argus_engine_params_t);
    p.abi_version   = ARGUS_ENGINE_ABI_VERSION;
    p.quiet_logs    = false;
    p.enable_timing = false;
    return p;
}

ARGUS_API argus_model_params_t argus_model_default_params(void) {
    argus_model_params_t p{};
    p.struct_size  = sizeof(argus_model_params_t);
    p.abi_version  = ARGUS_ENGINE_ABI_VERSION;
    p.n_gpu_layers = 99;
    p.n_cpu_moe    = -1;
    p.load_mode    = ARGUS_LOAD_MODE_AUTO;
    p.lazy_mode    = ARGUS_LAZY_MODE_AUTO;
    return p;
}

ARGUS_API argus_context_params_t argus_context_default_params(void) {
    argus_context_params_t p{};
    p.struct_size     = sizeof(argus_context_params_t);
    p.abi_version     = ARGUS_ENGINE_ABI_VERSION;
    p.n_ctx           = 2048;
    p.n_batch         = 512;
    p.n_ubatch        = 512;
    p.n_seq_max       = 1;
    p.n_threads       = 4;
    p.n_threads_batch = 4;
    p.kv_offload      = true;
    p.flash_attn      = true;
    p.kv_type_k       = ARGUS_KV_DTYPE_F16;
    p.kv_type_v       = ARGUS_KV_DTYPE_F16;
    p.prefill_mode    = ARGUS_PREFILL_MODE_AUTO;
    return p;
}

ARGUS_API argus_sampling_params_t argus_sampling_default_params(void) {
    argus_sampling_params_t p{};
    p.struct_size    = sizeof(argus_sampling_params_t);
    p.abi_version    = ARGUS_ENGINE_ABI_VERSION;
    p.temperature    = 0.0f;
    p.top_k          = 0;
    p.top_p          = 1.0f;
    p.min_p          = 0.0f;
    p.repeat_penalty = 1.0f;
    p.repeat_last_n  = 0;
    p.seed           = 0;
    return p;
}

ARGUS_API uint32_t argus_engine_abi_version(void) {
    return ARGUS_ENGINE_ABI_VERSION;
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
    }
    return "UNKNOWN";
}

ARGUS_API const char * argus_last_error_message(void) {
    return g_last_error.c_str();
}

ARGUS_API void argus_clear_last_error(void) {
    clear_last_error_impl();
}

ARGUS_API argus_status_t argus_engine_create(
        const argus_engine_params_t * params,
        argus_engine_t **             out_engine) {
    clear_last_error_impl();
    try {
        if (!out_engine) { set_last_error("out_engine is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        *out_engine = nullptr;
        if (!validate_pod_in(params, "argus_engine_params_t")) { return ARGUS_STATUS_ABI_MISMATCH; }
        const argus_engine_params_t eff = params ? *params : argus_engine_default_params();

        {
            std::lock_guard<std::mutex> lk(g_init_mu);
            if (eff.quiet_logs) {
                ggml_log_set(quiet_ggml_log_cb, nullptr);
            }
            if (g_engine_refcount == 0) {
                ggml_backend_load_all();
            }
            ++g_engine_refcount;
        }

        auto eng = std::make_unique<argus_engine>();
        eng->quiet_logs    = eff.quiet_logs;
        eng->enable_timing = eff.enable_timing;
        eng->capability_flags = ARGUS_CAP_FLASH_ATTN
                              | ARGUS_CAP_TOKENIZER
                              | ARGUS_CAP_CHAT_TEMPLATE
                              | ARGUS_CAP_MID_PREFILL_ABORT;

        ggml_backend_dev_t gpu = select_gpu_device_dynamic(nullptr);
        if (gpu) {
            const char * nm = ggml_backend_dev_name(gpu);
            const uint32_t bk = map_backend_kind(nm);
            switch (bk) {
                case ARGUS_BACKEND_KIND_CUDA:   eng->primary_backend_name = "cuda"; break;
                case ARGUS_BACKEND_KIND_ROCM:   eng->primary_backend_name = "rocm"; break;
                case ARGUS_BACKEND_KIND_VULKAN: eng->primary_backend_name = "vulkan"; break;
                case ARGUS_BACKEND_KIND_METAL:  eng->primary_backend_name = "metal"; break;
                default:                        eng->primary_backend_name = "gpu"; break;
            }
        } else {
            eng->primary_backend_name = "cpu";
        }
        *out_engine = eng.release();
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown C++ exception in argus_engine_create");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API void argus_engine_free(argus_engine_t * engine) {
    if (!engine) { return; }
    try {
        delete engine;
        std::lock_guard<std::mutex> lk(g_init_mu);
        if (g_engine_refcount > 0) { --g_engine_refcount; }
    } catch (...) {}
}

ARGUS_API argus_status_t argus_engine_get_capabilities(
        const argus_engine_t *        engine,
        argus_engine_capabilities_t * out_caps) {
    clear_last_error_impl();
    try {
        if (!engine) { set_last_error("null engine handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_caps, "argus_engine_capabilities_t")) { return ARGUS_STATUS_ABI_MISMATCH; }
        std::memset(out_caps, 0, sizeof(*out_caps));
        out_caps->struct_size      = sizeof(argus_engine_capabilities_t);
        out_caps->abi_version      = ARGUS_ENGINE_ABI_VERSION;
        out_caps->capability_flags = engine->capability_flags;
        copy_cstr(out_caps->implementation_name, sizeof(out_caps->implementation_name), "argus_native");
        copy_cstr(out_caps->backend_name, sizeof(out_caps->backend_name), engine->primary_backend_name);
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_engine_get_capabilities");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_engine_discover_devices(
        const argus_engine_t * engine,
        argus_device_info_t *  out_devices,
        size_t                 max_devices,
        size_t *               out_count) {
    clear_last_error_impl();
    try {
        if (!engine) { set_last_error("null engine handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!out_count) { set_last_error("out_count is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        const size_t total_devs = ggml_backend_dev_count();
        std::vector<ArgusBackendCandidate> gpu_cands;
        std::vector<size_t> cpu_indices;
        for (size_t i = 0; i < total_devs; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (!d) { continue; }
            if (argus_backend_is_gpu_dev(d)) {
                gpu_cands.push_back({i, argus_backend_classify_dev(d)});
            } else if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                cpu_indices.push_back(i);
            }
        }
        const auto dedup_gpus = argus_dedup_physical_gpus(gpu_cands);
        const size_t total_physical = dedup_gpus.size() + cpu_indices.size();
        *out_count = total_physical;
        if (!out_devices || max_devices == 0) { return ARGUS_STATUS_OK; }

        size_t pos = 0;
        for (const auto & c : dedup_gpus) {
            if (pos >= max_devices) { break; }
            ggml_backend_dev_t d = ggml_backend_dev_get(c.orig_index);
            auto & o = out_devices[pos++];
            std::memset(&o, 0, sizeof(o));
            o.struct_size          = sizeof(argus_device_info_t);
            o.abi_version          = ARGUS_ENGINE_ABI_VERSION;
            o.device_kind          = c.caps.is_uma ? ARGUS_DEVICE_INTEGRATED_UMA : ARGUS_DEVICE_DISCRETE_GPU;
            o.backend_kind         = static_cast<uint32_t>(c.caps.kind);
            o.supports_async       = c.caps.supports_async;
            o.supports_events      = c.caps.supports_events;
            o.supports_pinned_host = c.caps.supports_pinned_host;
            o.supports_p3_async_dma = c.caps.has_async_p3_dma;
            o.free_vram_bytes      = c.caps.free_mem;
            o.total_vram_bytes     = c.caps.total_mem;
            copy_cstr(o.pci_bus_id, sizeof(o.pci_bus_id), c.caps.pci_bus_id);
            const char * desc = ggml_backend_dev_description(d);
            const char * nm   = ggml_backend_dev_name(d);
            copy_cstr(o.name, sizeof(o.name), (desc && desc[0]) ? desc : (nm ? nm : "gpu"));
        }
        for (size_t idx : cpu_indices) {
            if (pos >= max_devices) { break; }
            ggml_backend_dev_t d = ggml_backend_dev_get(idx);
            const auto caps = argus_backend_classify_dev(d);
            auto & o = out_devices[pos++];
            std::memset(&o, 0, sizeof(o));
            o.struct_size      = sizeof(argus_device_info_t);
            o.abi_version      = ARGUS_ENGINE_ABI_VERSION;
            o.device_kind      = ARGUS_DEVICE_CPU;
            o.backend_kind     = ARGUS_BACKEND_KIND_CPU;
            o.free_vram_bytes  = caps.free_mem;
            o.total_vram_bytes = caps.total_mem;
            const char * desc = ggml_backend_dev_description(d);
            copy_cstr(o.name, sizeof(o.name), (desc && desc[0]) ? desc : "CPU");
        }
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_engine_discover_devices");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_model_load(
        argus_engine_t *             engine,
        const char *                 model_path,
        const argus_model_params_t * params,
        argus_model_t **             out_model) {
    clear_last_error_impl();
    try {
        if (!engine) { set_last_error("null engine handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!model_path || !model_path[0] || !out_model) {
            set_last_error("invalid model_path or out_model");
            return ARGUS_STATUS_INVALID_ARGUMENT;
        }
        *out_model = nullptr;
        if (!validate_pod_in(params, "argus_model_params_t")) { return ARGUS_STATUS_ABI_MISMATCH; }
        const argus_model_params_t eff = params ? *params : argus_model_default_params();

        if (eff.n_cpu_moe >= 0 || eff.n_tensor_overrides > 0) {
            set_last_error("MoE CPU offload / regex tensor overrides are unsupported in G3 dense native runtime");
            return ARGUS_STATUS_UNSUPPORTED;
        }

        ggml_backend_dev_t gpu_dev = nullptr;
        if (eff.n_gpu_layers > 0) {
            gpu_dev = select_gpu_device_dynamic(eff.pci_bus_id);
            if (eff.pci_bus_id && eff.pci_bus_id[0] && !gpu_dev) {
                set_last_error(std::string("requested PCI GPU device not found: ") + eff.pci_bus_id);
                return ARGUS_STATUS_INVALID_ARGUMENT;
            }
        }

        WeightMaterializeOptions wopt{};
        wopt.n_gpu_layers = eff.n_gpu_layers;
        wopt.gpu_device   = gpu_dev;
        wopt.use_mmap     = (eff.load_mode != ARGUS_LOAD_MODE_NONE);

        std::unique_ptr<NativeWeightModel> weights;
        auto wres = NativeWeightModel::load(model_path, wopt, weights);
        if (!wres.ok) {
            set_last_error(wres.error);
            if (wres.error.find("unsupported") != std::string::npos ||
                wres.error.find("outside G3") != std::string::npos) {
                return ARGUS_STATUS_UNSUPPORTED;
            }
            if (wres.error.find("admission rejected") != std::string::npos) {
                return ARGUS_STATUS_ADMISSION_REJECTED;
            }
            if (wres.error.find("allocation failed") != std::string::npos) {
                return ARGUS_STATUS_OUT_OF_MEMORY;
            }
            return ARGUS_STATUS_INVALID_ARGUMENT;
        }

        std::unique_ptr<ArgusTokenizer> tok;
        auto tres = ArgusTokenizer::load(weights->gguf(), tok);
        if (!tres.ok) {
            set_last_error(tres.error);
            return (tres.error.find("unsupported") != std::string::npos)
                ? ARGUS_STATUS_UNSUPPORTED : ARGUS_STATUS_INVALID_ARGUMENT;
        }

        auto m = std::make_unique<argus_model>();
        m->engine     = engine;
        m->weights    = std::move(weights);
        m->tokenizer  = std::move(tok);
        if (eff.pci_bus_id && eff.pci_bus_id[0]) {
            m->pci_bus_id = argus_normalize_pci_bus_id(eff.pci_bus_id);
        }
        *out_model = m.release();
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_model_load");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API void argus_model_free(argus_model_t * model) {
    if (!model) { return; }
    try { delete model; } catch (...) {}
}

ARGUS_API argus_status_t argus_model_get_info(
        const argus_model_t * model,
        argus_model_info_t *  out_info) {
    clear_last_error_impl();
    try {
        if (!model || !model->weights) { set_last_error("null model handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_info, "argus_model_info_t")) { return ARGUS_STATUS_ABI_MISMATCH; }
        const auto & a = model->weights->arch();
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->struct_size         = sizeof(argus_model_info_t);
        out_info->abi_version         = ARGUS_ENGINE_ABI_VERSION;
        out_info->vocab_size          = static_cast<int32_t>(a.n_vocab);
        out_info->n_layers            = static_cast<int32_t>(a.n_layers);
        out_info->n_embd              = static_cast<int32_t>(a.n_embd);
        out_info->n_ctx_train         = static_cast<int32_t>(a.n_ctx_train);
        out_info->n_experts           = 0;
        out_info->n_experts_used      = 0;
        out_info->bos_token           = a.bos_token_id;
        out_info->eos_token           = a.eos_token_id;
        out_info->has_chat_template   = model->tokenizer && model->tokenizer->has_chat_template();
        out_info->has_recurrent_state = false;
        out_info->has_sparse_indexer  = false;
        out_info->has_per_layer_embd  = false;
        out_info->model_size_bytes    = model->weights->gguf().total_tensor_bytes();
        copy_cstr(out_info->arch_name, sizeof(out_info->arch_name), a.arch_name);
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_model_get_info");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_context_create(
        argus_model_t *                model,
        const argus_context_params_t * params,
        argus_context_t **             out_ctx) {
    clear_last_error_impl();
    try {
        if (!model || !model->weights) { set_last_error("null model handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!out_ctx) { set_last_error("out_ctx is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        *out_ctx = nullptr;
        if (!validate_pod_in(params, "argus_context_params_t")) { return ARGUS_STATUS_ABI_MISMATCH; }
        const argus_context_params_t eff = params ? *params : argus_context_default_params();

        if (eff.n_seq_max > 1) {
            set_last_error("n_seq_max > 1 (continuous batching / multi-seq) is unsupported in G3 native runtime");
            return ARGUS_STATUS_UNSUPPORTED;
        }
        if (eff.prefill_mode == ARGUS_PREFILL_MODE_LAYER_MAJOR_P3) {
            set_last_error("P3 layer-major MoE prefill is unsupported in G3 dense native runtime");
            return ARGUS_STATUS_UNSUPPORTED;
        }
        if (eff.adaptive_mtp) {
            set_last_error("adaptive_mtp is unsupported in G3 native runtime");
            return ARGUS_STATUS_UNSUPPORTED;
        }

        ggml_type tk = GGML_TYPE_F16, tv = GGML_TYPE_F16;
        std::string kverr;
        if (!map_kv_dtype(eff.kv_type_k, tk, kverr) || !map_kv_dtype(eff.kv_type_v, tv, kverr)) {
            set_last_error(kverr);
            return ARGUS_STATUS_UNSUPPORTED;
        }

        Qwen2ContextConfig cfg{};
        cfg.n_ctx           = eff.n_ctx > 0 ? static_cast<int32_t>(eff.n_ctx) : 2048;
        cfg.n_ubatch        = eff.n_ubatch > 0 ? static_cast<int32_t>(eff.n_ubatch) : 512;
        cfg.n_threads       = eff.n_threads > 0 ? eff.n_threads : 4;
        cfg.n_threads_batch = eff.n_threads_batch > 0 ? eff.n_threads_batch : cfg.n_threads;
        cfg.kv_type_k       = tk;
        cfg.kv_type_v       = tv;
        cfg.kv_offload      = eff.kv_offload;
        cfg.attn_dispatch   = eff.flash_attn ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;

        std::unique_ptr<Qwen2Runner> runner;
        auto r = Qwen2Runner::create(*model->weights, cfg, runner);
        if (!r.ok()) {
            set_last_error(r.error);
            return map_exec_status(r.status);
        }

        auto ctx = std::make_unique<argus_context>();
        ctx->model         = model;
        ctx->runner        = std::move(runner);
        ctx->enable_timing = model->engine ? model->engine->enable_timing : false;
        *out_ctx = ctx.release();
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_context_create");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API void argus_context_free(argus_context_t * ctx) {
    if (!ctx) { return; }
    try { delete ctx; } catch (...) {}
}

ARGUS_API bool argus_context_is_invalid(const argus_context_t * ctx) {
    if (!ctx || !ctx->runner) { return true; }
    return ctx->runner->is_invalid();
}

ARGUS_API argus_status_t argus_context_reset(argus_context_t * ctx) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        auto r = ctx->runner->reset();
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_context_reset");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API void argus_context_cancel(argus_context_t * ctx) {
    if (!ctx || !ctx->runner) { return; }
    ctx->runner->cancel();
}

ARGUS_API void argus_context_reset_cancel(argus_context_t * ctx) {
    if (!ctx || !ctx->runner) { return; }
    ctx->runner->reset_cancel();
}

ARGUS_API argus_status_t argus_context_set_abort_callback(
        argus_context_t *       ctx,
        argus_abort_callback_fn callback,
        void *                  user_data) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        ctx->runner->set_abort_callback(callback, user_data);
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_context_set_abort_callback");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_kv_rollback(
        argus_context_t * ctx,
        argus_seq_id_t    seq_id,
        argus_pos_t       pos_min,
        argus_pos_t       pos_max) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (seq_id != 0 && seq_id != -1) {
            set_last_error("G3 native runtime supports seq_id=0 only");
            return ARGUS_STATUS_UNSUPPORTED;
        }
        auto r = ctx->runner->kv_rollback(pos_min, pos_max);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_kv_rollback");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_kv_seq_pos_max(
        const argus_context_t * ctx,
        argus_seq_id_t          seq_id,
        argus_pos_t *           out_pos) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!out_pos) { set_last_error("out_pos is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        if (seq_id != 0) {
            set_last_error("G3 native runtime supports seq_id=0 only");
            return ARGUS_STATUS_UNSUPPORTED;
        }
        *out_pos = ctx->runner->kv_pos_max();
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_kv_seq_pos_max");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_eval_prefill(
        argus_context_t *     ctx,
        argus_seq_id_t        seq_id,
        const argus_token_t * tokens,
        size_t                n_tokens,
        argus_pos_t           pos_start,
        bool                  compute_last_logits) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (seq_id != 0) {
            set_last_error("G3 native runtime supports seq_id=0 only");
            return ARGUS_STATUS_UNSUPPORTED;
        }
        auto r = ctx->runner->eval_tokens(tokens, n_tokens, pos_start, compute_last_logits);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_eval_prefill");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_eval_decode(
        argus_context_t * ctx,
        argus_seq_id_t    seq_id,
        argus_token_t     token,
        argus_pos_t       pos,
        bool              compute_logits) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (seq_id != 0) {
            set_last_error("G3 native runtime supports seq_id=0 only");
            return ARGUS_STATUS_UNSUPPORTED;
        }
        auto r = ctx->runner->eval_tokens(&token, 1, pos, compute_logits);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_eval_decode");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_eval_batch(
        argus_context_t *          ctx,
        const argus_batch_view_t * batch) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!batch) { set_last_error("null batch"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        if (!validate_pod_in(batch, "argus_batch_view_t")) { return ARGUS_STATUS_ABI_MISMATCH; }
        if (!batch->tokens || !batch->positions || batch->n_tokens == 0) {
            set_last_error("empty batch or null tokens/positions");
            return ARGUS_STATUS_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < batch->n_tokens; ++i) {
            if (batch->seq_ids && batch->seq_ids[i] != 0) {
                set_last_error("G3 native runtime supports seq_id=0 only");
                return ARGUS_STATUS_UNSUPPORTED;
            }
            if (i > 0 && batch->positions[i] != batch->positions[i - 1] + 1) {
                set_last_error("G3 native runtime requires contiguous ascending positions within a batch");
                return ARGUS_STATUS_UNSUPPORTED;
            }
        }
        auto r = ctx->runner->eval_tokens_masked(
            batch->tokens, batch->n_tokens, batch->positions[0], batch->logits_mask);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_eval_batch");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_context_get_logits_view(
        const argus_context_t * ctx,
        int32_t                 output_index,
        argus_logits_view_t *   out_view) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_view, "argus_logits_view_t")) { return ARGUS_STATUS_ABI_MISMATCH; }
        if (ctx->runner->is_invalid()) {
            set_last_error("context is invalidated");
            return ARGUS_STATUS_CONTEXT_INVALID;
        }
        const float * ptr = ctx->runner->logits_data(output_index);
        if (!ptr) {
            set_last_error("no logits computed for requested output_index");
            return ARGUS_STATUS_INVALID_ARGUMENT;
        }
        std::memset(out_view, 0, sizeof(*out_view));
        out_view->struct_size = sizeof(argus_logits_view_t);
        out_view->abi_version = ARGUS_ENGINE_ABI_VERSION;
        out_view->data        = ptr;
        out_view->vocab_size  = ctx->runner->vocab_size();
        out_view->generation  = ctx->runner->logits_generation();
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_context_get_logits_view");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_sample_next(
        argus_context_t *               ctx,
        int32_t                         output_index,
        const argus_sampling_params_t * params,
        const argus_token_t *           /*recent_tokens*/,
        size_t                          /*n_recent_tokens*/,
        argus_token_t *                 out_token) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!out_token) { set_last_error("out_token is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        if (!validate_pod_in(params, "argus_sampling_params_t")) { return ARGUS_STATUS_ABI_MISMATCH; }
        if (ctx->runner->is_invalid()) {
            set_last_error("context is invalidated");
            return ARGUS_STATUS_CONTEXT_INVALID;
        }
        const argus_sampling_params_t eff = params ? *params : argus_sampling_default_params();
        // G3.7 contract: deterministic greedy first; NEVER silently ignore unsupported stochastic options!
        const bool is_greedy = (eff.temperature <= 0.0f || eff.top_k == 1);
        if (!is_greedy) {
            set_last_error("stochastic sampling (temperature > 0 with top_k != 1) is unsupported in G3 native runtime; use temperature=0 for greedy");
            return ARGUS_STATUS_UNSUPPORTED;
        }
        if (eff.repeat_penalty > 1.0f && eff.repeat_last_n > 0) {
            set_last_error("repeat_penalty > 1.0 is unsupported in G3 native greedy sampling");
            return ARGUS_STATUS_UNSUPPORTED;
        }
        int32_t tok = -1;
        auto r = ctx->runner->sample_greedy(output_index, tok);
        if (!r.ok()) { set_last_error(r.error); return map_exec_status(r.status); }
        *out_token = tok;
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_sample_next");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_context_get_telemetry(
        const argus_context_t * ctx,
        argus_telemetry_t *     out_telemetry) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_telemetry, "argus_telemetry_t")) { return ARGUS_STATUS_ABI_MISMATCH; }
        const auto s = ctx->runner->stats();
        std::memset(out_telemetry, 0, sizeof(*out_telemetry));
        out_telemetry->struct_size         = sizeof(argus_telemetry_t);
        out_telemetry->abi_version         = ARGUS_ENGINE_ABI_VERSION;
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
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_context_get_telemetry");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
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
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!out_n_tokens) { set_last_error("out_n_tokens is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        const std::string s = (text && text_len > 0) ? std::string(text, text_len) : std::string{};
        const auto ids = model->tokenizer->encode(s, add_special, parse_special);
        *out_n_tokens = ids.size();
        if (!out_tokens || max_tokens < ids.size()) {
            return ids.empty() ? ARGUS_STATUS_OK : ARGUS_STATUS_BUFFER_TOO_SMALL;
        }
        if (!ids.empty()) {
            std::memcpy(out_tokens, ids.data(), ids.size() * sizeof(argus_token_t));
        }
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_tokenize");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API argus_status_t argus_token_to_piece(
        const argus_model_t * model,
        argus_token_t         token,
        bool                  special,
        char *                out_buf,
        size_t                buf_size,
        size_t *              out_len) {
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!out_len) { set_last_error("out_len is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        const std::string p = model->tokenizer->token_to_piece(token, special);
        *out_len = p.size();
        if (!out_buf || buf_size < p.size()) {
            return p.empty() ? ARGUS_STATUS_OK : ARGUS_STATUS_BUFFER_TOO_SMALL;
        }
        if (!p.empty()) { std::memcpy(out_buf, p.data(), p.size()); }
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_token_to_piece");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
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
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!out_len) { set_last_error("out_len is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        const std::string s = model->tokenizer->decode(tokens, n_tokens, remove_special, unparse_special);
        *out_len = s.size();
        if (!out_buf || buf_size < s.size()) {
            return s.empty() ? ARGUS_STATUS_OK : ARGUS_STATUS_BUFFER_TOO_SMALL;
        }
        if (!s.empty()) { std::memcpy(out_buf, s.data(), s.size()); }
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_detokenize");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

ARGUS_API bool argus_token_is_eog(const argus_model_t * model, argus_token_t token) {
    if (!model || !model->tokenizer) { return false; }
    return model->tokenizer->is_eog(token);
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
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ARGUS_STATUS_INVALID_HANDLE; }
        if (!out_len) { set_last_error("out_len is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }
        if (n_messages > 0 && !messages) { set_last_error("messages is null"); return ARGUS_STATUS_INVALID_ARGUMENT; }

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
            return ARGUS_STATUS_UNSUPPORTED;
        }
        *out_len = rendered.size();
        if (!out_buf || buf_size < rendered.size()) {
            return rendered.empty() ? ARGUS_STATUS_OK : ARGUS_STATUS_BUFFER_TOO_SMALL;
        }
        if (!rendered.empty()) { std::memcpy(out_buf, rendered.data(), rendered.size()); }
        return ARGUS_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ARGUS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in argus_apply_chat_template");
        return ARGUS_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
