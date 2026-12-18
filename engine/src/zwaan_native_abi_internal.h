#pragma once
// Private internal helpers shared between zwaan_native_abi_lifecycle.cpp and zwaan_native_abi_exec.cpp.
// Zero libllama dependency.

#include "zwaan_engine.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>

struct zwaan_engine {
    bool        quiet_logs           = false;
    bool        enable_timing        = false;
    std::string primary_backend_name = "cpu";
    uint32_t    capability_flags     = 0;
};

struct zwaan_model {
    zwaan_engine *                                  engine = nullptr;
    std::unique_ptr<zwaan::native::NativeWeightModel> weights;
    std::unique_ptr<zwaan::native::ZwaanTokenizer>    tokenizer;
    std::string                                     pci_bus_id;
};

struct zwaan_context {
    zwaan_model *                              model = nullptr;
    std::unique_ptr<zwaan::native::Qwen2Runner> runner;
    bool                                       enable_timing       = false;
    uint64_t                                   last_logits_view_us = 0;
};

namespace zwaan_native_abi_detail {

void         set_last_error(const std::string & msg);
void         clear_last_error_impl();
const char * last_error_cstr();

template <typename T>
inline bool validate_pod_in(const T * p, const char * name) {
    if (!p) { return true; }
    if (p->abi_version != ZWAAN_ENGINE_ABI_VERSION || p->struct_size < sizeof(T)) {
        set_last_error(std::string("ABI mismatch in ") + name + " (abi=" +
                       std::to_string(p->abi_version) + ", size=" + std::to_string(p->struct_size) +
                       ", expected size>=" + std::to_string(sizeof(T)) + ")");
        return false;
    }
    return true;
}

template <typename T>
inline bool validate_pod_out(T * p, const char * name) {
    if (!p) {
        set_last_error(std::string("null output struct pointer: ") + name);
        return false;
    }
    if (p->abi_version != 0 && p->abi_version != ZWAAN_ENGINE_ABI_VERSION) {
        set_last_error(std::string("ABI version mismatch in output ") + name);
        return false;
    }
    if (p->struct_size != 0 && p->struct_size < sizeof(T)) {
        set_last_error(std::string("struct_size too small in output ") + name);
        return false;
    }
    return true;
}

inline void copy_cstr(char * dst, size_t cap, const std::string & src) {
    if (!dst || cap == 0) { return; }
    const size_t n = std::min(src.size(), cap - 1);
    if (n > 0) { std::memcpy(dst, src.data(), n); }
    dst[n] = '\0';
}

inline zwaan_status_t map_exec_status(zwaan::native::ExecStatus st) {
    using zwaan::native::ExecStatus;
    switch (st) {
        case ExecStatus::Ok:              return ZWAAN_STATUS_OK;
        case ExecStatus::InvalidArgument: return ZWAAN_STATUS_INVALID_ARGUMENT;
        case ExecStatus::Unsupported:     return ZWAAN_STATUS_UNSUPPORTED;
        case ExecStatus::OutOfMemory:     return ZWAAN_STATUS_OUT_OF_MEMORY;
        case ExecStatus::ContextOverflow: return ZWAAN_STATUS_INVALID_ARGUMENT;
        case ExecStatus::Cancelled:       return ZWAAN_STATUS_CANCELLED;
        case ExecStatus::ContextInvalid:  return ZWAAN_STATUS_CONTEXT_INVALID;
        case ExecStatus::InternalError:   return ZWAAN_STATUS_INTERNAL_ERROR;
    }
    return ZWAAN_STATUS_INTERNAL_ERROR;
}

} // namespace zwaan_native_abi_detail
