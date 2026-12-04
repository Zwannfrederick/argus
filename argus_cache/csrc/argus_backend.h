// Backend-neutral Hardware Abstraction Layer (HAL) over upstream ggml-backend.h.
// Eliminates NVIDIA/CUDA-only assumptions across CUDA, ROCm/HIP, Vulkan, Metal, and CPU builds.
#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

enum ArgusBackendKind : int32_t {
    ARGUS_BACKEND_CPU     = 0,
    ARGUS_BACKEND_CUDA    = 1,
    ARGUS_BACKEND_ROCM    = 2,
    ARGUS_BACKEND_VULKAN  = 3,
    ARGUS_BACKEND_METAL   = 4,
    ARGUS_BACKEND_UNKNOWN = 5,
};

struct ArgusBackendCaps {
    ArgusBackendKind kind                  = ARGUS_BACKEND_CPU;
    const char *     name                  = "cpu";
    bool             is_gpu                = false;
    bool             is_uma                = false;
    bool             has_custom_s1_kernels = false;
    bool             has_async_p3_dma      = false;
    bool             supports_pinned_host  = false;
    size_t           free_mem              = 0;
    size_t           total_mem             = 0;
};

inline const char * argus_backend_compiled_name() {
#if defined(ARGUS_HIP) || defined(GGML_USE_HIP)
    return "rocm";
#elif defined(ARGUS_CUDA) || defined(GGML_USE_CUDA)
    return "cuda";
#elif defined(ARGUS_VULKAN) || defined(GGML_USE_VULKAN)
    return "vulkan";
#elif defined(GGML_USE_METAL)
    return "metal";
#else
    return "cpu";
#endif
}

inline bool argus_backend_is_uma(ggml_backend_dev_t dev) {
    if (!dev) { return false; }
    return ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

inline bool argus_backend_is_gpu_dev(ggml_backend_dev_t dev) {
    if (!dev) { return false; }
    const enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
    return t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

// Discover the primary GPU device, preferring discrete GPU over integrated IGPU.
inline ggml_backend_dev_t argus_backend_find_primary_gpu() {
    ggml_backend_dev_t igpu = nullptr;
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) { continue; }
        const enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return dev;
        }
        if (t == GGML_BACKEND_DEVICE_TYPE_IGPU && !igpu) {
            igpu = dev;
        }
    }
    return igpu;
}

inline ArgusBackendCaps argus_backend_classify_dev(ggml_backend_dev_t dev) {
    ArgusBackendCaps caps{};
    if (!dev) {
        return caps;
    }
    const enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
    caps.is_gpu = (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU);
    caps.is_uma = (t == GGML_BACKEND_DEVICE_TYPE_IGPU);
    ggml_backend_dev_memory(dev, &caps.free_mem, &caps.total_mem);
    caps.supports_pinned_host = (ggml_backend_dev_host_buffer_type(dev) != nullptr);

    const char * dname = ggml_backend_dev_name(dev);
    if (!dname) { dname = ""; }
    if (std::strncmp(dname, "ROCm", 4) == 0 || std::strncmp(dname, "HIP", 3) == 0) {
        caps.kind = ARGUS_BACKEND_ROCM;
        caps.name = "rocm";
    } else if (std::strncmp(dname, "CUDA", 4) == 0) {
        caps.kind = ARGUS_BACKEND_CUDA;
        caps.name = "cuda";
    } else if (std::strncmp(dname, "Vulkan", 6) == 0) {
        caps.kind = ARGUS_BACKEND_VULKAN;
        caps.name = "vulkan";
    } else if (std::strncmp(dname, "Metal", 5) == 0) {
        caps.kind = ARGUS_BACKEND_METAL;
        caps.name = "metal";
    } else if (!caps.is_gpu) {
        caps.kind = ARGUS_BACKEND_CPU;
        caps.name = "cpu";
    } else {
        caps.kind = ARGUS_BACKEND_UNKNOWN;
        caps.name = "unknown";
    }

#if defined(ARGUS_CUDA) || defined(ARGUS_HIP)
    if (!caps.is_uma && (caps.kind == ARGUS_BACKEND_CUDA || caps.kind == ARGUS_BACKEND_ROCM)) {
        caps.has_custom_s1_kernels = true;
        caps.has_async_p3_dma      = true;
    }
#endif
    return caps;
}

inline ggml_backend_buffer_type_t argus_backend_host_buffer_type(ggml_backend_dev_t dev) {
    if (!dev) { return nullptr; }
    // Integrated UMA GPUs already share system RAM; pinning a separate host mirror wastes RAM.
    if (argus_backend_is_uma(dev)) { return nullptr; }
    return ggml_backend_dev_host_buffer_type(dev);
}
