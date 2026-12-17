// Backend-neutral Hardware Abstraction Layer (HAL) over upstream ggml-backend.h.
// Selects physical GPUs dynamically by PCI bus ID / capability / available memory rather than
// fixed enumeration index or device-name heuristics, and deduplicates multi-backend views of
// the same physical GPU so device memory is never double-budgeted.
#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

enum ArgusBackendKind : int32_t {
    ARGUS_BACKEND_CPU     = 0,
    ARGUS_BACKEND_CUDA    = 1,
    ARGUS_BACKEND_ROCM    = 2,
    ARGUS_BACKEND_VULKAN  = 3,
    ARGUS_BACKEND_METAL   = 4,
    ARGUS_BACKEND_UNKNOWN = 5,
};

// Static device capabilities separated cleanly from live dynamic memory availability.
struct ArgusBackendCaps {
    ArgusBackendKind kind                  = ARGUS_BACKEND_CPU;
    const char *     name                  = "cpu";
    std::string      pci_bus_id;           // canonical lowercase "dddd:bb:dd.f" if available
    bool             is_gpu                = false;
    bool             is_uma                = false;
    bool             supports_async        = false;
    bool             supports_events       = false;
    bool             supports_fast_h2d     = false;
    bool             has_custom_s1_kernels = false;
    bool             has_async_p3_dma      = false;
    bool             supports_pinned_host  = false;
    // Dynamic availability snapshot (re-queried separately on pre-execution revalidation).
    size_t           free_mem              = 0;
    size_t           total_mem             = 0;
};

// Normalize PCI bus IDs ("00000000:01:00.0", "0000:01:00.0", "01:00.0") to canonical "dddd:bb:dd.f".
inline std::string argus_normalize_pci_bus_id(const char * raw) {
    if (!raw || !*raw) { return {}; }
    std::string s;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p) {
        if (!std::isspace(*p)) {
            s.push_back(static_cast<char>(std::tolower(*p)));
        }
    }
    if (s.empty()) { return {}; }
    // Count ':' separators: 2 -> "domain:bus:dev.fn", 1 -> "bus:dev.fn"
    size_t first_colon = s.find(':');
    if (first_colon == std::string::npos) { return s; }
    size_t second_colon = s.find(':', first_colon + 1);
    if (second_colon == std::string::npos) {
        return "0000:" + s;
    }
    std::string dom = s.substr(0, first_colon);
    // Strip leading zeros down to 4 hex chars (NVML emits 8-char domain "00000000:", sysfs/ggml emits "0000:").
    while (dom.size() > 4 && dom.front() == '0') {
        dom.erase(dom.begin());
    }
    while (dom.size() < 4) {
        dom.insert(dom.begin(), '0');
    }
    return dom + s.substr(first_colon);
}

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

inline ArgusBackendCaps argus_backend_classify_dev(ggml_backend_dev_t dev) {
    ArgusBackendCaps caps{};
    if (!dev) {
        return caps;
    }
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);

    const enum ggml_backend_dev_type t = props.type;
    caps.is_gpu = (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU);
    caps.is_uma = (t == GGML_BACKEND_DEVICE_TYPE_IGPU);
    caps.free_mem = props.memory_free;
    caps.total_mem = props.memory_total;
    caps.pci_bus_id = argus_normalize_pci_bus_id(props.device_id);
    caps.supports_async = props.caps.async;
    caps.supports_events = props.caps.events;
    caps.supports_fast_h2d = props.caps.fast_async_host_input;
    caps.supports_pinned_host = props.caps.host_buffer || (ggml_backend_dev_host_buffer_type(dev) != nullptr);

    const char * dname = props.name ? props.name : ggml_backend_dev_name(dev);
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
    if (!caps.is_uma && caps.supports_async && caps.supports_events &&
        (caps.kind == ARGUS_BACKEND_CUDA || caps.kind == ARGUS_BACKEND_ROCM)) {
        caps.has_custom_s1_kernels = true;
        caps.has_async_p3_dma      = true;
    }
#endif
    return caps;
}

// Pure capability-based physical GPU descriptor & deduplication (unit-testable without live GPUs).
struct ArgusBackendCandidate {
    size_t           orig_index = 0;
    ArgusBackendCaps caps;
};

inline int argus_backend_capability_rank(const ArgusBackendCaps & c) {
    int score = 0;
    if (!c.is_gpu)                { return -1; }
    if (!c.is_uma)                { score += 1000; } // discrete GPU over UMA
    if (c.has_async_p3_dma)       { score += 400; }  // async DMA + events + custom kernels
    if (c.has_custom_s1_kernels)  { score += 200; }
    if (c.supports_async)         { score += 100; }
    if (c.supports_events)        { score += 50; }
    if (c.supports_pinned_host)   { score += 25; }
    if (c.supports_fast_h2d)      { score += 10; }
    return score;
}

// Deduplicate multi-backend views of the same physical GPU (matching canonical PCI bus ID) so
// CUDA0 + Vulkan0 pointing to the same physical card never double-budget VRAM.
inline std::vector<ArgusBackendCandidate> argus_dedup_physical_gpus(
        const std::vector<ArgusBackendCandidate> & candidates) {
    std::vector<ArgusBackendCandidate> unique;
    std::unordered_map<std::string, size_t> by_pci;
    for (const auto & cand : candidates) {
        if (!cand.caps.is_gpu) { continue; }
        if (cand.caps.pci_bus_id.empty()) {
            unique.push_back(cand);
            continue;
        }
        auto it = by_pci.find(cand.caps.pci_bus_id);
        if (it == by_pci.end()) {
            by_pci[cand.caps.pci_bus_id] = unique.size();
            unique.push_back(cand);
        } else {
            ArgusBackendCandidate & cur = unique[it->second];
            const int cur_rank  = argus_backend_capability_rank(cur.caps);
            const int cand_rank = argus_backend_capability_rank(cand.caps);
            if (cand_rank > cur_rank || (cand_rank == cur_rank && cand.caps.free_mem > cur.caps.free_mem)) {
                cur = cand;
            }
        }
    }
    return unique;
}

// Select the primary physical GPU dynamically:
// 1. Exact canonical PCI bus ID match if explicitly requested (`ARGUS_DEVICE_PCI_BUS_ID`),
// 2. Otherwise highest-capability deduplicated GPU (discrete > UMA, async+events, highest free VRAM).
// Never relies on enumeration index 0 or hardcoded GPU model names.
inline size_t argus_select_primary_gpu_index(
        const std::vector<ArgusBackendCandidate> & candidates,
        const char * explicit_pci_bus_id = nullptr) {
    const std::vector<ArgusBackendCandidate> dedup = argus_dedup_physical_gpus(candidates);
    if (dedup.empty()) { return static_cast<size_t>(-1); }

    const std::string want_pci = argus_normalize_pci_bus_id(explicit_pci_bus_id);
    if (!want_pci.empty()) {
        for (const auto & c : dedup) {
            if (c.caps.pci_bus_id == want_pci) {
                return c.orig_index;
            }
        }
    }

    const ArgusBackendCandidate * best = &dedup[0];
    for (size_t i = 1; i < dedup.size(); ++i) {
        const ArgusBackendCandidate & c = dedup[i];
        const int r_best = argus_backend_capability_rank(best->caps);
        const int r_cur  = argus_backend_capability_rank(c.caps);
        if (r_cur > r_best ||
            (r_cur == r_best && c.caps.free_mem > best->caps.free_mem) ||
            (r_cur == r_best && c.caps.free_mem == best->caps.free_mem && c.caps.total_mem > best->caps.total_mem)) {
            best = &c;
        }
    }
    return best->orig_index;
}

namespace argus_detail {
inline const char * & active_device_pci_slot() {
    thread_local const char * ptr = nullptr;
    return ptr;
}
} // namespace argus_detail

// Context-scoped thread-local PCI bus ID target (avoids process-global setenv races).
struct ArgusDeviceScope {
    const char * prev;
    explicit ArgusDeviceScope(const char * pci_bus_id) : prev(argus_detail::active_device_pci_slot()) {
        argus_detail::active_device_pci_slot() = (pci_bus_id && *pci_bus_id) ? pci_bus_id : nullptr;
    }
    ~ArgusDeviceScope() { argus_detail::active_device_pci_slot() = prev; }
    ArgusDeviceScope(const ArgusDeviceScope &) = delete;
    ArgusDeviceScope & operator=(const ArgusDeviceScope &) = delete;
};

// Discover the primary physical GPU device dynamically using PCI bus identity + capability ranking.
inline ggml_backend_dev_t argus_backend_find_primary_gpu() {
    const size_t n = ggml_backend_dev_count();
    std::vector<ArgusBackendCandidate> cands;
    cands.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev || !argus_backend_is_gpu_dev(dev)) { continue; }
        cands.push_back({i, argus_backend_classify_dev(dev)});
    }
    const char * target_pci = argus_detail::active_device_pci_slot();
    if (!target_pci) {
        target_pci = std::getenv("ARGUS_DEVICE_PCI_BUS_ID");
    }
    const size_t chosen = argus_select_primary_gpu_index(cands, target_pci);
    if (chosen == static_cast<size_t>(-1) || chosen >= n) {
        return nullptr;
    }
    return ggml_backend_dev_get(chosen);
}

// Total unique physical GPU VRAM across all registered backends (never double-counting multi-backend views).
inline size_t argus_backend_total_unique_vram_bytes() {
    const size_t n = ggml_backend_dev_count();
    std::vector<ArgusBackendCandidate> cands;
    cands.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev || !argus_backend_is_gpu_dev(dev)) { continue; }
        cands.push_back({i, argus_backend_classify_dev(dev)});
    }
    size_t total = 0;
    for (const auto & c : argus_dedup_physical_gpus(cands)) {
        total += c.caps.total_mem;
    }
    return total;
}

inline ggml_backend_buffer_type_t argus_backend_host_buffer_type(ggml_backend_dev_t dev) {
    if (!dev) { return nullptr; }
    // Integrated UMA GPUs already share system RAM; pinning a separate host mirror wastes RAM.
    if (argus_backend_is_uma(dev)) { return nullptr; }
    return ggml_backend_dev_host_buffer_type(dev);
}
