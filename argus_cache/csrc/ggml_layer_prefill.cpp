// P3 layer-major prefill: the device cache of one layer's host-resident experts.
// Host RAM watchdog, GGUF page reclaim, and looped-MoE priority pinning live in argus_dynamic_ram.cpp.
#include "ggml_layer_prefill.h"
#include "argus_config.h"
#include "argus_dynamic_ram.h"
#include "argus_telemetry.h"
#include "ggml_kv_tiers.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifdef __linux__
#include <unistd.h>
#endif

namespace {
struct Cache {
    size_t bytes = 0;                                          // the largest layer's experts
    ggml_backend_dev_t dev = nullptr;                          // device for on-demand prefill arena allocation
    bool on_demand = false;                                    // true when buffer is leased only during prefill
    ggml_backend_buffer_t buffer = nullptr;                    // own device memory, when not borrowing the KV arena
    ggml_backend_buffer_t dummy_buffer = nullptr;              // tiny 4 KiB device buffer used only during sched_reserve()
    ggml_context * ctx = nullptr;                              // the loaded layer's copies
    std::unordered_map<const ggml_tensor *, ggml_tensor *> copies;
    // Lives until the process exits: freeing device memory from a static destructor would run
    // after the CUDA backend may be gone.
};

std::mutex cache_lock;
Cache cache;  // one per process: prefill runs one context at a time on this machine
std::atomic<uint64_t> stat_p3_engaged_calls{0};

bool is_layer_expert(const std::string & name, int layer) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    return name.compare(0, prefix.size(), prefix) == 0 && name.find("_exps") != std::string::npos;
}

size_t aligned(size_t bytes, size_t alignment) { return (bytes + alignment - 1) / alignment * alignment; }
} // namespace

bool argus_layer_prefill_requested() {
    return argus_get_config().layer_prefill;
}

uint64_t argus_p3_engaged_calls() {
    return stat_p3_engaged_calls.load(std::memory_order_relaxed);
}

bool argus_p3_should_engage(uint32_t n_tokens_all, uint32_t n_ubatch) {
    if (!argus_layer_prefill_requested() || !argus_expert_cache_ready()) {
        return false;
    }
    const ArgusConfig cfg = argus_get_config();
    uint32_t eff_min = static_cast<uint32_t>(std::max<int64_t>(1, cfg.p3_min_tokens));
    double residency = 1.0;
    if (cfg.p3_adaptive) {
        if (n_tokens_all < 64) {
            return false;
        }
        if (n_tokens_all < eff_min && argus_moe_is_file_mapped() && argus_moe_active_layer_count() > 0) {
            const ArgusMoeLayerResidency r = argus_moe_probe_avg_residency();
            if (r.total_pages > 0) {
                residency = static_cast<double>(r.resident_pages) / static_cast<double>(r.total_pages);
                if (residency < 0.50) {
                    eff_min = 64;
                }
            }
        }
    }
    if (n_tokens_all < eff_min) {
        return false;
    }
    stat_p3_engaged_calls.fetch_add(1, std::memory_order_relaxed);
    auto & tel = argus_telemetry_state();
    tel.p3_calls.fetch_add(1, std::memory_order_relaxed);
    tel.p3_tokens_total.fetch_add(n_tokens_all, std::memory_order_relaxed);
    if (cfg.p3_log) {
        std::fprintf(stderr,
                     "ARGUS P3: batch engaged (n_tokens=%u, ubatch=%u, min_tok=%u, residency=%.0f%%%s)\n",
                     n_tokens_all, n_ubatch, eff_min, residency * 100.0, cfg.p3_adaptive ? ", adaptive" : "");
    }
    return true;
}

std::vector<ggml_tensor *> argus_layer_experts(const ArgusNamedTensors & model_tensors, int layer) {
    std::vector<ggml_tensor *> experts;
    for (const auto & [name, tensor] : model_tensors) {
        if (is_layer_expert(name, layer) && tensor && tensor->data &&
            (!tensor->buffer || ggml_backend_buffer_is_host(tensor->buffer))) {
            experts.push_back(tensor);
        }
    }
    return experts;
}

size_t argus_expert_cache_bytes(const ArgusNamedTensors & model_tensors, int n_layer, ggml_backend_dev_t dev) {
    const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(dev));
    size_t largest = 0;
    for (int layer = 0; layer < n_layer; ++layer) {
        size_t bytes = 0;
        for (ggml_tensor * t : argus_layer_experts(model_tensors, layer)) { bytes += aligned(ggml_nbytes(t), alignment); }
        largest = std::max(largest, bytes);
    }
    return largest;
}

bool argus_expert_cache_reserve(const ArgusNamedTensors & model_tensors, int n_layer, ggml_backend_dev_t dev) {
    std::lock_guard<std::mutex> guard(cache_lock);
    if (cache.bytes) { return true; }
    const size_t bytes = argus_expert_cache_bytes(model_tensors, n_layer, dev);
    if (!bytes) { return false; }
    cache.dev = dev;
    auto & tel = argus_telemetry_state();
    // On stderr whatever the log level: runs can prove which prefill path they took.
    if (argus_kv_arena(bytes)) {  // VRAM shared by phase: experts during prefill, KV mirrors during decode
        cache.bytes = bytes;
        cache.on_demand = false;
        tel.p3_arena_bytes.store(bytes, std::memory_order_relaxed);
        tel.p3_ready.store(true, std::memory_order_relaxed);
        std::fprintf(stderr, "ARGUS P3: layer-major prefill, %.1f MiB expert cache sharing the KV mirrors' memory\n", bytes / 1048576.0);
        return true;
    }
    const ArgusConfig cfg = argus_get_config();
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(dev, &free_vram, &total_vram);
    if (cfg.vram_auto && total_vram > 0) {
        if (free_vram < bytes + cfg.vram_margin) {
            std::fprintf(stderr, "ARGUS P3: preserving %.1f MiB VRAM margin (free %.1f MiB, need %.1f MiB): batch-major prefill\n",
                         cfg.vram_margin / 1048576.0, free_vram / 1048576.0, (bytes + cfg.vram_margin) / 1048576.0);
            return false;
        }
        cache.bytes = bytes;
        cache.on_demand = true;
        tel.p3_arena_bytes.store(bytes, std::memory_order_relaxed);
        tel.p3_ready.store(true, std::memory_order_relaxed);
        std::fprintf(stderr, "ARGUS P3: layer-major prefill, %.1f MiB on-demand expert cache\n", bytes / 1048576.0);
        return true;
    }
    cache.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), bytes);
    if (!cache.buffer) {
        std::fprintf(stderr, "ARGUS P3: no device memory for a %.1f MiB expert cache: batch-major prefill\n", bytes / 1048576.0);
        return false;
    }
    cache.bytes = bytes;
    cache.on_demand = false;
    tel.p3_arena_bytes.store(bytes, std::memory_order_relaxed);
    tel.p3_ready.store(true, std::memory_order_relaxed);
    std::fprintf(stderr, "ARGUS P3: layer-major prefill, %.1f MiB expert cache\n", bytes / 1048576.0);
    return true;
}

bool argus_expert_cache_ready() {
    std::lock_guard<std::mutex> guard(cache_lock);
    if (!cache.bytes) { return false; }
    if (cache.buffer || argus_kv_arena(cache.bytes)) { return true; }
    if (cache.on_demand && cache.dev) {
        size_t free_vram = 0, total_vram = 0;
        ggml_backend_dev_memory(cache.dev, &free_vram, &total_vram);
        return total_vram == 0 || free_vram >= cache.bytes + argus_get_config().vram_margin;
    }
    return false;
}

void argus_expert_cache_prefetch(const std::vector<ggml_tensor *> & experts) {
#ifdef __linux__
    if (!argus_moe_is_file_mapped() || experts.empty()) { return; }
    for (ggml_tensor * host : experts) {
        if (host && host->data) {
            argus_moe_advise_range(host->data, ggml_nbytes(host), true, false, false, true, false);
        }
    }
#else
    (void) experts;
#endif
}

void argus_expert_cache_load(const std::vector<ggml_tensor *> & experts, int layer_idx) {
    std::lock_guard<std::mutex> guard(cache_lock);
    if (cache.ctx) { ggml_free(cache.ctx); cache.ctx = nullptr; }
    cache.copies.clear();
    if (experts.empty()) { return; }
    if (!cache.buffer && cache.on_demand && cache.dev && !argus_kv_arena(cache.bytes)) {
        cache.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(cache.dev), cache.bytes);
    }
    ggml_backend_buffer_t buffer = cache.buffer ? cache.buffer : argus_kv_arena(cache.bytes);
    if (!buffer) { throw std::logic_error("ARGUS expert cache is not reserved"); }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    cache.ctx = ggml_init({ggml_tensor_overhead() * (experts.size() + 1), nullptr, true});
    const size_t alignment = ggml_backend_buffer_get_alignment(buffer);
    char * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
    size_t offset = 0;
#ifdef __linux__
    const bool release_overflow = argus_moe_is_layer_overflow(layer_idx);
    const int ovf_fd = release_overflow ? argus_moe_open_gguf_fd() : -1;
    const bool file_mapped = argus_moe_is_file_mapped();
    const bool random_adv = argus_moe_was_random_advised();
#else
    (void) layer_idx;
#endif
    for (ggml_tensor * host : experts) {
        ggml_tensor * copy = ggml_dup_tensor(cache.ctx, host);
        const size_t nbytes = ggml_nbytes(host);
        if (offset + nbytes > ggml_backend_buffer_get_size(buffer)) {
            throw std::runtime_error("ARGUS expert cache is smaller than a layer's experts");
        }
        if (ggml_backend_tensor_alloc(buffer, copy, base + offset) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("ARGUS expert cache allocation failed");
        }
#ifdef __linux__
        if (file_mapped && random_adv) {
            argus_moe_advise_range(host->data, nbytes, true, false, false, true, false);
        }
#endif
        ggml_backend_tensor_set(copy, host->data, 0, nbytes);
#ifdef __linux__
        if (release_overflow) {
            argus_moe_drop_tensor_pages(host, ovf_fd);
        } else if (file_mapped && random_adv) {
            argus_moe_advise_range(host->data, nbytes, false, false, true, false, false);
        }
#endif
        cache.copies.emplace(host, copy);
        offset += aligned(nbytes, alignment);
    }
#ifdef __linux__
    if (ovf_fd >= 0) { close(ovf_fd); }
#endif
}

void argus_expert_cache_unload() {
    std::lock_guard<std::mutex> guard(cache_lock);
    cache.copies.clear();
    if (cache.ctx) {
        ggml_free(cache.ctx);
        cache.ctx = nullptr;
    }
    if (cache.buffer && cache.on_demand) {
        ggml_backend_buffer_free(cache.buffer);
        cache.buffer = nullptr;
    } else if (ggml_backend_buffer_t buffer = cache.buffer ? cache.buffer : argus_kv_arena(cache.bytes)) {
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_ANY);
    }
}

void argus_expert_cache_bind_dummy(const ArgusNamedTensors & model_tensors, int n_layer, ggml_backend_dev_t dev) {
    if (!dev || n_layer <= 0) { return; }
    std::vector<ggml_tensor *> all_experts;
    for (int layer = 0; layer < n_layer; ++layer) {
        for (ggml_tensor * t : argus_layer_experts(model_tensors, layer)) {
            all_experts.push_back(t);
        }
    }
    if (all_experts.empty()) { return; }
    std::lock_guard<std::mutex> guard(cache_lock);
    if (!cache.dummy_buffer) {
        cache.dummy_buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), 4096);
        if (!cache.dummy_buffer) { return; }
        ggml_backend_buffer_set_usage(cache.dummy_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    if (cache.ctx) { ggml_free(cache.ctx); }
    cache.copies.clear();
    cache.ctx = ggml_init({ggml_tensor_overhead() * (all_experts.size() + 1), nullptr, true});
    void * base = ggml_backend_buffer_get_base(cache.dummy_buffer);
    for (ggml_tensor * host : all_experts) {
        ggml_tensor * copy = ggml_dup_tensor(cache.ctx, host);
        copy->buffer = cache.dummy_buffer;
        copy->data   = base;
        cache.copies.emplace(host, copy);
    }
}

void argus_expert_cache_unbind_dummy() {
    std::lock_guard<std::mutex> guard(cache_lock);
    cache.copies.clear();
    if (cache.ctx) {
        ggml_free(cache.ctx);
        cache.ctx = nullptr;
    }
    if (cache.dummy_buffer) {
        ggml_backend_buffer_free(cache.dummy_buffer);
        cache.dummy_buffer = nullptr;
    }
}

ggml_tensor * argus_expert_tensor(ggml_tensor * tensor) {
    if (!tensor) { return tensor; }
    std::lock_guard<std::mutex> guard(cache_lock);
    const auto it = cache.copies.find(tensor);
    return it == cache.copies.end() ? tensor : it->second;
}
