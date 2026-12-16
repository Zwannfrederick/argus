// P3 layer-major prefill: single- or double-buffered device cache of host-resident experts.
// Host RAM watchdog, GGUF page reclaim, and looped-MoE priority pinning live in argus_dynamic_ram.cpp.
#include "ggml_layer_prefill.h"
#include "argus_backend.h"
#include "argus_config.h"
#include "argus_dynamic_ram.h"
#include "argus_telemetry.h"
#include "ggml-cpu.h"
#include "ggml_cuda_external.h"
#include "ggml_kv_tiers.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

namespace {
struct Cache {
    size_t bytes = 0;                                          // the largest layer's experts
    ggml_backend_dev_t dev = nullptr;                          // device for on-demand prefill arena allocation
    bool on_demand = false;                                    // true when slot 0 buffer is leased only during prefill
    ggml_backend_buffer_t buffer = nullptr;                    // slot 0 own device memory, when not borrowing KV arena
    ggml_backend_buffer_t buffer_slot1 = nullptr;              // slot 1 device memory, leased on-demand only during P3
    ggml_backend_buffer_t dummy_buffer = nullptr;              // tiny 4 KiB device buffer used only during sched_reserve()
    ggml_context * slot_ctx[2] = {nullptr, nullptr};           // per-slot tensor headers
    std::unordered_map<const ggml_tensor *, ggml_tensor *> slot_copies[2];
    int active_slot = 0;                                       // slot currently bound to argus_expert_tensor()
    int active_buffers = 1;                                    // 1 = single-buffer sync, 2 = double-buffer async DMA
    bool p3_session_active = false;                            // guards against unsupported concurrent P3 prefill
    ArgusP3Dma * dma = nullptr;                                // persistent CUDA copy stream + 32 MiB pinned bounce ring
    std::vector<uint8_t> sync_unrepack_buf;                    // reusable 16 MiB staging buffer for 1-slot CPU_REPACK fallback
    // Lives until the process exits: freeing device memory from a static destructor would run
    // after the CUDA backend may be gone.
};

std::mutex cache_lock;
Cache cache;  // one per process: prefill runs one context at a time on this machine
std::atomic<uint64_t> stat_p3_engaged_calls{0};
std::atomic<bool> stat_moe_uses_cpu_repack{false};

bool is_layer_expert(const std::string & name, int layer) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    return name.compare(0, prefix.size(), prefix) == 0 && name.find("_exps") != std::string::npos;
}

ArgusP3UnrepackKind detect_repack_kind(const ggml_tensor * tensor) {
    if (!tensor || !tensor->data) { return argus_unrepack_none; }
    if (ggml_cpu_repack_is_q4_0_8x8(tensor)) { return argus_unrepack_q4_0_8x8; }
    const int q4k_ib = ggml_cpu_repack_q4_k_interleave(tensor);
    if (q4k_ib == 8) { return argus_unrepack_q4_k_8x8; }
    if (q4k_ib == 4) { return argus_unrepack_q4_k_8x4; }
    return argus_unrepack_none;
}

bool is_host_or_supported_repack(const ggml_tensor * tensor) {
    if (!tensor || !tensor->data) { return false; }
    if (!tensor->buffer || ggml_backend_buffer_is_host(tensor->buffer)) { return true; }
    return detect_repack_kind(tensor) != argus_unrepack_none;
}

size_t aligned(size_t bytes, size_t alignment) { return (bytes + alignment - 1) / alignment * alignment; }

void p3_post_copy_host_advise(ggml_tensor * host, int /*layer_idx*/, bool release_overflow) {
#ifdef __linux__
    if (!host || !host->data) { return; }
    if (release_overflow) {
        const int fd = argus_moe_open_gguf_fd();
        argus_moe_drop_tensor_pages(host, fd);
        if (fd >= 0) { close(fd); }
    } else if (argus_moe_is_file_mapped() && argus_moe_was_random_advised()) {
        argus_moe_advise_range(host->data, ggml_nbytes(host), false, false, true, false, false);
    }
#else
    (void) host; (void) release_overflow;
#endif
}

ggml_backend_buffer_t slot0_buffer_locked() {
    return cache.buffer ? cache.buffer : argus_kv_arena(cache.bytes);
}
} // namespace

bool argus_layer_prefill_requested() {
    return argus_get_config().layer_prefill;
}

bool argus_p3_coalesce_enabled() {
    return argus_p3_coalesce_from_config(argus_get_config());
}

bool argus_moe_uses_cpu_repack() {
    return stat_moe_uses_cpu_repack.load(std::memory_order_relaxed);
}

uint64_t argus_p3_engaged_calls() {
    return stat_p3_engaged_calls.load(std::memory_order_relaxed);
}

bool argus_p3_should_engage(uint32_t n_tokens_all, uint32_t n_ubatch,
                            int32_t k_active, int32_t k_default) {
    const ArgusConfig cfg = argus_get_config();
    if (!argus_layer_prefill_requested()) {
        return false;
    }
    if (!argus_expert_cache_ready()) {
        if (cfg.p3_log && n_tokens_all >= 64) {
            std::lock_guard<std::mutex> guard(cache_lock);
            size_t free_vram = 0, total_vram = 0;
            if (cache.dev) {
                ggml_backend_dev_memory(cache.dev, &free_vram, &total_vram);
            }
            std::fprintf(stderr,
                         "ARGUS P3: skipped (cache not ready; n_tokens=%u, cache=%.1f MiB, free=%.1f MiB, need=%.1f MiB)\n",
                         n_tokens_all, cache.bytes / 1048576.0,
                         free_vram / 1048576.0, (cache.bytes + cfg.vram_margin) / 1048576.0);
        }
        return false;
    }
    if (cfg.p3_adaptive && n_tokens_all < 64) {
        return false;
    }
    const bool is_repack = stat_moe_uses_cpu_repack.load(std::memory_order_relaxed);
    const bool is_file_mapped = argus_moe_is_file_mapped();
    double residency = 1.0;
    if (cfg.p3_adaptive && is_file_mapped && !is_repack && argus_moe_active_layer_count() > 0) {
        const ArgusMoeLayerResidency r = argus_moe_probe_avg_residency();
        if (r.total_pages > 0) {
            residency = static_cast<double>(r.resident_pages) / static_cast<double>(r.total_pages);
        }
    }
    const char * policy = "explicit";
    const uint32_t eff_min = argus_p3_effective_min_tokens(
        cfg, is_repack, is_file_mapped, residency, k_active, k_default, &policy);
    if (n_tokens_all < eff_min) {
        if (cfg.p3_log && n_tokens_all >= 64) {
            std::fprintf(stderr,
                         "ARGUS P3: skipped (n_tokens=%u < min_tok=%u, policy=%s, residency=%.0f%%)\n",
                         n_tokens_all, eff_min, policy, residency * 100.0);
        }
        return false;
    }
    stat_p3_engaged_calls.fetch_add(1, std::memory_order_relaxed);
    auto & tel = argus_telemetry_state();
    tel.p3_calls.fetch_add(1, std::memory_order_relaxed);
    tel.p3_tokens_total.fetch_add(n_tokens_all, std::memory_order_relaxed);
    if (cfg.p3_log) {
        std::fprintf(stderr,
                     "ARGUS P3: batch engaged (n_tokens=%u, ubatch=%u, min_tok=%u, k=%d/%d, policy=%s, residency=%.0f%%)\n",
                     n_tokens_all, n_ubatch, eff_min,
                     k_active > 0 ? k_active : k_default, k_default,
                     policy, residency * 100.0);
    }
    return true;
}

std::vector<ggml_tensor *> argus_layer_experts(const ArgusNamedTensors & model_tensors, int layer) {
    std::vector<ggml_tensor *> experts;
    for (const auto & [name, tensor] : model_tensors) {
        if (is_layer_expert(name, layer) && is_host_or_supported_repack(tensor)) {
            experts.push_back(tensor);
        }
    }
    return experts;
}

size_t argus_expert_cache_bytes(const ArgusNamedTensors & model_tensors, int n_layer, ggml_backend_dev_t dev) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t largest = 0;
    for (int layer = 0; layer < n_layer; ++layer) {
        size_t bytes = 0;
        for (ggml_tensor * t : argus_layer_experts(model_tensors, layer)) {
            const size_t alloc_sz = std::max(ggml_nbytes(t), ggml_backend_buft_get_alloc_size(buft, t));
            bytes += aligned(alloc_sz, alignment);
        }
        largest = std::max(largest, bytes);
    }
    return largest;
}

bool argus_expert_cache_reserve(const ArgusNamedTensors & model_tensors, int n_layer, ggml_backend_dev_t dev) {
    if (argus_backend_is_uma(dev)) {
        std::fprintf(stderr, "ARGUS P3: skipping layer-major host->GPU copy on unified-memory (UMA) GPU\n");
        return false;
    }
    std::lock_guard<std::mutex> guard(cache_lock);
    const size_t bytes = argus_expert_cache_bytes(model_tensors, n_layer, dev);
    if (cache.bytes) {
        if (cache.p3_session_active || cache.dev != dev || (bytes > 0 && bytes != cache.bytes)) {
            std::fprintf(stderr,
                         "ARGUS P3 ERROR: global expert cache already reserved (%.1f MiB, dev=%p, active=%d); "
                         "refusing mismatched or concurrent multi-context reservation (%.1f MiB, dev=%p). "
                         "Use single-context (-np 1).\n",
                         cache.bytes / 1048576.0, static_cast<void *>(cache.dev), cache.p3_session_active ? 1 : 0,
                         bytes / 1048576.0, static_cast<void *>(dev));
            throw std::runtime_error(
                "ARGUS P3 expert cache does not support multiple concurrent contexts or mismatched device/size; run with -np 1");
        }
        return true;
    }
    if (!bytes) { return false; }
    bool any_repack = false;
    for (int layer = 0; layer < n_layer && !any_repack; ++layer) {
        for (ggml_tensor * t : argus_layer_experts(model_tensors, layer)) {
            if (detect_repack_kind(t) != argus_unrepack_none) {
                any_repack = true;
                break;
            }
        }
    }
    stat_moe_uses_cpu_repack.store(any_repack, std::memory_order_relaxed);
    static std::once_flag p3_atexit_once;
    std::call_once(p3_atexit_once, [] { std::atexit(argus_expert_cache_shutdown); });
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

int argus_expert_cache_begin_p3(ggml_backend_t compute_backend) {
    std::lock_guard<std::mutex> guard(cache_lock);
    if (cache.p3_session_active) {
        std::fprintf(stderr,
                     "ARGUS P3 ERROR: concurrent P3 prefill session detected on global cache; "
                     "multi-context/multi-slot P3 is unsupported (use -np 1).\n");
        throw std::runtime_error("ARGUS P3 does not support concurrent prefill sessions; run with -np 1");
    }
    auto & tel = argus_telemetry_state();
    cache.p3_session_active = true;
    cache.active_slot = 0;
    cache.active_buffers = 1;
    tel.p3_buffers_active.store(1, std::memory_order_relaxed);

    const ArgusConfig cfg = argus_get_config();
    if (!cache.bytes || !cache.dev || !compute_backend) {
        cache.p3_session_active = false;
        tel.p3_buffers_active.store(0, std::memory_order_relaxed);
        return 0;
    }
    // Ensure slot 0 is backed with a pre-allocation capacity check BEFORE mutating any KV/RS state.
    if (!cache.buffer && cache.on_demand && !argus_kv_arena(cache.bytes)) {
        size_t free0 = 0, total0 = 0;
        ggml_backend_dev_memory(cache.dev, &free0, &total0);
        const size_t need0 = cache.bytes + cfg.vram_margin;
        if (total0 > 0 && free0 < need0) {
            std::fprintf(stderr, "ARGUS P3: batch-major fallback (free %.1f MiB < slot0+margin %.1f MiB)\n",
                         free0 / 1048576.0, need0 / 1048576.0);
            cache.p3_session_active = false;
            tel.p3_buffers_active.store(0, std::memory_order_relaxed);
            return 0;
        }
        cache.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(cache.dev), cache.bytes);
    }
    if (!slot0_buffer_locked()) {
        std::fprintf(stderr, "ARGUS P3: slot0 allocation failed (%.1f MiB); falling back to batch-major prefill\n",
                     cache.bytes / 1048576.0);
        cache.p3_session_active = false;
        tel.p3_buffers_active.store(0, std::memory_order_relaxed);
        return 0;
    }
    if (cfg.p3_buffers == 1) {
        return 1;
    }

    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(cache.dev, &free_vram, &total_vram);
    // Keep at least vram_margin (default 256 MiB, or explicit override) free when leasing slot 1.
    const size_t needed = cache.bytes + cfg.vram_margin;
    if (total_vram > 0 && free_vram < needed) {
        static bool logged_fallback = false;
        if (!logged_fallback) {
            logged_fallback = true;
            std::fprintf(stderr, "ARGUS P3: single-buffer fallback (free %.1f MiB < slot1+margin %.1f MiB)\n",
                         free_vram / 1048576.0, needed / 1048576.0);
        }
        return 1;
    }

    if (!cache.buffer_slot1) {
        cache.buffer_slot1 = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(cache.dev), cache.bytes);
        if (!cache.buffer_slot1) {
            return 1;
        }
    }
    if (!cache.dma) {
        cache.dma = argus_p3_dma_create();
        if (!cache.dma) {
            ggml_backend_buffer_free(cache.buffer_slot1);
            cache.buffer_slot1 = nullptr;
            return 1;
        }
    }
    ggml_backend_buffer_set_usage(slot0_buffer_locked(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(cache.buffer_slot1, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    cache.active_buffers = 2;
    tel.p3_buffers_active.store(2, std::memory_order_relaxed);
    static bool logged_db = false;
    if (!logged_db) {
        logged_db = true;
        std::fprintf(stderr, "ARGUS P3: double-buffered async DMA active (2 x %.1f MiB, slot1 on-demand)\n",
                     cache.bytes / 1048576.0);
    }
    return 2;
}

void argus_expert_cache_prefetch_async(const std::vector<ggml_tensor *> & experts, int layer_idx, int slot) {
    if (slot < 0 || slot > 1) { return; }
    std::vector<ArgusP3UploadItem> items;
    ArgusP3Dma * dma = nullptr;
    bool release_overflow = false;
    {
        std::lock_guard<std::mutex> guard(cache_lock);
        if (cache.slot_ctx[slot]) {
            ggml_free(cache.slot_ctx[slot]);
            cache.slot_ctx[slot] = nullptr;
        }
        cache.slot_copies[slot].clear();
        dma = cache.dma;
        if (!dma) {
            return;
        }
        if (experts.empty()) {
            // Release cache_lock before submitting empty job below.
        } else {
        ggml_backend_buffer_t buffer = (slot == 0) ? slot0_buffer_locked() : cache.buffer_slot1;
        if (!buffer) { throw std::logic_error("ARGUS P3 double-buffer slot is not allocated"); }
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        cache.slot_ctx[slot] = ggml_init({ggml_tensor_overhead() * (experts.size() + 1), nullptr, true});
        const size_t alignment = ggml_backend_buffer_get_alignment(buffer);
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
        size_t offset = 0;

#ifdef __linux__
        release_overflow = argus_moe_is_layer_overflow(layer_idx);
        const bool file_mapped = argus_moe_is_file_mapped();
        const bool random_adv = argus_moe_was_random_advised();
#endif
        items.reserve(experts.size());
        for (ggml_tensor * host : experts) {
            ggml_tensor * copy = ggml_dup_tensor(cache.slot_ctx[slot], host);
            const size_t nbytes = ggml_nbytes(host);
            const size_t alloc_sz = std::max(nbytes, ggml_backend_buffer_get_alloc_size(buffer, copy));
            if (offset + alloc_sz > ggml_backend_buffer_get_size(buffer)) {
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
            ArgusP3UploadItem it{};
            it.dst_dev = copy->data;
            it.src_host = host->data;
            it.nbytes = nbytes;
            it.unrepack_kind = detect_repack_kind(host);
            it.ne0 = host->ne[0];
            it.nrows = ggml_nrows(host);
            it.host_tensor = host;
            items.push_back(it);

            cache.slot_copies[slot].emplace(host, copy);
            offset += aligned(alloc_sz, alignment);
        }
        }
    }
    if (layer_idx > 0 && !items.empty()) {
        argus_telemetry_state().p3_dma_overlapped_layers.fetch_add(1, std::memory_order_relaxed);
    }
    argus_p3_dma_submit(dma, slot, layer_idx, items.data(), items.size(), release_overflow, p3_post_copy_host_advise);
}

void argus_expert_cache_activate_slot(int slot, ggml_backend_t compute_backend) {
    if (slot < 0 || slot > 1) { return; }
    ArgusP3Dma * dma = nullptr;
    {
        std::lock_guard<std::mutex> guard(cache_lock);
        dma = cache.dma;
    }
    if (dma) {
        argus_p3_dma_wait_slot(dma, slot, compute_backend);
    }
    std::lock_guard<std::mutex> guard(cache_lock);
    cache.active_slot = slot;
}

void argus_expert_cache_mark_slot_done(int slot, ggml_backend_t compute_backend) {
    if (slot < 0 || slot > 1) { return; }
    ArgusP3Dma * dma = nullptr;
    {
        std::lock_guard<std::mutex> guard(cache_lock);
        dma = cache.dma;
    }
    if (dma) {
        argus_p3_dma_mark_compute_done(dma, slot, compute_backend);
    }
}

void argus_expert_cache_dma_pause(bool pause) {
    ArgusP3Dma * dma = nullptr;
    {
        std::lock_guard<std::mutex> guard(cache_lock);
        dma = cache.dma;
    }
    if (dma) {
        argus_p3_dma_set_yield(dma, pause);
    }
}

void argus_expert_cache_load(const std::vector<ggml_tensor *> & experts, int layer_idx) {
    std::lock_guard<std::mutex> guard(cache_lock);
    cache.active_slot = 0;
    if (cache.slot_ctx[0]) { ggml_free(cache.slot_ctx[0]); cache.slot_ctx[0] = nullptr; }
    cache.slot_copies[0].clear();
    if (experts.empty()) { return; }
    if (!cache.buffer && cache.on_demand && cache.dev && !argus_kv_arena(cache.bytes)) {
        cache.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(cache.dev), cache.bytes);
    }
    ggml_backend_buffer_t buffer = slot0_buffer_locked();
    if (!buffer) { throw std::logic_error("ARGUS expert cache is not reserved"); }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    cache.slot_ctx[0] = ggml_init({ggml_tensor_overhead() * (experts.size() + 1), nullptr, true});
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
        ggml_tensor * copy = ggml_dup_tensor(cache.slot_ctx[0], host);
        const size_t nbytes = ggml_nbytes(host);
        const size_t alloc_sz = std::max(nbytes, ggml_backend_buffer_get_alloc_size(buffer, copy));
        if (offset + alloc_sz > ggml_backend_buffer_get_size(buffer)) {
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
        const ArgusP3UnrepackKind rkind = detect_repack_kind(host);
        if (rkind == argus_unrepack_q4_0_8x8) {
            const int64_t nblocks = host->ne[0] / 32;
            const size_t strip_bytes = static_cast<size_t>(nblocks) * 144u;
            const int64_t total_strips = ggml_nrows(host) / 8;
            constexpr size_t kChunk = size_t(16) << 20;
            const int64_t max_strips = std::max<int64_t>(1, static_cast<int64_t>(kChunk / strip_bytes));
            const size_t need_buf = static_cast<size_t>(max_strips) * strip_bytes;
            if (cache.sync_unrepack_buf.size() < need_buf) {
                cache.sync_unrepack_buf.resize(need_buf);
            }
            const uint8_t * sbase = static_cast<const uint8_t *>(host->data);
            for (int64_t s = 0; s < total_strips; s += max_strips) {
                const int64_t cur_strips = std::min(max_strips, total_strips - s);
                const size_t off = static_cast<size_t>(s) * strip_bytes;
                const size_t len = static_cast<size_t>(cur_strips) * strip_bytes;
                argus_unrepack_q4_0x8_strips(cache.sync_unrepack_buf.data(), sbase + off, nblocks, cur_strips);
                ggml_backend_tensor_set(copy, cache.sync_unrepack_buf.data(), off, len);
            }
        } else if (rkind == argus_unrepack_q4_k_8x8 || rkind == argus_unrepack_q4_k_8x4) {
            const int ib = (rkind == argus_unrepack_q4_k_8x8) ? 8 : 4;
            const int64_t nblocks = host->ne[0] / 256;
            const size_t strip_bytes = static_cast<size_t>(nblocks) * 1152u;
            const int64_t total_strips = ggml_nrows(host) / 8;
            constexpr size_t kChunk = size_t(16) << 20;
            const int64_t max_strips = std::max<int64_t>(1, static_cast<int64_t>(kChunk / strip_bytes));
            const size_t need_buf = static_cast<size_t>(max_strips) * strip_bytes;
            if (cache.sync_unrepack_buf.size() < need_buf) {
                cache.sync_unrepack_buf.resize(need_buf);
            }
            const uint8_t * sbase = static_cast<const uint8_t *>(host->data);
            for (int64_t s = 0; s < total_strips; s += max_strips) {
                const int64_t cur_strips = std::min(max_strips, total_strips - s);
                const size_t off = static_cast<size_t>(s) * strip_bytes;
                const size_t len = static_cast<size_t>(cur_strips) * strip_bytes;
                argus_unrepack_q4_kx8_strips(cache.sync_unrepack_buf.data(), sbase + off, nblocks, cur_strips, ib);
                ggml_backend_tensor_set(copy, cache.sync_unrepack_buf.data(), off, len);
            }
        } else {
            ggml_backend_tensor_set(copy, host->data, 0, nbytes);
        }
#ifdef __linux__
        if (release_overflow) {
            argus_moe_drop_tensor_pages(host, ovf_fd);
        } else if (file_mapped && random_adv) {
            argus_moe_advise_range(host->data, nbytes, false, false, true, false, false);
        }
#endif
        cache.slot_copies[0].emplace(host, copy);
        offset += aligned(alloc_sz, alignment);
    }
#ifdef __linux__
    if (ovf_fd >= 0) { close(ovf_fd); }
#endif
}

void argus_expert_cache_unload() {
    ArgusP3Dma * dma = nullptr;
    {
        std::lock_guard<std::mutex> guard(cache_lock);
        dma = cache.dma;
    }
    if (dma) {
        argus_p3_dma_drain(dma);
    }
    std::lock_guard<std::mutex> guard(cache_lock);
    for (int s = 0; s < 2; ++s) {
        cache.slot_copies[s].clear();
        if (cache.slot_ctx[s]) {
            ggml_free(cache.slot_ctx[s]);
            cache.slot_ctx[s] = nullptr;
        }
    }
    cache.active_slot = 0;
    cache.active_buffers = 1;
    cache.p3_session_active = false;
    if (cache.buffer_slot1) {
        ggml_backend_buffer_free(cache.buffer_slot1);
        cache.buffer_slot1 = nullptr;
    }
    if (cache.buffer && cache.on_demand) {
        ggml_backend_buffer_free(cache.buffer);
        cache.buffer = nullptr;
    } else if (ggml_backend_buffer_t buffer = slot0_buffer_locked()) {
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
    cache.active_slot = 0;
    if (!cache.dummy_buffer) {
        cache.dummy_buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), 4096);
        if (!cache.dummy_buffer) { return; }
        ggml_backend_buffer_set_usage(cache.dummy_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    if (cache.slot_ctx[0]) { ggml_free(cache.slot_ctx[0]); }
    cache.slot_copies[0].clear();
    cache.slot_ctx[0] = ggml_init({ggml_tensor_overhead() * (all_experts.size() + 1), nullptr, true});
    void * base = ggml_backend_buffer_get_base(cache.dummy_buffer);
    for (ggml_tensor * host : all_experts) {
        ggml_tensor * copy = ggml_dup_tensor(cache.slot_ctx[0], host);
        copy->buffer = cache.dummy_buffer;
        copy->data   = base;
        cache.slot_copies[0].emplace(host, copy);
    }
}

void argus_expert_cache_unbind_dummy() {
    std::lock_guard<std::mutex> guard(cache_lock);
    cache.slot_copies[0].clear();
    if (cache.slot_ctx[0]) {
        ggml_free(cache.slot_ctx[0]);
        cache.slot_ctx[0] = nullptr;
    }
    if (cache.dummy_buffer) {
        ggml_backend_buffer_free(cache.dummy_buffer);
        cache.dummy_buffer = nullptr;
    }
}

void argus_expert_cache_shutdown() {
    argus_expert_cache_unload();
    ArgusP3Dma * dma_to_destroy = nullptr;
    {
        std::lock_guard<std::mutex> guard(cache_lock);
        dma_to_destroy = cache.dma;
        cache.dma = nullptr;
        if (cache.buffer) {
            ggml_backend_buffer_free(cache.buffer);
            cache.buffer = nullptr;
        }
        if (cache.buffer_slot1) {
            ggml_backend_buffer_free(cache.buffer_slot1);
            cache.buffer_slot1 = nullptr;
        }
        if (cache.dummy_buffer) {
            ggml_backend_buffer_free(cache.dummy_buffer);
            cache.dummy_buffer = nullptr;
        }
        for (int s = 0; s < 2; ++s) {
            cache.slot_copies[s].clear();
            if (cache.slot_ctx[s]) {
                ggml_free(cache.slot_ctx[s]);
                cache.slot_ctx[s] = nullptr;
            }
        }
        cache.bytes = 0;
        cache.dev = nullptr;
        cache.on_demand = false;
        cache.active_slot = 0;
        cache.active_buffers = 1;
        cache.p3_session_active = false;
        cache.sync_unrepack_buf.clear();
        cache.sync_unrepack_buf.shrink_to_fit();
    }
    if (dma_to_destroy) {
        argus_p3_dma_destroy(dma_to_destroy);
    }
}

ggml_tensor * argus_expert_tensor(ggml_tensor * tensor) {
    if (!tensor) { return tensor; }
    std::lock_guard<std::mutex> guard(cache_lock);
    const auto & copies = cache.slot_copies[cache.active_slot];
    const auto it = copies.find(tensor);
    return it == copies.end() ? tensor : it->second;
}
