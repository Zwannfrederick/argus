// P3 layer-major prefill: context-owned single/double-buffered device cache of host-resident experts,
// backed by a shared device-level pinned DMA pool (one 32 MiB bounce ring per physical device).
// Host RAM watchdog, GGUF page reclaim, and looped-MoE priority pinning live in argus_dynamic_ram.cpp.
#include "ggml_layer_prefill.h"
#include "argus_admission.h"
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
// Shared device-level DMA resource pool: one 32 MiB pinned host bounce ring + CUDA copy stream
// per physical GPU device, ref-counted across all ArgusP3Context instances on that device and
// leased exclusively for one active double-buffered P3 session at a time.
struct DeviceDmaSlot {
    ArgusP3Dma * dma = nullptr;
    size_t refs = 0;
    bool leased = false;
};

std::mutex dma_pool_lock;
std::unordered_map<ggml_backend_dev_t, DeviceDmaSlot> dma_pool;

void dma_pool_add_ref(ggml_backend_dev_t dev) {
    if (!dev) { return; }
    std::lock_guard<std::mutex> g(dma_pool_lock);
    dma_pool[dev].refs += 1;
}

ArgusP3Dma * dma_pool_try_lease(ggml_backend_dev_t dev) {
    if (!dev) { return nullptr; }
    std::lock_guard<std::mutex> g(dma_pool_lock);
    auto & slot = dma_pool[dev];
    if (slot.leased) { return nullptr; }
    if (!slot.dma) {
        slot.dma = argus_p3_dma_create();
        if (!slot.dma) { return nullptr; }
    }
    slot.leased = true;
    return slot.dma;
}

void dma_pool_unlease(ggml_backend_dev_t dev, ArgusP3Dma * dma) {
    if (!dev || !dma) { return; }
    argus_p3_dma_drain(dma);
    std::lock_guard<std::mutex> g(dma_pool_lock);
    auto it = dma_pool.find(dev);
    if (it != dma_pool.end() && it->second.dma == dma) {
        it->second.leased = false;
    }
}

void dma_pool_release_ref(ggml_backend_dev_t dev) {
    if (!dev) { return; }
    ArgusP3Dma * to_destroy = nullptr;
    {
        std::lock_guard<std::mutex> g(dma_pool_lock);
        auto it = dma_pool.find(dev);
        if (it == dma_pool.end()) { return; }
        if (it->second.refs > 0) { it->second.refs -= 1; }
        if (it->second.refs == 0 && !it->second.leased) {
            to_destroy = it->second.dma;
            dma_pool.erase(it);
        }
    }
    if (to_destroy) {
        argus_p3_dma_destroy(to_destroy);
    }
}

void dma_pool_shutdown_all() {
    std::vector<ArgusP3Dma *> to_destroy;
    {
        std::lock_guard<std::mutex> g(dma_pool_lock);
        for (auto & [dev, slot] : dma_pool) {
            (void) dev;
            if (slot.dma) {
                to_destroy.push_back(slot.dma);
                slot.dma = nullptr;
            }
        }
        dma_pool.clear();
    }
    for (ArgusP3Dma * d : to_destroy) {
        argus_p3_dma_drain(d);
        argus_p3_dma_destroy(d);
    }
}

std::atomic<uint64_t> stat_p3_engaged_calls{0};
std::atomic<bool> stat_moe_uses_cpu_repack{false};
} // namespace

// Context-owned P3 staging state (one per llama_context; no global singleton collision).
struct ArgusP3Context {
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
    bool p3_session_active = false;                            // reentrancy guard within this context only
    bool has_dma_ref = false;                                  // true while holding a refcount on dma_pool[dev]
    ArgusP3Dma * leased_dma = nullptr;                         // borrowed from dma_pool[dev] during active buf=2 pass
    std::vector<uint8_t> sync_unrepack_buf;                    // reusable 16 MiB staging buffer for 1-slot CPU_REPACK fallback
    ArgusConfig cfg;
    bool has_cfg = false;
    bool logged_single_fallback = false;
    bool logged_double_active = false;
    int n_moe_layers = 0;
    size_t buft_alignment = 256;
    ArgusP3AdmissionDecision last_admission;
    bool has_last_admission = false;

    ggml_backend_buffer_t slot0_buffer() const {
        return buffer ? buffer : argus_kv_arena(bytes);
    }

    ArgusConfig effective_cfg() const {
        return has_cfg ? cfg : argus_active_config();
    }

    void unload() {
        if (leased_dma) {
            dma_pool_unlease(dev, leased_dma);
            leased_dma = nullptr;
        }
        for (int s = 0; s < 2; ++s) {
            slot_copies[s].clear();
            if (slot_ctx[s]) {
                ggml_free(slot_ctx[s]);
                slot_ctx[s] = nullptr;
            }
        }
        active_slot = 0;
        active_buffers = 1;
        p3_session_active = false;
        if (buffer_slot1) {
            ggml_backend_buffer_free(buffer_slot1);
            buffer_slot1 = nullptr;
        }
        if (buffer && on_demand) {
            ggml_backend_buffer_free(buffer);
            buffer = nullptr;
        } else if (ggml_backend_buffer_t b = slot0_buffer()) {
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_ANY);
        }
    }

    void shutdown() {
        unload();
        if (buffer) {
            ggml_backend_buffer_free(buffer);
            buffer = nullptr;
        }
        if (buffer_slot1) {
            ggml_backend_buffer_free(buffer_slot1);
            buffer_slot1 = nullptr;
        }
        if (dummy_buffer) {
            ggml_backend_buffer_free(dummy_buffer);
            dummy_buffer = nullptr;
        }
        if (has_dma_ref && dev) {
            dma_pool_release_ref(dev);
            has_dma_ref = false;
        }
        bytes = 0;
        dev = nullptr;
        on_demand = false;
        active_slot = 0;
        active_buffers = 1;
        p3_session_active = false;
        logged_single_fallback = false;
        logged_double_active = false;
        n_moe_layers = 0;
        buft_alignment = 256;
        last_admission = {};
        has_last_admission = false;
        sync_unrepack_buf.clear();
        sync_unrepack_buf.shrink_to_fit();
    }

    ~ArgusP3Context() {
        shutdown();
    }
};

namespace {
// Fallback context used ONLY when standalone unit tests call argus_expert_cache_* outside a llama_context.
ArgusP3Context & fallback_p3_ctx() {
    static ArgusP3Context ctx;
    return ctx;
}

thread_local ArgusP3Context * tls_p3_ctx = nullptr;

inline ArgusP3Context & active_p3() {
    return tls_p3_ctx ? *tls_p3_ctx : fallback_p3_ctx();
}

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
} // namespace

std::shared_ptr<ArgusP3Context> argus_p3_context_create(const ArgusConfig * cfg) {
    auto ctx = std::make_shared<ArgusP3Context>();
    if (cfg) {
        ctx->cfg = *cfg;
        ctx->has_cfg = true;
    }
    return ctx;
}

ArgusP3ContextScope::ArgusP3ContextScope(ArgusP3Context * ctx) : prev(tls_p3_ctx) {
    tls_p3_ctx = ctx;
}

ArgusP3ContextScope::~ArgusP3ContextScope() {
    tls_p3_ctx = prev;
}

size_t argus_p3_dma_pool_device_count() {
    std::lock_guard<std::mutex> g(dma_pool_lock);
    return dma_pool.size();
}

bool argus_layer_prefill_requested() {
    if (const ArgusConfig * p = argus_active_config_ptr()) { return p->layer_prefill; }
    return argus_get_config().layer_prefill;
}

bool argus_p3_coalesce_enabled() {
    if (const ArgusConfig * p = argus_active_config_ptr()) { return argus_p3_coalesce_from_config(*p); }
    return argus_p3_coalesce_from_config(argus_get_config());
}

bool argus_moe_uses_cpu_repack() {
    return stat_moe_uses_cpu_repack.load(std::memory_order_relaxed);
}

uint64_t argus_p3_engaged_calls() {
    return stat_p3_engaged_calls.load(std::memory_order_relaxed);
}

bool argus_p3_last_admission_rejected(std::string * reason_out) {
    const ArgusP3Context & cache = active_p3();
    if (!cache.has_last_admission || cache.last_admission.plan != ARGUS_EXEC_PLAN_REJECT) {
        return false;
    }
    if (reason_out) {
        *reason_out = cache.last_admission.reason;
    }
    return true;
}

bool argus_p3_should_engage(uint32_t n_tokens_all, uint32_t n_ubatch,
                            int32_t k_active, int32_t k_default,
                            size_t hidden_staging_bytes, size_t ple_active_bytes) {
    ArgusP3Context & cache = active_p3();
    cache.has_last_admission = false;
    cache.last_admission = {};
    const ArgusConfig cfg = cache.effective_cfg();
    if (!cfg.layer_prefill) {
        return false;
    }
    if (!cache.bytes || !cache.dev) {
        if (cfg.p3_log && n_tokens_all >= 64) {
            std::fprintf(stderr, "ARGUS P3: skipped (cache not reserved; n_tokens=%u)\n", n_tokens_all);
        }
        return false;
    }
    if (cfg.p3_adaptive && n_tokens_all < 64) {
        return false;
    }
    const bool is_repack = stat_moe_uses_cpu_repack.load(std::memory_order_relaxed);
    const bool is_file_mapped = argus_moe_is_file_mapped();
    double residency = 1.0;
    if (is_file_mapped && !is_repack && argus_moe_active_layer_count() > 0) {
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

    // Live pre-execution VRAM + Host RAM + cgroup + PSI + benefit-vs-cost admission revalidation
    // executed BEFORE any KV/recurrent/kpool state mutation.
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(cache.dev, &free_vram, &total_vram);
    const ArgusBackendCaps bcaps = argus_backend_classify_dev(cache.dev);

    ArgusP3AdmissionInput adm_in{};
    adm_in.free_vram_bytes            = free_vram;
    adm_in.total_vram_bytes           = total_vram;
    adm_in.buft_alignment             = cache.buft_alignment;
    adm_in.configured_vram_margin     = cfg.vram_margin;
    adm_in.vram_margin_explicit       = cfg.margin_explicit;
    adm_in.p3_slot_bytes              = cache.bytes;
    adm_in.slot0_already_backed       = (cache.slot0_buffer() != nullptr);
    adm_in.slot1_already_backed       = (cache.buffer_slot1 != nullptr);
    adm_in.has_async_dma              = bcaps.has_async_p3_dma;
    adm_in.explicit_p3_buffers        = cfg.p3_buffers;
    adm_in.n_moe_layers               = cache.n_moe_layers > 0 ? cache.n_moe_layers : argus_moe_active_layer_count();
    adm_in.n_tokens                   = n_tokens_all;
    adm_in.n_ubatch                   = n_ubatch;
    adm_in.host_mem                   = argus_probe_host_memory();
    adm_in.explicit_ram_reserve_bytes = cfg.ram_reserve_explicit ? cfg.ram_reserve_bytes : 0;
    adm_in.moe_host_total_bytes       = argus_moe_total_host_bytes();
    adm_in.moe_is_file_mapped         = is_file_mapped;
    adm_in.moe_residency_frac         = residency;
    adm_in.ple_active_bytes           = ple_active_bytes;
    adm_in.hidden_state_staging_bytes = hidden_staging_bytes;
    adm_in.pinned_dma_bytes           = size_t(32) << 20;
    adm_in.temp_unrepack_bytes        = is_repack ? (size_t(16) << 20) : 0;

    const ArgusP3AdmissionDecision dec = argus_evaluate_p3_admission(adm_in);
    cache.last_admission     = dec;
    cache.has_last_admission = true;

    if (dec.plan == ARGUS_EXEC_PLAN_REJECT) {
        std::fprintf(stderr,
                     "ARGUS P3 REJECT (%s): free_vram=%.1f MiB (floor=%.1f MiB), eff_ram=%.1f MiB (reserve=%.1f MiB, need=%.1f MiB); aborting before state mutation\n",
                     dec.reason.c_str(),
                     free_vram / 1048576.0, dec.vram_floor_bytes / 1048576.0,
                     dec.ram_effective_avail / 1048576.0, dec.ram_os_reserve / 1048576.0,
                     dec.ram_required_bytes / 1048576.0);
        return false;
    }
    if (dec.plan == ARGUS_EXEC_PLAN_BATCH_MAJOR) {
        if (cfg.p3_log && n_tokens_all >= 64) {
            std::fprintf(stderr,
                         "ARGUS P3: batch-major fallback (%s; n_tokens=%u, slot=%.1f MiB, free_vram=%.1f MiB, vram_floor=%.1f MiB, eff_ram=%.1f MiB, psi=%.1f/%.1f)\n",
                         dec.reason.c_str(), n_tokens_all, cache.bytes / 1048576.0,
                         free_vram / 1048576.0, dec.vram_floor_bytes / 1048576.0,
                         dec.ram_effective_avail / 1048576.0,
                         adm_in.host_mem.psi_some_avg10, adm_in.host_mem.psi_full_avg10);
        }
        return false;
    }

    stat_p3_engaged_calls.fetch_add(1, std::memory_order_relaxed);
    auto & tel = argus_telemetry_state();
    tel.p3_calls.fetch_add(1, std::memory_order_relaxed);
    tel.p3_tokens_total.fetch_add(n_tokens_all, std::memory_order_relaxed);
    if (cfg.p3_log) {
        std::fprintf(stderr,
                     "ARGUS P3: batch engaged (%s, bufs=%d, n_tokens=%u, ubatch=%u, min_tok=%u, k=%d/%d, policy=%s, residency=%.0f%%, free_vram=%.1f MiB, vram_floor=%.1f MiB, eff_ram=%.1f MiB)\n",
                     dec.reason.c_str(), dec.admitted_buffers, n_tokens_all, n_ubatch, eff_min,
                     k_active > 0 ? k_active : k_default, k_default,
                     policy, residency * 100.0,
                     free_vram / 1048576.0, dec.vram_floor_bytes / 1048576.0,
                     dec.ram_effective_avail / 1048576.0);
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
    ArgusP3Context & cache = active_p3();
    const size_t bytes = argus_expert_cache_bytes(model_tensors, n_layer, dev);
    if (cache.bytes) {
        if (cache.p3_session_active || cache.dev != dev || (bytes > 0 && bytes != cache.bytes)) {
            std::fprintf(stderr,
                         "ARGUS P3 ERROR: context expert cache already reserved (%.1f MiB, dev=%p, active=%d); "
                         "refusing mismatched reservation (%.1f MiB, dev=%p).\n",
                         cache.bytes / 1048576.0, static_cast<void *>(cache.dev), cache.p3_session_active ? 1 : 0,
                         bytes / 1048576.0, static_cast<void *>(dev));
            return false;
        }
        return true;
    }
    if (!bytes) { return false; }
    bool any_repack = false;
    int moe_layer_cnt = 0;
    for (int layer = 0; layer < n_layer; ++layer) {
        const auto exps = argus_layer_experts(model_tensors, layer);
        if (!exps.empty()) { ++moe_layer_cnt; }
        for (ggml_tensor * t : exps) {
            if (!any_repack && detect_repack_kind(t) != argus_unrepack_none) {
                any_repack = true;
            }
        }
    }
    cache.n_moe_layers = moe_layer_cnt;
    cache.buft_alignment = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(dev));
    stat_moe_uses_cpu_repack.store(any_repack, std::memory_order_relaxed);
    if (&cache == &fallback_p3_ctx()) {
        static std::once_flag p3_atexit_once;
        std::call_once(p3_atexit_once, [] {
            std::atexit([] {
                fallback_p3_ctx().shutdown();
                dma_pool_shutdown_all();
            });
        });
    }
    cache.dev = dev;
    if (!cache.has_dma_ref) {
        dma_pool_add_ref(dev);
        cache.has_dma_ref = true;
    }
    auto & tel = argus_telemetry_state();
    if (argus_kv_arena(bytes)) {  // VRAM shared by phase: experts during prefill, KV mirrors during decode
        cache.bytes = bytes;
        cache.on_demand = false;
        tel.p3_arena_bytes.store(bytes, std::memory_order_relaxed);
        tel.p3_ready.store(true, std::memory_order_relaxed);
        std::fprintf(stderr, "ARGUS P3: layer-major prefill, %.1f MiB expert cache sharing the KV mirrors' memory\n", bytes / 1048576.0);
        return true;
    }
    const ArgusConfig cfg = cache.effective_cfg();
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(dev, &free_vram, &total_vram);
    const size_t transient_floor = argus_dynamic_vram_floor(
        free_vram, total_vram, cache.buft_alignment, 1, cfg.vram_margin, cfg.margin_explicit);
    if (cfg.vram_auto && total_vram > 0) {
        if (free_vram < bytes + transient_floor) {
            std::fprintf(stderr, "ARGUS P3: preserving %.1f MiB dynamic VRAM floor (free %.1f MiB, need %.1f MiB): batch-major prefill\n",
                         transient_floor / 1048576.0, free_vram / 1048576.0, (bytes + transient_floor) / 1048576.0);
            dma_pool_release_ref(dev);
            cache.has_dma_ref = false;
            cache.dev = nullptr;
            return false;
        }
        cache.bytes = bytes;
        cache.on_demand = true;
        tel.p3_arena_bytes.store(bytes, std::memory_order_relaxed);
        tel.p3_ready.store(true, std::memory_order_relaxed);
        std::fprintf(stderr, "ARGUS P3: layer-major prefill, %.1f MiB on-demand expert cache (dynamic floor %.1f MiB)\n",
                     bytes / 1048576.0, transient_floor / 1048576.0);
        return true;
    }
    cache.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), bytes);
    if (!cache.buffer) {
        std::fprintf(stderr, "ARGUS P3: no device memory for a %.1f MiB expert cache: batch-major prefill\n", bytes / 1048576.0);
        dma_pool_release_ref(dev);
        cache.has_dma_ref = false;
        cache.dev = nullptr;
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
    ArgusP3Context & cache = active_p3();
    if (!cache.bytes) { return false; }
    if (cache.buffer || argus_kv_arena(cache.bytes)) { return true; }
    if (cache.on_demand && cache.dev) {
        size_t free_vram = 0, total_vram = 0;
        ggml_backend_dev_memory(cache.dev, &free_vram, &total_vram);
        const ArgusConfig cfg = cache.effective_cfg();
        const size_t floor = argus_dynamic_vram_floor(
            free_vram, total_vram, cache.buft_alignment, 1, cfg.vram_margin, cfg.margin_explicit);
        return total_vram == 0 || free_vram >= cache.bytes + floor;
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
    ArgusP3Context & cache = active_p3();
    if (cache.p3_session_active) {
        std::fprintf(stderr, "ARGUS P3 ERROR: reentrant P3 prefill on the same context\n");
        return 0;
    }
    auto & tel = argus_telemetry_state();
    cache.p3_session_active = true;
    cache.active_slot = 0;
    cache.active_buffers = 1;
    tel.p3_buffers_active.store(1, std::memory_order_relaxed);

    const ArgusConfig cfg = cache.effective_cfg();
    if (!cache.bytes || !cache.dev || !compute_backend) {
        cache.p3_session_active = false;
        tel.p3_buffers_active.store(0, std::memory_order_relaxed);
        return 0;
    }
    // Final live VRAM revalidation right before allocation (guards concurrent contexts & runtime changes).
    if (!cache.buffer && cache.on_demand && !argus_kv_arena(cache.bytes)) {
        size_t free0 = 0, total0 = 0;
        ggml_backend_dev_memory(cache.dev, &free0, &total0);
        const size_t floor0 = argus_dynamic_vram_floor(
            free0, total0, cache.buft_alignment, 1, cfg.vram_margin, cfg.margin_explicit);
        const size_t need0 = cache.bytes + floor0;
        if (total0 > 0 && free0 < need0) {
            std::fprintf(stderr, "ARGUS P3: batch-major fallback (free %.1f MiB < slot0+floor %.1f MiB)\n",
                         free0 / 1048576.0, need0 / 1048576.0);
            cache.p3_session_active = false;
            tel.p3_buffers_active.store(0, std::memory_order_relaxed);
            return 0;
        }
        cache.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(cache.dev), cache.bytes);
    }
    if (!cache.slot0_buffer()) {
        std::fprintf(stderr, "ARGUS P3: slot0 allocation failed (%.1f MiB); falling back to batch-major prefill\n",
                     cache.bytes / 1048576.0);
        cache.p3_session_active = false;
        tel.p3_buffers_active.store(0, std::memory_order_relaxed);
        return 0;
    }
    if (cfg.p3_buffers == 1 || (cache.has_last_admission && cache.last_admission.admitted_buffers < 2)) {
        return 1;
    }

    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(cache.dev, &free_vram, &total_vram);
    const size_t floor2 = argus_dynamic_vram_floor(
        free_vram, total_vram, cache.buft_alignment, 2, cfg.vram_margin, cfg.margin_explicit);
    const size_t needed = cache.bytes + floor2;
    if (total_vram > 0 && free_vram < needed) {
        if (!cache.logged_single_fallback) {
            cache.logged_single_fallback = true;
            std::fprintf(stderr, "ARGUS P3: single-buffer fallback (free %.1f MiB < slot1+floor %.1f MiB)\n",
                         free_vram / 1048576.0, needed / 1048576.0);
        }
        return 1;
    }

    // Lease the shared device-level DMA engine before committing slot 1 VRAM; if another
    // concurrent context already holds the device copy engine, degrade cleanly to buf=1.
    ArgusP3Dma * dma = dma_pool_try_lease(cache.dev);
    if (!dma) {
        if (!cache.logged_single_fallback) {
            cache.logged_single_fallback = true;
            std::fprintf(stderr, "ARGUS P3: single-buffer fallback (shared device DMA pool busy on concurrent context)\n");
        }
        return 1;
    }

    if (!cache.buffer_slot1) {
        cache.buffer_slot1 = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(cache.dev), cache.bytes);
        if (!cache.buffer_slot1) {
            dma_pool_unlease(cache.dev, dma);
            return 1;
        }
    }
    cache.leased_dma = dma;
    ggml_backend_buffer_set_usage(cache.slot0_buffer(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(cache.buffer_slot1, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    cache.active_buffers = 2;
    tel.p3_buffers_active.store(2, std::memory_order_relaxed);
    if (!cache.logged_double_active) {
        cache.logged_double_active = true;
        std::fprintf(stderr, "ARGUS P3: double-buffered async DMA active (2 x %.1f MiB, slot1 on-demand)\n",
                     cache.bytes / 1048576.0);
    }
    return 2;
}

void argus_expert_cache_prefetch_async(const std::vector<ggml_tensor *> & experts, int layer_idx, int slot) {
    if (slot < 0 || slot > 1) { return; }
    ArgusP3Context & cache = active_p3();
    if (cache.slot_ctx[slot]) {
        ggml_free(cache.slot_ctx[slot]);
        cache.slot_ctx[slot] = nullptr;
    }
    cache.slot_copies[slot].clear();
    ArgusP3Dma * dma = cache.leased_dma;
    if (!dma) { return; }

    std::vector<ArgusP3UploadItem> items;
    bool release_overflow = false;
    if (!experts.empty()) {
        ggml_backend_buffer_t buffer = (slot == 0) ? cache.slot0_buffer() : cache.buffer_slot1;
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
    if (layer_idx > 0 && !items.empty()) {
        argus_telemetry_state().p3_dma_overlapped_layers.fetch_add(1, std::memory_order_relaxed);
    }
    argus_p3_dma_submit(dma, slot, layer_idx, items.data(), items.size(), release_overflow, p3_post_copy_host_advise);
}

void argus_expert_cache_activate_slot(int slot, ggml_backend_t compute_backend) {
    if (slot < 0 || slot > 1) { return; }
    ArgusP3Context & cache = active_p3();
    if (cache.leased_dma) {
        argus_p3_dma_wait_slot(cache.leased_dma, slot, compute_backend);
    }
    cache.active_slot = slot;
}

void argus_expert_cache_mark_slot_done(int slot, ggml_backend_t compute_backend) {
    if (slot < 0 || slot > 1) { return; }
    ArgusP3Context & cache = active_p3();
    if (cache.leased_dma) {
        argus_p3_dma_mark_compute_done(cache.leased_dma, slot, compute_backend);
    }
}

void argus_expert_cache_dma_pause(bool pause) {
    ArgusP3Context & cache = active_p3();
    if (cache.leased_dma) {
        argus_p3_dma_set_yield(cache.leased_dma, pause);
    }
}

void argus_expert_cache_load(const std::vector<ggml_tensor *> & experts, int layer_idx) {
    ArgusP3Context & cache = active_p3();
    cache.active_slot = 0;
    if (cache.slot_ctx[0]) { ggml_free(cache.slot_ctx[0]); cache.slot_ctx[0] = nullptr; }
    cache.slot_copies[0].clear();
    if (experts.empty()) { return; }
    if (!cache.buffer && cache.on_demand && cache.dev && !argus_kv_arena(cache.bytes)) {
        cache.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(cache.dev), cache.bytes);
    }
    ggml_backend_buffer_t buffer = cache.slot0_buffer();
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
    active_p3().unload();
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
    ArgusP3Context & cache = active_p3();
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
    ArgusP3Context & cache = active_p3();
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
    active_p3().shutdown();
}

ggml_tensor * argus_expert_tensor(ggml_tensor * tensor) {
    if (!tensor) { return tensor; }
    // Lock-free context-local lookup on the graph build hot path.
    const ArgusP3Context & cache = active_p3();
    const auto & copies = cache.slot_copies[cache.active_slot];
    const auto it = copies.find(tensor);
    return it == copies.end() ? tensor : it->second;
}
