// v0.8 KV tiers over llama.cpp's own KV cache: registry of device mirrors, their writes and
// refreshes, and the split decode graph (see ggml_kv_tiers.h).
#include "ggml_kv_tiers.h"
#include "ggml_decode_attention.h"
#include "argus_backend.h"
#include "argus_config.h"
#include "argus_hea_planner.h"
#include "argus_telemetry.h"
#if defined(ARGUS_CUDA) || defined(ARGUS_HIP)
#include "ggml_split_attention.h"
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
// Device memory of the mirrors allocated together; freed with the last of them.
struct Allocation {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    Allocation() = default;
    Allocation(const Allocation &) = delete;
    Allocation & operator=(const Allocation &) = delete;
    ~Allocation() {
        if (buffer) {
            ggml_backend_buffer_free(buffer);
            buffer = nullptr;
        }
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
    }
};

struct Entry {
    ggml_backend_dev_t dev;
    ggml_tensor * device = nullptr; // null until argus_kv_allocate_mirrors gives it a mirror
    int64_t cells = 0;
    int64_t active_cells = 0;       // high-water mark of populated KV cells for minimal P3 re-attach copy
    std::shared_ptr<Allocation> allocation;
};

struct Mirror {
    ggml_tensor * device;
    int64_t cells;
};
} // namespace

struct ArgusKvContext {
    std::mutex lock;
    bool detached = false;
    std::weak_ptr<Allocation> arena;
    std::unordered_map<const ggml_tensor *, Entry> registry;
    ArgusConfig cfg;
    bool has_cfg = false;

    void shutdown() {
        std::vector<std::shared_ptr<Allocation>> to_free;
        {
            std::lock_guard<std::mutex> guard(lock);
            to_free.reserve(registry.size());
            for (auto & [host, entry] : registry) {
                (void) host;
                if (entry.allocation) {
                    to_free.push_back(std::move(entry.allocation));
                }
                entry.device = nullptr;
                entry.cells = 0;
                entry.active_cells = 0;
            }
            registry.clear();
            arena.reset();
            detached = false;
        }
        to_free.clear();
    }

    ~ArgusKvContext() {
        shutdown();
    }
};

namespace {
std::shared_ptr<ArgusKvContext> & fallback_kv_ctx_holder() {
    static std::shared_ptr<ArgusKvContext> holder = std::make_shared<ArgusKvContext>();
    return holder;
}

thread_local ArgusKvContext * tls_kv_ctx = nullptr;

// Cold-path reverse owner index so out-of-scope llama_memory_clear / seq_rm calls
// can still find the exact owning context for a host KV tensor.
std::mutex owner_map_lock;
std::unordered_map<const ggml_tensor *, std::weak_ptr<ArgusKvContext>> owner_map;

ArgusKvContext * active_kv_ctx() {
    return tls_kv_ctx ? tls_kv_ctx : fallback_kv_ctx_holder().get();
}

std::shared_ptr<ArgusKvContext> active_kv_ctx_shared_for_register() {
    if (!tls_kv_ctx) {
        return fallback_kv_ctx_holder();
    }
    return nullptr;
}

std::mutex ctx_live_lock;
std::unordered_map<ArgusKvContext *, std::weak_ptr<ArgusKvContext>> ctx_live_map;

std::shared_ptr<ArgusKvContext> lock_active_kv_shared() {
    ArgusKvContext * cur = active_kv_ctx();
    if (cur == fallback_kv_ctx_holder().get()) {
        return fallback_kv_ctx_holder();
    }
    std::lock_guard<std::mutex> g(ctx_live_lock);
    auto it = ctx_live_map.find(cur);
    return it == ctx_live_map.end() ? nullptr : it->second.lock();
}

std::shared_ptr<ArgusKvContext> owner_for_tensor(const ggml_tensor * base) {
    if (tls_kv_ctx) {
        std::lock_guard<std::mutex> guard(tls_kv_ctx->lock);
        if (tls_kv_ctx->registry.find(base) != tls_kv_ctx->registry.end()) {
            return lock_active_kv_shared();
        }
    }
    std::lock_guard<std::mutex> g(owner_map_lock);
    auto it = owner_map.find(base);
    return it == owner_map.end() ? nullptr : it->second.lock();
}

ArgusConfig kv_cfg_of(const ArgusKvContext * kctx) {
    if (kctx && kctx->has_cfg) { return kctx->cfg; }
    return argus_active_config();
}

// A Q8_0 / Q4_0 host is mirrored in its own blocks (the GPU kernels dequantize while loading their
// tile, bit-identical to an F16 mirror of the same values) at a fraction of F16's VRAM. F16 stays
// for F16 hosts and under ARGUS_KV_MIRROR_F16=1, the A/B reference.
ggml_type mirror_type_for(const ggml_tensor * host) {
    static const bool force_f16 = [] {
        const char * v = std::getenv("ARGUS_KV_MIRROR_F16");
        return v && v[0] == '1';
    }();
    const bool quant = host->type == GGML_TYPE_Q8_0 || host->type == GGML_TYPE_Q4_0;
    return quant && !force_f16 ? host->type : GGML_TYPE_F16;
}

// Copy `cells` rows from `host` (F16, Q8_0, or Q4_0) into `device` (the host's type, or F16).
void sync_mirror_from_host(const ggml_tensor * host, ggml_tensor * device, int64_t cells) {
    if (cells <= 0 || !host || !device) { return; }
    if (host->type == device->type) {
        ggml_backend_tensor_set(device, host->data, 0, static_cast<size_t>(cells) * host->nb[1]);
        return;
    }
#if defined(ARGUS_CUDA) || defined(ARGUS_HIP)
    if (argus_cuda_sync_mirror_from_host(host, device, cells)) { return; }
#endif
    const int64_t ne0 = host->ne[0], total = cells * ne0;
    std::vector<float> tmp_f32(total);
    std::vector<ggml_fp16_t> tmp_f16(total);
    const auto to_float = ggml_get_type_traits(host->type)->to_float;
    if (!to_float) { throw std::runtime_error("ARGUS KV mirror: host type has no to_float conversion"); }
    for (int64_t c = 0; c < cells; ++c) {
        const char * src = static_cast<const char *>(host->data) + c * host->nb[1];
        to_float(src, tmp_f32.data() + c * ne0, ne0);
    }
    ggml_fp32_to_fp16_row(tmp_f32.data(), tmp_f16.data(), total);
    ggml_backend_tensor_set(device, tmp_f16.data(), 0, total * sizeof(ggml_fp16_t));
}

// Entries keep their mirror while the cache that registered them lives, so the copy is enough.
bool find(ArgusKvContext * kctx, const ggml_tensor * host, Mirror & mirror) {
    std::lock_guard<std::mutex> guard(kctx->lock);
    const auto it = kctx->registry.find(host);
    if (kctx->detached || it == kctx->registry.end() || !it->second.device) { return false; }
    mirror = {it->second.device, it->second.cells};
    return true;
}

// Rows outside the mirror land on its scratch row (row `cells`).
void clamp_rows(ggml_tensor * dst, int ith, int, void * userdata) {
    if (ith != 0) { return; }
    const auto cells = static_cast<int64_t>(reinterpret_cast<intptr_t>(userdata));
    const ggml_tensor * indices = dst->src[0];
    auto * out = static_cast<int64_t *>(dst->data);
    for (int64_t i = 0; i < indices->ne[0]; ++i) {
        const int64_t row = indices->type == GGML_TYPE_I64 ? static_cast<const int64_t *>(indices->data)[i]
                                                           : static_cast<const int32_t *>(indices->data)[i];
        out[i] = std::min(row, cells);
    }
}

// Owned by the cache that registered the tensor; holds weak_ptr so teardown order with
// ArgusKvContext is always safe (zero UAF even if context shuts down before memory resets).
struct Registration {
    Registration(const ggml_tensor * tensor, std::weak_ptr<ArgusKvContext> owner)
        : host(tensor), owner(std::move(owner)) {}
    Registration(const Registration &) = delete;
    Registration & operator=(const Registration &) = delete;
    const ggml_tensor * host;
    std::weak_ptr<ArgusKvContext> owner;
    ~Registration() {
        {
            std::lock_guard<std::mutex> g(owner_map_lock);
            owner_map.erase(host);
        }
        if (auto kctx = owner.lock()) {
            std::lock_guard<std::mutex> guard(kctx->lock);
            kctx->registry.erase(host);
        }
    }
};

// Mirrors for the entries of one device that have none yet, `cells` rows each (fewer for a
// shorter tensor), filled from the host, in one arena of at least `shared` bytes (for what
// borrows the memory while the mirrors are detached). False if the device cannot allocate it.
bool allocate(ArgusKvContext * kctx, ggml_backend_dev_t dev,
              std::vector<std::pair<const ggml_tensor *, Entry *>> & pending, int64_t cells, size_t shared) {
    auto allocation = std::make_shared<Allocation>();
    allocation->ctx = ggml_init({ggml_tensor_overhead() * pending.size(), nullptr, true});
    if (!allocation->ctx) { return false; }
    ggml_backend_buffer_type_t type = ggml_backend_dev_buffer_type(dev);
    const size_t alignment = ggml_backend_buft_get_alignment(type);
    std::vector<ggml_tensor *> mirrors;
    std::vector<size_t> offsets;
    size_t size = 0;
    for (const auto & [host, entry] : pending) {
        ggml_tensor * mirror = ggml_new_tensor_2d(allocation->ctx, mirror_type_for(host), host->ne[0],
                                                  std::min(cells, host->ne[1]) + 1);
        ggml_format_name(mirror, "argus_mirror_%s", host->name);
        mirrors.push_back(mirror);
        offsets.push_back(size);
        // The device may pad a quantized tensor (CUDA pads rows to 512 elements): ask it.
        size += (ggml_backend_buft_get_alloc_size(type, mirror) + alignment - 1) / alignment * alignment;
    }
    allocation->buffer = ggml_backend_buft_alloc_buffer(type, std::max(size, shared));
    if (!allocation->buffer) { return false; }
    if (kctx == fallback_kv_ctx_holder().get()) {
        static std::once_flag shutdown_atexit_once;
        std::call_once(shutdown_atexit_once, [] { std::atexit(argus_kv_shutdown); });
    }
    char * base = static_cast<char *>(ggml_backend_buffer_get_base(allocation->buffer));
    for (size_t i = 0; i < mirrors.size(); ++i) {
        if (ggml_backend_tensor_alloc(allocation->buffer, mirrors[i], base + offsets[i]) != GGML_STATUS_SUCCESS) { return false; }
    }
    ggml_backend_buffer_clear(allocation->buffer, 0);
    kctx->arena = allocation;
    for (size_t i = 0; i < pending.size(); ++i) {
        const ggml_tensor * host = pending[i].first;
        Entry & entry = *pending[i].second;
        entry.device = mirrors[i];
        entry.cells = mirrors[i]->ne[1] - 1;
        entry.allocation = allocation;
        sync_mirror_from_host(host, entry.device, entry.cells);
    }
    return true;
}
} // namespace

std::shared_ptr<ArgusKvContext> argus_kv_context_create(const ArgusConfig * cfg) {
    auto sp = std::make_shared<ArgusKvContext>();
    if (cfg) {
        sp->cfg = *cfg;
        sp->has_cfg = true;
    }
    {
        std::lock_guard<std::mutex> g(ctx_live_lock);
        ctx_live_map[sp.get()] = sp;
    }
    return sp;
}

void argus_kv_context_shutdown(const std::shared_ptr<ArgusKvContext> & ctx) {
    if (!ctx) { return; }
    {
        std::lock_guard<std::mutex> g(ctx_live_lock);
        ctx_live_map.erase(ctx.get());
    }
    ctx->shutdown();
}

ArgusKvContextScope::ArgusKvContextScope(ArgusKvContext * ctx) : prev(tls_kv_ctx) {
    tls_kv_ctx = ctx;
}
ArgusKvContextScope::ArgusKvContextScope(const std::shared_ptr<ArgusKvContext> & ctx) : prev(tls_kv_ctx) {
    tls_kv_ctx = ctx.get();
}
ArgusKvContextScope::~ArgusKvContextScope() {
    tls_kv_ctx = prev;
}

bool argus_kv_tiers_requested() {
    if (const ArgusConfig * p = argus_active_config_ptr()) {
        return p->vram_auto || p->vram_bytes > 0;
    }
    const ArgusConfig cfg = argus_get_config();
    return cfg.vram_auto || cfg.vram_bytes > 0;
}

std::shared_ptr<void> argus_kv_register(const ggml_tensor * host, ggml_backend_dev_t dev) {
    if (!host || !dev || host->ne[2] != 1 || host->nb[1] != ggml_row_size(host->type, host->ne[0])) {
        throw std::invalid_argument("ARGUS KV tiers need a single-stream KV tensor with packed rows");
    }
    auto owner = lock_active_kv_shared();
    if (!owner) { owner = fallback_kv_ctx_holder(); }
    {
        std::lock_guard<std::mutex> guard(owner->lock);
        if (!owner->registry.emplace(host, Entry{dev, nullptr, 0, 0, nullptr}).second) {
            throw std::logic_error("ARGUS KV tensor registered twice");
        }
    }
    {
        std::lock_guard<std::mutex> g(owner_map_lock);
        owner_map[host] = owner;
    }
    return std::make_shared<Registration>(host, owner);
}

void argus_kv_allocate_mirrors(size_t shared_bytes) {
    ArgusKvContext * kctx = active_kv_ctx();
    std::lock_guard<std::mutex> guard(kctx->lock);
    const ArgusConfig cfg = kv_cfg_of(kctx);
    std::unordered_map<ggml_backend_dev_t, std::vector<std::pair<const ggml_tensor *, Entry *>>> pending;
    std::unordered_map<ggml_backend_dev_t, size_t> mirrored;
    for (auto & [host, entry] : kctx->registry) {
        if (entry.device) { mirrored[entry.dev] += ggml_nbytes(entry.device); }
        else { pending[entry.dev].emplace_back(host, &entry); }
    }
    for (auto & [dev, entries] : pending) {
        if (argus_backend_is_uma(dev)) {
            std::fprintf(stderr, "ARGUS KV tiers: skipping device mirror on unified-memory (UMA) GPU\n");
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        ggml_context * probe_ctx = ggml_init({ggml_tensor_overhead() * entries.size(), nullptr, true});
        size_t bytes_per_cell = 0;
        size_t fixed_overhead = 0;
        int64_t longest = 0;
        for (const auto & [host, entry] : entries) {
            const ggml_type mtype = mirror_type_for(host);
            const size_t row_bytes = ggml_row_size(mtype, host->ne[0]);
            bytes_per_cell += row_bytes;
            size_t trailing_pad = 0;
            if (probe_ctx) {
                ggml_tensor * probe = ggml_new_tensor_2d(probe_ctx, mtype, host->ne[0], 1);
                const size_t alloc_1 = ggml_backend_buft_get_alloc_size(buft, probe);
                if (alloc_1 > row_bytes) { trailing_pad = alloc_1 - row_bytes; }
            }
            fixed_overhead += row_bytes + trailing_pad + alignment;
            longest = std::max(longest, host->ne[1]);
        }
        if (probe_ctx) { ggml_free(probe_ctx); }
        const size_t full_kv_bytes = static_cast<size_t>(longest) * bytes_per_cell + fixed_overhead;
        size_t budget = 0;
        if (cfg.vram_auto) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            budget = argus_plan_vram_budget(free, shared_bytes, cfg, full_kv_bytes, total, alignment);
        } else {
            const size_t limit = cfg.vram_bytes;
            budget = limit > mirrored[dev] ? limit - mirrored[dev] : 0;
        }
        const size_t usable_for_cells = budget > fixed_overhead ? budget - fixed_overhead : 0;
        const int64_t fit = static_cast<int64_t>(usable_for_cells / bytes_per_cell);
        const int64_t cells = fit >= longest ? longest : std::max<int64_t>(0, fit / 256 * 256);
        const size_t shared = shared_bytes <= budget ? shared_bytes : 0;
        auto & tel = argus_telemetry_state();
        tel.kv_total_cells.store(static_cast<uint64_t>(longest), std::memory_order_relaxed);
        tel.kv_budget_bytes.store(budget, std::memory_order_relaxed);
        if (cells <= 0 || !allocate(kctx, dev, entries, cells, shared)) {
            tel.kv_mirror_cells.store(0, std::memory_order_relaxed);
            tel.kv_mirror_bytes.store(0, std::memory_order_relaxed);
            std::fprintf(stderr, "ARGUS KV tiers: no device mirror (budget %.1f MiB): host KV and K1 only\n",
                         budget / 1048576.0);
            continue;
        }
        tel.kv_mirror_cells.store(static_cast<uint64_t>(cells), std::memory_order_relaxed);
        tel.kv_mirror_bytes.store(static_cast<uint64_t>(cells) * bytes_per_cell, std::memory_order_relaxed);
        std::fprintf(stderr, "ARGUS KV tiers: cells [0, %lld) of %lld mirrored in device memory (%.1f MiB, budget %.1f MiB%s)\n",
                     (long long) cells, (long long) longest, cells * double(bytes_per_cell) / 1048576.0,
                     budget / 1048576.0, cfg.vram_auto ? ", auto" : "");
    }
}

ggml_backend_buffer_t argus_kv_arena(size_t bytes) {
    ArgusKvContext * kctx = active_kv_ctx();
    std::lock_guard<std::mutex> guard(kctx->lock);
    const auto allocation = kctx->arena.lock();
    return allocation && ggml_backend_buffer_get_size(allocation->buffer) >= bytes ? allocation->buffer : nullptr;
}

void argus_kv_mirrors_detach() {
    ArgusKvContext * kctx = active_kv_ctx();
    std::lock_guard<std::mutex> guard(kctx->lock);
    kctx->detached = true;
}

void argus_kv_shutdown() {
    ArgusKvContext * kctx = active_kv_ctx();
    kctx->shutdown();
}

void argus_kv_mirrors_attach() {
    ArgusKvContext * kctx = active_kv_ctx();
    struct SyncItem {
        const ggml_tensor * host;
        ggml_tensor * device;
        int64_t cells;
    };
    std::vector<SyncItem> mirrors;
    {
        std::lock_guard<std::mutex> guard(kctx->lock);
        if (!kctx->detached) { return; }
        kctx->detached = false;
        for (const auto & [host, entry] : kctx->registry) {
            if (entry.device) {
                const int64_t n_sync = std::min(entry.cells, entry.active_cells);
                if (n_sync > 0) {
                    mirrors.push_back({host, entry.device, n_sync});
                }
            }
        }
    }
    for (const auto & item : mirrors) {
        sync_mirror_from_host(item.host, item.device, item.cells);
    }
}

ggml_backend_buffer_type_t argus_kv_host_buffer_type() {
    ggml_backend_dev_t dev = argus_backend_find_primary_gpu();
    if (dev) {
        if (ggml_backend_buffer_type_t host_buft = argus_backend_host_buffer_type(dev)) {
            return host_buft;
        }
    }
#if defined(ARGUS_CUDA) || defined(ARGUS_HIP)
    return ggml_backend_cuda_host_buffer_type();
#else
    return nullptr;
#endif
}

ggml_tensor * argus_kv_append(ggml_context * ctx, ggml_tensor * host, ggml_tensor * rows, ggml_tensor * indices,
                              int64_t n_kv, int64_t min_idx) {
    ArgusKvContext * kctx = active_kv_ctx();
    Mirror mirror;
    {
        std::lock_guard<std::mutex> guard(kctx->lock);
        const auto it = kctx->registry.find(host);
        if (it == kctx->registry.end() || !it->second.device) { return nullptr; }
        if (n_kv > 0) {
            it->second.active_cells = std::max(it->second.active_cells, std::min(it->second.cells, n_kv));
        } else {
            it->second.active_cells = it->second.cells;
        }
        if (kctx->detached) { return nullptr; }
        mirror = {it->second.device, it->second.cells};
    }
#if defined(ARGUS_CUDA) || defined(ARGUS_HIP)
    const ArgusConfig cfg = kv_cfg_of(kctx);
    const bool decode_batch = rows->ne[1] <= cfg.k1_max_tokens;
    const bool mirror_prefill = cfg.prefill_on_gpu && n_kv > 0 && n_kv <= mirror.cells;
    if (host->buffer && ggml_backend_buffer_get_type(host->buffer) == ggml_backend_cuda_host_buffer_type() &&
        (decode_batch || mirror_prefill)) {
        if (ggml_tensor * appended = argus_ggml_cuda_tier_append(ctx, mirror.device, rows, indices, host)) { return appended; }
    }
#else
    (void) n_kv;
#endif
    ggml_tensor * stored = ggml_set_rows(ctx, host, rows, indices);
    if (min_idx >= mirror.cells) { return stored; }
    if (indices->type != GGML_TYPE_I64 && indices->type != GGML_TYPE_I32) {
        throw std::runtime_error("ARGUS KV mirror: unsupported row index type");
    }
    ggml_tensor * args[] = {indices, stored};
    ggml_tensor * clamped = ggml_custom_4d(ctx, GGML_TYPE_I64, indices->ne[0], 1, 1, 1, args, 2, clamp_rows, 1,
                                           reinterpret_cast<void *>(static_cast<intptr_t>(mirror.cells)));
    return ggml_set_rows(ctx, mirror.device, rows, clamped);
}

bool argus_kv_prefill_mirror_views(ggml_context * ctx, const ggml_tensor * q, ggml_tensor * & k, ggml_tensor * & v,
                                   bool unsupported_features) {
    ArgusKvContext * kctx = active_kv_ctx();
    const ArgusConfig cfg = kv_cfg_of(kctx);
    Mirror keys, values;
    if (unsupported_features || !cfg.prefill_on_gpu || q->ne[2] <= cfg.k1_max_tokens ||
        !k || !v || !k->view_src || !v->view_src || k->view_offs != 0 || v->view_offs != 0 ||
        k->ne[3] != 1 || v->ne[3] != 1 || !find(kctx, k->view_src, keys) || !find(kctx, v->view_src, values) ||
        k->ne[2] > keys.cells || v->ne[2] > values.cells) {
        return false;
    }
    const size_t k_nb1 = ggml_row_size(keys.device->type, k->ne[0]), k_nb2 = keys.device->nb[1];
    const size_t v_nb1 = ggml_row_size(values.device->type, v->ne[0]), v_nb2 = values.device->nb[1];
    k = ggml_view_4d(ctx, keys.device, k->ne[0], k->ne[1], k->ne[2], 1, k_nb1, k_nb2, k_nb2 * k->ne[2], 0);
    v = ggml_view_4d(ctx, values.device, v->ne[0], v->ne[1], v->ne[2], 1, v_nb1, v_nb2, v_nb2 * v->ne[2], 0);
    return true;
}

void argus_kv_mirror_refresh(const ggml_tensor * host) {
    const ggml_tensor * base = (host && host->view_src) ? host->view_src : host;
    auto owner = owner_for_tensor(base);
    if (!owner) { return; }
    Mirror mirror;
    {
        std::lock_guard<std::mutex> guard(owner->lock);
        const auto it = owner->registry.find(base);
        if (it == owner->registry.end() || !it->second.device) { return; }
        it->second.active_cells = it->second.cells;
        if (owner->detached) { return; }
        mirror = {it->second.device, it->second.cells};
    }
    sync_mirror_from_host(base, mirror.device, mirror.cells);
}

void argus_kv_mirror_clear(const ggml_tensor * host) {
    const ggml_tensor * base = (host && host->view_src) ? host->view_src : host;
    auto owner = owner_for_tensor(base);
    if (!owner) { return; }
    Mirror mirror;
    int64_t prev_active = 0;
    {
        std::lock_guard<std::mutex> guard(owner->lock);
        const auto it = owner->registry.find(base);
        if (it == owner->registry.end() || !it->second.device) { return; }
        prev_active = std::min(it->second.cells, it->second.active_cells);
        it->second.active_cells = 0;
        if (owner->detached || prev_active <= 0) { return; }
        mirror = {it->second.device, prev_active};
    }
    sync_mirror_from_host(base, mirror.device, mirror.cells);
}

#if defined(ARGUS_CUDA) || defined(ARGUS_HIP)
namespace {
ggml_backend_t cuda_backend(ggml_backend_sched_t sched) {
    if (!sched) { return nullptr; }
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_is_cuda(backend)) { return backend; }
    }
    return nullptr;
}

// GPU nodes of a decode graph built by decode_graph: the reduce and the partials under it.
bool assign_gpu(ggml_backend_sched_t sched, ggml_tensor * reduce) {
    ggml_backend_t gpu = cuda_backend(sched);
    if (!gpu) { return false; }
    ggml_backend_sched_set_tensor_backend(sched, reduce->src[0], gpu);
    ggml_backend_sched_set_tensor_backend(sched, reduce, gpu);
    return true;
}
} // namespace
#endif

ggml_tensor * argus_kv_tiered_attention(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t cpu,
                                        ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask,
                                        bool unsupported_features, float scale, ggml_tensor * sinks) {
#if defined(ARGUS_CUDA) || defined(ARGUS_HIP)
    ArgusKvContext * kctx = active_kv_ctx();
    const ArgusConfig cfg = kv_cfg_of(kctx);
    Mirror keys, values;
    if (unsupported_features || !mask || !k->view_src || !v->view_src || q->ne[2] > cfg.k1_max_tokens ||
        k->ne[3] != 1 || v->ne[3] != 1 || !cuda_backend(sched) || !find(kctx, k->view_src, keys) || !find(kctx, v->view_src, values)) {
        return nullptr;
    }
    const int64_t n_kv = k->ne[2], mirror_cells = std::min({keys.cells, values.cells, n_kv});
    const size_t k_nb1 = ggml_row_size(keys.device->type, k->ne[0]), k_nb2 = keys.device->nb[1];
    const size_t v_nb1 = ggml_row_size(values.device->type, v->ne[0]), v_nb2 = values.device->nb[1];
    const size_t cell_bytes = static_cast<size_t>(k->ne[1]) * k_nb1 + static_cast<size_t>(v->ne[1]) * v_nb1;
    const ArgusHeaPlan plan = argus_plan_hea_step(
        n_kv, mirror_cells, cell_bytes, static_cast<int>(keys.device->type),
        cfg.hea_parallel, cfg.hea_parallel_explicit && cfg.hea_parallel,
        cfg.hea_parallel_explicit && !cfg.hea_parallel, argus_hea_default_bw_model());

    auto & telem = argus_telemetry_state();
    telem.hea_last_mode.store(static_cast<uint8_t>(plan.mode), std::memory_order_relaxed);
    telem.hea_last_cell_bytes.store(static_cast<uint64_t>(cell_bytes), std::memory_order_relaxed);
    telem.hea_last_kv_type.store(static_cast<int32_t>(keys.device->type), std::memory_order_relaxed);

    if (plan.mode == ARGUS_HEA_CPU_ONLY) {
        ggml_tensor * out = argus_ggml_decode_attention_after(ctx, q, k, v, mask, 0, nullptr, scale, sinks);
        if (out) {
            telem.k1_cpu_calls.fetch_add(1, std::memory_order_relaxed);
            ggml_backend_sched_set_tensor_backend(sched, out->src[4], cpu);
            ggml_backend_sched_set_tensor_backend(sched, out, cpu);
        }
        return out;
    }

    const int64_t cells = plan.gpu_cells;
    ggml_tensor * k_gpu = ggml_view_3d(ctx, keys.device, k->ne[0], k->ne[1], cells, k_nb1, k_nb2, 0);
    ggml_tensor * v_gpu = ggml_view_3d(ctx, values.device, v->ne[0], v->ne[1], cells, v_nb1, v_nb2, 0);
    ggml_tensor * gpu_part = plan.mode == ARGUS_HEA_GPU_ONLY
        ? argus_ggml_cuda_decode_attention(ctx, q, k_gpu, v_gpu, mask, scale, sinks)
        : argus_ggml_cuda_decode_partials(ctx, q, k_gpu, v_gpu, mask, 0, scale);
    if (!gpu_part) {
        // Shapes the GPU kernels do not cover: K1 over the whole host view, which (unlike a
        // GPU read of the host view) runs after the decode batch's GPU appends.
        ggml_tensor * out = argus_ggml_decode_attention_after(ctx, q, k, v, mask, 0, nullptr, scale, sinks);
        if (out) {
            ggml_backend_sched_set_tensor_backend(sched, out->src[4], cpu);
            ggml_backend_sched_set_tensor_backend(sched, out, cpu);
        }
        return out;
    }
    if (plan.mode == ARGUS_HEA_GPU_ONLY) {
        static std::once_flag announced;
        std::call_once(announced, [] { std::fprintf(stderr, "ARGUS S1: decode attention on the GPU mirror\n"); });
        telem.s1_gpu_calls.fetch_add(1, std::memory_order_relaxed);
        assign_gpu(sched, gpu_part);
        return gpu_part;
    }
    ggml_tensor * k_host = ggml_view_3d(ctx, k->view_src, k->ne[0], k->ne[1], n_kv - cells, k->nb[1], k->nb[2],
                                        k->view_offs + cells * k->nb[2]);
    ggml_tensor * v_host = ggml_view_3d(ctx, v->view_src, v->ne[0], v->ne[1], n_kv - cells, v->nb[1], v->nb[2],
                                        v->view_offs + cells * v->nb[2]);
    telem.hea_last_gpu_cells.store(static_cast<uint64_t>(cells), std::memory_order_relaxed);
    telem.hea_last_total_cells.store(static_cast<uint64_t>(n_kv), std::memory_order_relaxed);
    telem.hea_last_equilibrium_cells.store(static_cast<uint64_t>(plan.equilibrium_gpu), std::memory_order_relaxed);

    if (plan.mode == ARGUS_HEA_PARALLEL_SPLIT) {
        if (ggml_tensor * cpu_part = argus_ggml_decode_partials_cpu(ctx, q, k_host, v_host, mask, cells, scale)) {
            if (ggml_tensor * merged = argus_ggml_cuda_merge_partials(ctx, cpu_part, gpu_part, q, k_gpu, sinks)) {
                static std::once_flag announced_par;
                std::call_once(announced_par, [] {
                    std::fprintf(stderr, "ARGUS S1: split decode attention (parallel HEA: GPU mirror || K1 on host + GPU LSE merge)\n");
                });
                telem.s1_split_calls.fetch_add(1, std::memory_order_relaxed);
                telem.s1_parallel_calls.fetch_add(1, std::memory_order_relaxed);
                if (cpu_part->src[4] && argus_ggml_is_k1(cpu_part->src[4])) {
                    ggml_backend_sched_set_tensor_backend(sched, cpu_part->src[4], cpu);
                }
                ggml_backend_sched_set_tensor_backend(sched, cpu_part, cpu);
                assign_gpu(sched, gpu_part);
                ggml_backend_sched_set_tensor_backend(sched, merged, cuda_backend(sched));
                return merged;
            }
        }
    }

    ggml_tensor * prior = gpu_part;
    ggml_tensor * out = argus_ggml_decode_attention_after(ctx, q, k_host, v_host, mask, cells, prior, scale, sinks);
    if (!out) { return nullptr; }
    static std::once_flag announced;
    std::call_once(announced, [] { std::fprintf(stderr, "ARGUS S1: split decode attention (GPU mirror + K1 on host)\n"); });
    telem.s1_split_calls.fetch_add(1, std::memory_order_relaxed);
    telem.s1_serial_calls.fetch_add(1, std::memory_order_relaxed);
    assign_gpu(sched, prior);
    ggml_backend_sched_set_tensor_backend(sched, out->src[4], cpu);
    ggml_backend_sched_set_tensor_backend(sched, out, cpu);
    return out;
#else
    (void) ctx; (void) sched; (void) cpu; (void) q; (void) k; (void) v; (void) mask; (void) unsupported_features; (void) scale; (void) sinks;
    return nullptr;
#endif
}

bool argus_kv_managed() { return argus_k1_enabled() || argus_kv_tiers_requested(); }

bool argus_kv_prefill_on_gpu(const ggml_tensor * k, int64_t n_tokens) {
    const ArgusConfig * p = argus_active_config_ptr();
    const bool prefill_gpu = p ? p->prefill_on_gpu : argus_get_config().prefill_on_gpu;
    if (!prefill_gpu) { return false; }
    const int64_t max_tok = p ? p->k1_max_tokens : argus_k1_max_tokens();
    const ggml_tensor * storage = k->view_src ? k->view_src : k;
    return n_tokens > max_tok && storage->buffer && ggml_backend_buffer_is_host(storage->buffer);
}
