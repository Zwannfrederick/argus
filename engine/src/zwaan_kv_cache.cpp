// Zwaan Native Contiguous KV Cache implementation (G3.3).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace zwaan::native {

namespace {

constexpr int32_t kKvPadQuantum = 256;

inline size_t align_up(size_t val, size_t alignment) {
    if (alignment <= 1) { return val; }
    const size_t rem = val % alignment;
    return rem == 0 ? val : (val + (alignment - rem));
}

inline int32_t pad_up_i32(int32_t v, int32_t q) {
    if (v <= 0) { return q; }
    return ((v + q - 1) / q) * q;
}

bool is_supported_kv_dtype(ggml_type t) {
    return t == GGML_TYPE_F32
        || t == GGML_TYPE_F16
        || t == GGML_TYPE_Q8_0
        || t == GGML_TYPE_Q4_0;
}

// Generate normalized orthogonal Sylvester Walsh-Hadamard matrix H_n (H^T H = I, H^T = H).
// Matches GGML's warp-register FWHT (GGML_HINT_SRC0_IS_HADAMARD) sign convention identically.
std::vector<float> generate_sylvester_hadamard(int32_t n) {
    std::vector<float> h(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0f);
    h[0] = 1.0f / std::sqrt(static_cast<float>(n));
    for (int32_t s = 1; s < n; s *= 2) {
        for (int32_t i = 0; i < s; ++i) {
            for (int32_t j = 0; j < s; ++j) {
                const float v = h[static_cast<size_t>(i) * n + j];
                h[static_cast<size_t>(i) * n + (j + s)]     =  v;
                h[static_cast<size_t>(i + s) * n + j]       =  v;
                h[static_cast<size_t>(i + s) * n + (j + s)] = -v;
            }
        }
    }
    return h;
}

} // namespace

bool validate_kv_config(const KvCacheConfig & cfg, std::string * err_out) {
    auto fail = [&](const std::string & msg) {
        if (err_out) { *err_out = msg; }
        return false;
    };
    if (cfg.n_layers <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim_k <= 0 || cfg.head_dim_v <= 0) {
        return fail("invalid KV geometry dimensions");
    }
    if (cfg.n_ctx <= 0 || cfg.n_ctx > (1 << 20)) {
        return fail("invalid KV context length: " + std::to_string(cfg.n_ctx));
    }
    if (!is_supported_kv_dtype(cfg.type_k)) {
        return fail(std::string("unsupported KV K dtype: ") + ggml_type_name(cfg.type_k));
    }
    if (!is_supported_kv_dtype(cfg.type_v)) {
        return fail(std::string("unsupported KV V dtype: ") + ggml_type_name(cfg.type_v));
    }
    const int64_t blck_k = ggml_blck_size(cfg.type_k);
    const int64_t blck_v = ggml_blck_size(cfg.type_v);
    if (blck_k <= 0 || (cfg.head_dim_k % blck_k) != 0) {
        return fail("KV head_dim_k not divisible by K dtype block size");
    }
    if (blck_v <= 0 || (cfg.head_dim_v % blck_v) != 0) {
        return fail("KV head_dim_v not divisible by V dtype block size");
    }
    // Standard attention requires ggml_cont(ggml_transpose(V)) when v_trans=false, which GGML
    // cannot perform on quantized V tensors; FlashAttention supports quantized K/V directly.
    if (!cfg.flash_attn && ggml_is_quantized(cfg.type_v)) {
        return fail("quantized V KV cache (" + std::string(ggml_type_name(cfg.type_v)) +
                    ") requires flash_attn=true");
    }
    // ggml_flash_attn_ext rejects F32 K/V without casting; require F16/Q8_0/Q4_0 for FA.
    if (cfg.flash_attn && (cfg.type_k == GGML_TYPE_F32 || cfg.type_v == GGML_TYPE_F32)) {
        return fail("F32 KV cache is unsupported with flash_attn=true (use F16, Q8_0, or Q4_0)");
    }
    return true;
}

NativeKvCache::~NativeKvCache() {
    destroy();
}

void NativeKvCache::destroy() {
    if (pool_) {
        for (const auto & h : pool_handles_) {
            if (h.valid()) {
                pool_->release(h, nullptr);
            }
        }
    }
    pool_handles_.clear();
    k_layers_.clear();
    v_layers_.clear();
    k_rot_   = nullptr;
    v_rot_   = nullptr;
    n_rot_k_ = 0;
    n_rot_v_ = 0;
    if (ggml_ctx_) {
        ggml_free(ggml_ctx_);
        ggml_ctx_ = nullptr;
    }
    pool_        = nullptr;
    kv_size_pad_ = 0;
    n_used_      = 0;
    total_bytes_ = 0;
    on_gpu_      = false;
    allocated_   = false;
}

bool NativeKvCache::allocate(
        ZwaanBufferPool &     pool,
        ggml_backend_dev_t    gpu_device,
        const KvCacheConfig & cfg,
        std::string *         err_out) {
    destroy();
    if (!validate_kv_config(cfg, err_out)) {
        return false;
    }

    const bool use_gpu = cfg.kv_offload && (gpu_device != nullptr);
    ggml_backend_buffer_type_t buft = use_gpu
        ? ggml_backend_dev_buffer_type(gpu_device)
        : ggml_backend_cpu_buffer_type();
    if (!buft) {
        if (err_out) { *err_out = "null buffer type for KV cache allocation"; }
        return false;
    }

    cfg_         = cfg;
    kv_size_pad_ = pad_up_i32(cfg.n_ctx, kKvPadQuantum);
    on_gpu_      = use_gpu;
    pool_        = &pool;

    const size_t n_tensors = static_cast<size_t>(cfg.n_layers) * 2u + 2u;
    ggml_init_params gp{};
    gp.mem_size   = ggml_tensor_overhead() * (n_tensors + 4) + 2048;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = true;
    ggml_ctx_     = ggml_init(gp);
    if (!ggml_ctx_) {
        destroy();
        if (err_out) { *err_out = "ggml_init failed for KV metadata context"; }
        return false;
    }

    // Capability-based Walsh-Hadamard rotation sizing for quantized KV (P8).
    // Rotates channel outliers across 64-dim (or power-of-2) blocks before Q8_0/Q4_0 block quantization.
    if (cfg.enable_kv_rotation && ggml_is_quantized(cfg.type_k) && (cfg.head_dim_k % 64) == 0) {
        n_rot_k_ = 64;
        while ((cfg.head_dim_k % (2 * n_rot_k_)) == 0) {
            n_rot_k_ *= 2;
        }
    }
    if (cfg.enable_kv_rotation && ggml_is_quantized(cfg.type_v) && (cfg.head_dim_v % 64) == 0) {
        n_rot_v_ = 64;
    }

    size_t rot_total = 0;
    size_t k_rot_off = 0;
    size_t v_rot_off = 0;
    const size_t align_rot = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 32);
    if (n_rot_k_ > 0) {
        k_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_k_, n_rot_k_);
        ggml_set_name(k_rot_, "zwaan_kv_rot_k");
        k_rot_off = 0;
        rot_total = align_up(ggml_backend_buft_get_alloc_size(buft, k_rot_), align_rot);
    }
    if (n_rot_v_ > 0) {
        if (k_rot_ && n_rot_v_ == n_rot_k_) {
            // Share single 16 KiB orthogonal matrix tensor across both K and V and all layers!
            v_rot_ = k_rot_;
        } else {
            v_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_v_, n_rot_v_);
            ggml_set_name(v_rot_, "zwaan_kv_rot_v");
            v_rot_off = align_up(rot_total, align_rot);
            rot_total = align_up(v_rot_off + ggml_backend_buft_get_alloc_size(buft, v_rot_), align_rot);
        }
    }

    const int64_t n_embd_k_gqa = cfg.n_head_kv * cfg.head_dim_k;
    const int64_t n_embd_v_gqa = cfg.n_head_kv * cfg.head_dim_v;
    const size_t  align        = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 32);

    k_layers_.resize(static_cast<size_t>(cfg.n_layers), nullptr);
    v_layers_.resize(static_cast<size_t>(cfg.n_layers), nullptr);
    std::vector<size_t> k_offs(static_cast<size_t>(cfg.n_layers), 0);
    std::vector<size_t> v_offs(static_cast<size_t>(cfg.n_layers), 0);

    size_t k_total = 0;
    size_t v_total = 0;
    char name_buf[64];
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        ggml_tensor * tk = ggml_new_tensor_2d(ggml_ctx_, cfg.type_k, n_embd_k_gqa, kv_size_pad_);
        ggml_tensor * tv = ggml_new_tensor_2d(ggml_ctx_, cfg.type_v, n_embd_v_gqa, kv_size_pad_);
        if (!tk || !tv) {
            destroy();
            if (err_out) { *err_out = "failed to allocate KV tensor headers"; }
            return false;
        }
        std::snprintf(name_buf, sizeof(name_buf), "zwaan_k_cache-%lld", static_cast<long long>(il));
        ggml_set_name(tk, name_buf);
        std::snprintf(name_buf, sizeof(name_buf), "zwaan_v_cache-%lld", static_cast<long long>(il));
        ggml_set_name(tv, name_buf);

        k_layers_[static_cast<size_t>(il)] = tk;
        v_layers_[static_cast<size_t>(il)] = tv;

        k_offs[static_cast<size_t>(il)] = align_up(k_total, align);
        k_total = align_up(k_offs[static_cast<size_t>(il)] + ggml_backend_buft_get_alloc_size(buft, tk), align);

        v_offs[static_cast<size_t>(il)] = align_up(v_total, align);
        v_total = align_up(v_offs[static_cast<size_t>(il)] + ggml_backend_buft_get_alloc_size(buft, tv), align);
    }

    const BufferClass cls = use_gpu ? BufferClass::ContextMutableGpu : BufferClass::ContextMutableHost;
    std::vector<BatchAllocSpec> specs(rot_total > 0 ? 3 : 2);
    specs[0].cls        = cls;
    specs[0].buft       = buft;
    specs[0].size_bytes = k_total;
    specs[0].label      = "kv_cache_k";
    specs[1].cls        = cls;
    specs[1].buft       = buft;
    specs[1].size_bytes = v_total;
    specs[1].label      = "kv_cache_v";
    if (rot_total > 0) {
        specs[2].cls        = cls;
        specs[2].buft       = buft;
        specs[2].size_bytes = rot_total;
        specs[2].label      = "kv_rot_hadamard";
    }

    std::string batch_err;
    if (!pool.acquire_batch(specs, pool_handles_, &batch_err)) {
        destroy();
        if (err_out) { *err_out = "KV cache ZwaanBufferPool allocation failed: " + batch_err; }
        return false;
    }

    // Bind every layer's K and V tensor header into the pooled buffers and zero-initialize.
    uint8_t * k_base = static_cast<uint8_t *>(pool_handles_[0].base);
    uint8_t * v_base = static_cast<uint8_t *>(pool_handles_[1].base);
    ggml_backend_buffer_clear(pool_handles_[0].buffer, 0);
    ggml_backend_buffer_clear(pool_handles_[1].buffer, 0);

    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        if (ggml_backend_tensor_alloc(pool_handles_[0].buffer, k_layers_[i], k_base + k_offs[i]) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(pool_handles_[1].buffer, v_layers_[i], v_base + v_offs[i]) != GGML_STATUS_SUCCESS) {
            destroy();
            if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for KV cache layer " + std::to_string(il); }
            return false;
        }
    }

    if (rot_total > 0) {
        ggml_backend_buffer_set_usage(pool_handles_[2].buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        uint8_t * rot_base = static_cast<uint8_t *>(pool_handles_[2].base);
        if (k_rot_) {
            if (ggml_backend_tensor_alloc(pool_handles_[2].buffer, k_rot_, rot_base + k_rot_off) != GGML_STATUS_SUCCESS) {
                destroy();
                if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for k_rot"; }
                return false;
            }
            const auto h = generate_sylvester_hadamard(n_rot_k_);
            ggml_backend_tensor_set(k_rot_, h.data(), 0, h.size() * sizeof(float));
        }
        if (v_rot_ && v_rot_ != k_rot_) {
            if (ggml_backend_tensor_alloc(pool_handles_[2].buffer, v_rot_, rot_base + v_rot_off) != GGML_STATUS_SUCCESS) {
                destroy();
                if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for v_rot"; }
                return false;
            }
            const auto h = generate_sylvester_hadamard(n_rot_v_);
            ggml_backend_tensor_set(v_rot_, h.data(), 0, h.size() * sizeof(float));
        }
    }

    total_bytes_ = pool_handles_[0].capacity + pool_handles_[1].capacity +
                   (rot_total > 0 ? pool_handles_[2].capacity : 0);
    n_used_      = 0;
    allocated_   = true;
    return true;
}

int32_t NativeKvCache::active_kv_padded(int32_t pos_end_exclusive) const {
    const int32_t padded = pad_up_i32(std::max<int32_t>(pos_end_exclusive, 1), kKvPadQuantum);
    return std::min<int32_t>(padded, kv_size_pad_);
}

KvCacheView NativeKvCache::view() const {
    KvCacheView v{};
    v.k_layers    = k_layers_.empty() ? nullptr : k_layers_.data();
    v.v_layers    = v_layers_.empty() ? nullptr : v_layers_.data();
    v.n_layers    = cfg_.n_layers;
    v.n_head_kv   = cfg_.n_head_kv;
    v.head_dim_k  = cfg_.head_dim_k;
    v.head_dim_v  = cfg_.head_dim_v;
    v.n_ctx       = cfg_.n_ctx;
    v.kv_size_pad = kv_size_pad_;
    v.n_used      = n_used_;
    v.type_k      = cfg_.type_k;
    v.type_v      = cfg_.type_v;
    v.page_size   = 0;
    v.on_gpu      = on_gpu_;
    return v;
}

KvWriteCheck NativeKvCache::check_write_range(int32_t pos_start, int32_t n_tokens) const {
    if (!allocated_) {
        return {false, false, "KV cache is not allocated"};
    }
    if (pos_start < 0 || n_tokens <= 0) {
        return {false, false, "invalid KV write range (pos_start=" + std::to_string(pos_start) +
                              ", n_tokens=" + std::to_string(n_tokens) + ")"};
    }
    if (pos_start > cfg_.n_ctx || n_tokens > cfg_.n_ctx - pos_start) {
        std::ostringstream oss;
        oss << "context overflow: write [" << pos_start << ", " << (static_cast<int64_t>(pos_start) + n_tokens)
            << ") exceeds n_ctx=" << cfg_.n_ctx;
        return {false, false, oss.str()};
    }
    if (pos_start > n_used_) {
        std::ostringstream oss;
        oss << "non-contiguous KV gap: pos_start=" << pos_start << " > n_used=" << n_used_;
        return {false, false, oss.str()};
    }
    return {true, pos_start < n_used_, {}};
}

void NativeKvCache::commit_write(int32_t pos_start, int32_t n_tokens) {
    const int32_t end_pos = pos_start + n_tokens;
    if (end_pos > n_used_) {
        n_used_ = end_pos;
    }
}

void NativeKvCache::clear() {
    n_used_ = 0;
}

bool NativeKvCache::truncate(int32_t new_n_used) {
    if (new_n_used < 0 || new_n_used > n_used_) {
        return false;
    }
    n_used_ = new_n_used;
    return true;
}

KvRollbackStatus NativeKvCache::rollback_range(int32_t pos_min, int32_t pos_max) {
    if (!allocated_) { return KvRollbackStatus::InvalidRange; }
    const int32_t p0 = std::max<int32_t>(0, pos_min);
    const int32_t p1 = (pos_max < 0 || pos_max > n_used_) ? n_used_ : pos_max;
    if (pos_max >= 0 && pos_max < p0) {
        return KvRollbackStatus::InvalidRange;
    }
    if (p0 >= n_used_ || p0 >= p1) {
        return KvRollbackStatus::Ok; // nothing to remove
    }
    if (p1 >= n_used_) {
        // Pure suffix/tail truncation — safe O(1) watermark rollback!
        n_used_ = p0;
        return KvRollbackStatus::Ok;
    }
    // Interior range removal [p0, p1) where p1 < n_used_ would leave a hole in contiguous KV.
    return KvRollbackStatus::NonContiguousHole;
}

ggml_tensor * NativeKvCache::build_k_write_view(
        ggml_context * ctx, int32_t il, int32_t pos_start, int32_t n_tokens) const {
    ggml_tensor * k = k_layers_[static_cast<size_t>(il)];
    const size_t offset = static_cast<size_t>(pos_start) * k->nb[1];
    return ggml_view_2d(ctx, k, k->ne[0], n_tokens, k->nb[1], offset);
}

ggml_tensor * NativeKvCache::build_v_write_view(
        ggml_context * ctx, int32_t il, int32_t pos_start, int32_t n_tokens) const {
    ggml_tensor * v = v_layers_[static_cast<size_t>(il)];
    const size_t offset = static_cast<size_t>(pos_start) * v->nb[1];
    return ggml_view_2d(ctx, v, v->ne[0], n_tokens, v->nb[1], offset);
}

ggml_tensor * NativeKvCache::build_k_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const {
    ggml_tensor * k = k_layers_[static_cast<size_t>(il)];
    const int64_t n_embd_k = cfg_.n_head_kv * cfg_.head_dim_k;
    return ggml_view_4d(
        ctx, k,
        cfg_.head_dim_k, cfg_.n_head_kv, n_kv, 1,
        ggml_row_size(cfg_.type_k, cfg_.head_dim_k),
        ggml_row_size(cfg_.type_k, n_embd_k),
        ggml_row_size(cfg_.type_k, n_embd_k * kv_size_pad_),
        0);
}

ggml_tensor * NativeKvCache::build_v_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const {
    ggml_tensor * v = v_layers_[static_cast<size_t>(il)];
    const int64_t n_embd_v = cfg_.n_head_kv * cfg_.head_dim_v;
    return ggml_view_4d(
        ctx, v,
        cfg_.head_dim_v, cfg_.n_head_kv, n_kv, 1,
        ggml_row_size(cfg_.type_v, cfg_.head_dim_v),
        ggml_row_size(cfg_.type_v, n_embd_v),
        ggml_row_size(cfg_.type_v, n_embd_v * kv_size_pad_),
        0);
}

bool NativeKvCache::copy_layer_k_to_host(int32_t il, int32_t n_rows, std::vector<uint8_t> & out) const {
    if (!allocated_ || il < 0 || il >= cfg_.n_layers || n_rows < 0 || n_rows > kv_size_pad_) {
        return false;
    }
    ggml_tensor * k = k_layers_[static_cast<size_t>(il)];
    const size_t nbytes = static_cast<size_t>(n_rows) * k->nb[1];
    out.resize(nbytes);
    if (nbytes > 0) {
        ggml_backend_tensor_get(k, out.data(), 0, nbytes);
    }
    return true;
}

bool NativeKvCache::copy_layer_v_to_host(int32_t il, int32_t n_rows, std::vector<uint8_t> & out) const {
    if (!allocated_ || il < 0 || il >= cfg_.n_layers || n_rows < 0 || n_rows > kv_size_pad_) {
        return false;
    }
    ggml_tensor * v = v_layers_[static_cast<size_t>(il)];
    const size_t nbytes = static_cast<size_t>(n_rows) * v->nb[1];
    out.resize(nbytes);
    if (nbytes > 0) {
        ggml_backend_tensor_get(v, out.data(), 0, nbytes);
    }
    return true;
}

} // namespace zwaan::native
