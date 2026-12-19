// Zwaan Native Heterogeneous Paged KV Cache — Allocation & Ownership (Z2.1).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_paged_kv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>

namespace zwaan::native {

namespace {

inline size_t align_up_sz(size_t val, size_t alignment) {
    if (alignment <= 1) { return val; }
    const size_t rem = val % alignment;
    if (rem == 0) { return val; }
    const size_t pad = alignment - rem;
    return val > (std::numeric_limits<size_t>::max() - pad) ? val : val + pad;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool checked_mul_sz(size_t a, size_t b, size_t & out) {
    uint64_t tmp = 0;
    if (!checked_mul_u64(a, b, tmp) || tmp > std::numeric_limits<size_t>::max()) {
        return false;
    }
    out = static_cast<size_t>(tmp);
    return true;
}

inline uint32_t next_generation(uint32_t gen) {
    const uint32_t ng = gen + 1u;
    return ng == 0u ? 1u : ng;
}

inline bool is_supported_paged_dtype(ggml_type t) {
    return t == GGML_TYPE_F32
        || t == GGML_TYPE_F16
        || t == GGML_TYPE_Q8_0
        || t == GGML_TYPE_Q4_0;
}

std::vector<float> make_sylvester_hadamard(int32_t n) {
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

inline uint64_t fnv1a_update(uint64_t h, const void * data, size_t len) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool set_err(std::string * err_out, const std::string & msg) {
    if (err_out) { *err_out = msg; }
    return false;
}

} // namespace

const char * paged_kv_status_name(PagedKvStatus st) {
    switch (st) {
        case PagedKvStatus::Ok:                 return "ok";
        case PagedKvStatus::InvalidArgument:    return "invalid_argument";
        case PagedKvStatus::InvalidHandle:      return "invalid_handle";
        case PagedKvStatus::StaleHandle:        return "stale_handle";
        case PagedKvStatus::InactiveSequence:   return "inactive_sequence";
        case PagedKvStatus::OutOfMemory:        return "out_of_memory";
        case PagedKvStatus::ContextOverflow:    return "context_overflow";
        case PagedKvStatus::RefCountOverflow:   return "refcount_overflow";
        case PagedKvStatus::RefCountUnderflow:  return "refcount_underflow";
        case PagedKvStatus::BlockPinned:        return "block_pinned";
        case PagedKvStatus::TransferIncomplete: return "transfer_incomplete";
        case PagedKvStatus::TransferFailed:     return "transfer_failed";
        case PagedKvStatus::IntegrityMismatch:  return "integrity_mismatch";
        case PagedKvStatus::IntegerOverflow:    return "integer_overflow";
        case PagedKvStatus::Unsupported:        return "unsupported";
        case PagedKvStatus::InternalError:      return "internal_error";
        default:                                return "unknown";
    }
}

bool validate_paged_kv_config(const PagedKvConfig & cfg, bool has_gpu_device, std::string * err_out) {
    if (cfg.n_layers <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim_k <= 0 || cfg.head_dim_v <= 0) {
        return set_err(err_out, "invalid paged KV geometry dimensions");
    }
    if (cfg.n_ctx <= 0 || cfg.n_ctx > (1 << 20)) {
        return set_err(err_out, "invalid paged KV context length: " + std::to_string(cfg.n_ctx));
    }
    if (cfg.n_seq_max <= 0 || cfg.n_seq_max > 256) {
        return set_err(err_out, "invalid paged KV n_seq_max: " + std::to_string(cfg.n_seq_max));
    }
    if (cfg.block_size == 0 || cfg.block_size > 1024) {
        return set_err(err_out, "invalid paged KV block_size: " + std::to_string(cfg.block_size));
    }
    if (!is_supported_paged_dtype(cfg.type_k) || !is_supported_paged_dtype(cfg.type_v)) {
        return set_err(err_out, "unsupported paged KV dtype");
    }
    const int64_t blck_k = ggml_blck_size(cfg.type_k);
    const int64_t blck_v = ggml_blck_size(cfg.type_v);
    if (blck_k <= 0 || (cfg.head_dim_k % blck_k) != 0) {
        return set_err(err_out, "paged KV head_dim_k not divisible by K dtype block size");
    }
    if (blck_v <= 0 || (cfg.head_dim_v % blck_v) != 0) {
        return set_err(err_out, "paged KV head_dim_v not divisible by V dtype block size");
    }
    if (!cfg.flash_attn && ggml_is_quantized(cfg.type_v)) {
        return set_err(err_out, "quantized V paged KV requires flash_attn=true");
    }
    if (cfg.flash_attn && (cfg.type_k == GGML_TYPE_F32 || cfg.type_v == GGML_TYPE_F32)) {
        return set_err(err_out, "F32 paged KV is unsupported with flash_attn=true");
    }
    if (cfg.gpu_blocks > 0 && (!cfg.kv_offload || !has_gpu_device)) {
        return set_err(err_out, "gpu_blocks requested without available GPU device or kv_offload");
    }
    uint64_t total_blocks = 0;
    if (!checked_add_u64(cfg.gpu_blocks, cfg.host_blocks, total_blocks) || total_blocks == 0) {
        return set_err(err_out, "paged KV requires at least one physical block");
    }
    if (total_blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max() / 2)) {
        return set_err(err_out, "paged KV total block count overflow");
    }

    uint64_t n_embd_k = 0;
    uint64_t n_embd_v = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(cfg.n_head_kv), static_cast<uint64_t>(cfg.head_dim_k), n_embd_k) ||
        !checked_mul_u64(static_cast<uint64_t>(cfg.n_head_kv), static_cast<uint64_t>(cfg.head_dim_v), n_embd_v)) {
        return set_err(err_out, "paged KV embedding dimension overflow");
    }
    const uint64_t k_row = static_cast<uint64_t>(ggml_type_size(cfg.type_k)) * (n_embd_k / static_cast<uint64_t>(blck_k));
    const uint64_t v_row = static_cast<uint64_t>(ggml_type_size(cfg.type_v)) * (n_embd_v / static_cast<uint64_t>(blck_v));
    uint64_t kv_row = 0;
    uint64_t blk_layer = 0;
    uint64_t blk_all = 0;
    uint64_t gpu_slots = 0;
    uint64_t host_slots = 0;
    if (!checked_add_u64(k_row, v_row, kv_row) ||
        !checked_mul_u64(kv_row, cfg.block_size, blk_layer) ||
        !checked_mul_u64(blk_layer, static_cast<uint64_t>(cfg.n_layers), blk_all) ||
        !checked_mul_u64(cfg.gpu_blocks, cfg.block_size, gpu_slots) ||
        !checked_mul_u64(cfg.host_blocks, cfg.block_size, host_slots) ||
        gpu_slots > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        host_slots > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return set_err(err_out, "paged KV allocation byte/slot calculation overflow");
    }
    uint64_t gpu_bytes = 0;
    uint64_t host_bytes = 0;
    if (!checked_mul_u64(blk_all, cfg.gpu_blocks, gpu_bytes) ||
        !checked_mul_u64(blk_all, cfg.host_blocks, host_bytes)) {
        return set_err(err_out, "paged KV total byte calculation overflow");
    }
    return true;
}

PagedKvCache::~PagedKvCache() {
    destroy();
}

void PagedKvCache::destroy_locked() {
    for (auto & b : blocks_) {
        if (b.mig_event) {
            if (b.mig_pending && !fault_.skip_transfer_completion) {
                ggml_backend_event_synchronize(b.mig_event);
            }
            ggml_backend_event_free(b.mig_event);
            b.mig_event = nullptr;
            b.mig_pending = false;
        }
    }
    if (pool_) {
        for (const auto & h : gpu_slab_.handles) {
            if (h.valid()) { pool_->release(h, nullptr); }
        }
        for (const auto & h : host_slab_.handles) {
            if (h.valid()) { pool_->release(h, nullptr); }
        }
        for (const auto & h : rot_handles_) {
            if (h.valid()) { pool_->release(h, nullptr); }
        }
    }
    gpu_slab_ = {};
    host_slab_ = {};
    rot_handles_.clear();
    k_rot_ = nullptr;
    v_rot_ = nullptr;
    n_rot_k_ = 0;
    n_rot_v_ = 0;
    if (ggml_ctx_) {
        ggml_free(ggml_ctx_);
        ggml_ctx_ = nullptr;
    }
    pool_ = nullptr;
    gpu_dev_ = nullptr;
    gpu_backend_ = nullptr;
    cpu_backend_ = nullptr;
    allocated_ = false;
    has_gpu_ = false;
    k_row_bytes_ = 0;
    v_row_bytes_ = 0;
    block_bytes_all_layers_ = 0;
    alloc_calls_ = 0;
    copy_calls_ = 0;
    blocks_.clear();
    free_block_ids_.clear();
    seqs_.clear();
    prefix_index_.clear();
    counters_ = {};
}

void PagedKvCache::destroy() {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();
}

PagedKvStatus PagedKvCache::allocate(
        ZwaanBufferPool &     pool,
        ggml_backend_dev_t    gpu_device,
        ggml_backend_t        gpu_backend,
        ggml_backend_t        cpu_backend,
        const PagedKvConfig & cfg,
        std::string *         err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();

    const bool dev_gpu = (gpu_device != nullptr);
    std::string val_err;
    if (!validate_paged_kv_config(cfg, dev_gpu, &val_err)) {
        if (err_out) { *err_out = val_err; }
        return val_err.find("overflow") != std::string::npos
            ? PagedKvStatus::IntegerOverflow
            : PagedKvStatus::InvalidArgument;
    }

    cfg_         = cfg;
    has_gpu_     = (cfg.gpu_blocks > 0) && cfg.kv_offload && dev_gpu;
    pool_        = &pool;
    gpu_dev_     = has_gpu_ ? gpu_device : nullptr;
    gpu_backend_ = has_gpu_ ? gpu_backend : nullptr;
    cpu_backend_ = cpu_backend;

    const int64_t n_embd_k_gqa = cfg.n_head_kv * cfg.head_dim_k;
    const int64_t n_embd_v_gqa = cfg.n_head_kv * cfg.head_dim_v;
    k_row_bytes_ = ggml_row_size(cfg.type_k, n_embd_k_gqa);
    v_row_bytes_ = ggml_row_size(cfg.type_v, n_embd_v_gqa);
    block_bytes_all_layers_ = static_cast<uint64_t>(k_row_bytes_ + v_row_bytes_) *
                              static_cast<uint64_t>(cfg.block_size) *
                              static_cast<uint64_t>(cfg.n_layers);

    const size_t n_tier_tensors = (cfg.gpu_blocks > 0 ? static_cast<size_t>(cfg.n_layers) * 2u : 0u) +
                                  (cfg.host_blocks > 0 ? static_cast<size_t>(cfg.n_layers) * 2u : 0u) + 2u;
    ggml_init_params gp{};
    gp.mem_size   = ggml_tensor_overhead() * (n_tier_tensors + 8) + 4096;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = true;
    ggml_ctx_     = ggml_init(gp);
    if (!ggml_ctx_) {
        destroy_locked();
        set_err(err_out, "ggml_init failed for paged KV metadata");
        return PagedKvStatus::OutOfMemory;
    }

    auto alloc_slab = [&](KvTier tier, uint32_t n_blocks, ggml_backend_buffer_type_t buft, BufferClass cls, TierSlab & out) -> PagedKvStatus {
        if (n_blocks == 0) { return PagedKvStatus::Ok; }
        if (!buft) {
            set_err(err_out, "null buffer type for paged KV tier");
            return PagedKvStatus::InternalError;
        }
        size_t total_slots = 0;
        if (!checked_mul_sz(n_blocks, cfg.block_size, total_slots)) {
            set_err(err_out, "paged KV tier slot overflow");
            return PagedKvStatus::IntegerOverflow;
        }
        const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 32);
        out.total_blocks = n_blocks;
        out.slot_used.assign(n_blocks, false);
        out.k_layers.resize(static_cast<size_t>(cfg.n_layers), nullptr);
        out.v_layers.resize(static_cast<size_t>(cfg.n_layers), nullptr);
        std::vector<size_t> k_offs(static_cast<size_t>(cfg.n_layers), 0);
        std::vector<size_t> v_offs(static_cast<size_t>(cfg.n_layers), 0);
        size_t k_total = 0;
        size_t v_total = 0;
        char name_buf[64];
        const char * tag = (tier == KvTier::Gpu) ? "g" : "h";

        for (int64_t il = 0; il < cfg.n_layers; ++il) {
            ggml_tensor * tk = ggml_new_tensor_2d(ggml_ctx_, cfg.type_k, n_embd_k_gqa, static_cast<int64_t>(total_slots));
            ggml_tensor * tv = ggml_new_tensor_2d(ggml_ctx_, cfg.type_v, n_embd_v_gqa, static_cast<int64_t>(total_slots));
            if (!tk || !tv) {
                set_err(err_out, "failed to create paged KV tensor headers");
                return PagedKvStatus::OutOfMemory;
            }
            std::snprintf(name_buf, sizeof(name_buf), "zwaan_pk_%s-%lld", tag, static_cast<long long>(il));
            ggml_set_name(tk, name_buf);
            std::snprintf(name_buf, sizeof(name_buf), "zwaan_pv_%s-%lld", tag, static_cast<long long>(il));
            ggml_set_name(tv, name_buf);
            const size_t i = static_cast<size_t>(il);
            out.k_layers[i] = tk;
            out.v_layers[i] = tv;

            const size_t ksz = ggml_backend_buft_get_alloc_size(buft, tk);
            const size_t vsz = ggml_backend_buft_get_alloc_size(buft, tv);
            k_offs[i] = align_up_sz(k_total, align);
            if (ksz > std::numeric_limits<size_t>::max() - k_offs[i]) {
                set_err(err_out, "paged KV K slab size overflow");
                return PagedKvStatus::IntegerOverflow;
            }
            k_total = align_up_sz(k_offs[i] + ksz, align);
            v_offs[i] = align_up_sz(v_total, align);
            if (vsz > std::numeric_limits<size_t>::max() - v_offs[i]) {
                set_err(err_out, "paged KV V slab size overflow");
                return PagedKvStatus::IntegerOverflow;
            }
            v_total = align_up_sz(v_offs[i] + vsz, align);
        }

        std::vector<BatchAllocSpec> specs(2);
        specs[0].cls = cls;
        specs[0].buft = buft;
        specs[0].size_bytes = k_total;
        specs[0].label = (tier == KvTier::Gpu) ? "paged_kv_gpu_k" : "paged_kv_host_k";
        specs[1].cls = cls;
        specs[1].buft = buft;
        specs[1].size_bytes = v_total;
        specs[1].label = (tier == KvTier::Gpu) ? "paged_kv_gpu_v" : "paged_kv_host_v";

        std::string berr;
        if (!pool.acquire_batch(specs, out.handles, &berr)) {
            set_err(err_out, "paged KV slab allocation failed: " + berr);
            return PagedKvStatus::OutOfMemory;
        }
        ggml_backend_buffer_clear(out.handles[0].buffer, 0);
        ggml_backend_buffer_clear(out.handles[1].buffer, 0);
        uint8_t * k_base = static_cast<uint8_t *>(out.handles[0].base);
        uint8_t * v_base = static_cast<uint8_t *>(out.handles[1].base);
        for (int64_t il = 0; il < cfg.n_layers; ++il) {
            const size_t i = static_cast<size_t>(il);
            if (ggml_backend_tensor_alloc(out.handles[0].buffer, out.k_layers[i], k_base + k_offs[i]) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(out.handles[1].buffer, out.v_layers[i], v_base + v_offs[i]) != GGML_STATUS_SUCCESS) {
                set_err(err_out, "ggml_backend_tensor_alloc failed for paged KV slab");
                return PagedKvStatus::OutOfMemory;
            }
        }
        out.total_bytes = out.handles[0].capacity + out.handles[1].capacity;
        return PagedKvStatus::Ok;
    };

    if (has_gpu_) {
        ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
        const PagedKvStatus st = alloc_slab(KvTier::Gpu, cfg.gpu_blocks, gpu_buft, BufferClass::ContextMutableGpu, gpu_slab_);
        if (st != PagedKvStatus::Ok) {
            destroy_locked();
            return st;
        }
    }
    if (cfg.host_blocks > 0) {
        ggml_backend_buffer_type_t host_buft = ggml_backend_cpu_buffer_type();
        BufferClass host_cls = BufferClass::ContextMutableHost;
        if (has_gpu_ && cfg.use_pinned_host) {
            ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(gpu_dev_);
            if (pinned) {
                host_buft = pinned;
                host_cls = BufferClass::ContextMutableHost;
            }
        }
        const PagedKvStatus st = alloc_slab(KvTier::Host, cfg.host_blocks, host_buft, host_cls, host_slab_);
        if (st != PagedKvStatus::Ok && has_gpu_ && cfg.use_pinned_host && host_buft != ggml_backend_cpu_buffer_type()) {
            // Fall back cleanly from pinned host buffer type to regular host memory (explicit, same tier/dtype).
            for (const auto & h : host_slab_.handles) {
                if (h.valid()) { pool.release(h, nullptr); }
            }
            host_slab_ = {};
            const PagedKvStatus st2 = alloc_slab(KvTier::Host, cfg.host_blocks, ggml_backend_cpu_buffer_type(), BufferClass::ContextMutableHost, host_slab_);
            if (st2 != PagedKvStatus::Ok) {
                destroy_locked();
                return st2;
            }
        } else if (st != PagedKvStatus::Ok) {
            destroy_locked();
            return st;
        }
    }

    // Orthogonal Sylvester Hadamard rotation tensors for quantized KV (shared across layers).
    if (cfg.enable_kv_rotation && ggml_is_quantized(cfg.type_k) && (cfg.head_dim_k % 64) == 0) {
        n_rot_k_ = 64;
        while ((cfg.head_dim_k % (2 * n_rot_k_)) == 0) { n_rot_k_ *= 2; }
    }
    if (cfg.enable_kv_rotation && ggml_is_quantized(cfg.type_v) && (cfg.head_dim_v % 64) == 0) {
        n_rot_v_ = 64;
    }
    if (n_rot_k_ > 0 || n_rot_v_ > 0) {
        ggml_backend_buffer_type_t rot_buft = has_gpu_ ? ggml_backend_dev_buffer_type(gpu_dev_) : ggml_backend_cpu_buffer_type();
        const size_t align_rot = std::max<size_t>(ggml_backend_buft_get_alignment(rot_buft), 32);
        size_t rot_total = 0;
        size_t k_rot_off = 0;
        size_t v_rot_off = 0;
        if (n_rot_k_ > 0) {
            k_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_k_, n_rot_k_);
            ggml_set_name(k_rot_, "zwaan_pkv_rot_k");
            k_rot_off = 0;
            rot_total = align_up_sz(ggml_backend_buft_get_alloc_size(rot_buft, k_rot_), align_rot);
        }
        if (n_rot_v_ > 0) {
            if (k_rot_ && n_rot_v_ == n_rot_k_) {
                v_rot_ = k_rot_;
            } else {
                v_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_v_, n_rot_v_);
                ggml_set_name(v_rot_, "zwaan_pkv_rot_v");
                v_rot_off = align_up_sz(rot_total, align_rot);
                rot_total = align_up_sz(v_rot_off + ggml_backend_buft_get_alloc_size(rot_buft, v_rot_), align_rot);
            }
        }
        std::vector<BatchAllocSpec> rspec(1);
        rspec[0].cls = has_gpu_ ? BufferClass::ContextMutableGpu : BufferClass::ContextMutableHost;
        rspec[0].buft = rot_buft;
        rspec[0].size_bytes = rot_total;
        rspec[0].label = "paged_kv_rot";
        std::string rerr;
        if (!pool.acquire_batch(rspec, rot_handles_, &rerr)) {
            destroy_locked();
            set_err(err_out, "paged KV rotation alloc failed: " + rerr);
            return PagedKvStatus::OutOfMemory;
        }
        ggml_backend_buffer_set_usage(rot_handles_[0].buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        uint8_t * rbase = static_cast<uint8_t *>(rot_handles_[0].base);
        if (k_rot_) {
            if (ggml_backend_tensor_alloc(rot_handles_[0].buffer, k_rot_, rbase + k_rot_off) != GGML_STATUS_SUCCESS) {
                destroy_locked();
                return PagedKvStatus::OutOfMemory;
            }
            const auto h = make_sylvester_hadamard(n_rot_k_);
            ggml_backend_tensor_set(k_rot_, h.data(), 0, h.size() * sizeof(float));
        }
        if (v_rot_ && v_rot_ != k_rot_) {
            if (ggml_backend_tensor_alloc(rot_handles_[0].buffer, v_rot_, rbase + v_rot_off) != GGML_STATUS_SUCCESS) {
                destroy_locked();
                return PagedKvStatus::OutOfMemory;
            }
            const auto h = make_sylvester_hadamard(n_rot_v_);
            ggml_backend_tensor_set(v_rot_, h.data(), 0, h.size() * sizeof(float));
        }
    }

    const uint32_t total_blocks = cfg.gpu_blocks + cfg.host_blocks;
    blocks_.assign(total_blocks, BlockEntry{});
    free_block_ids_.reserve(total_blocks);
    for (uint32_t i = total_blocks; i > 0; --i) {
        free_block_ids_.push_back(i - 1);
    }
    seqs_.assign(static_cast<size_t>(cfg.n_seq_max), SeqState{});
    seqs_[0].active = true;
    seqs_[0].seq_gen = 1;
    allocated_ = true;
    return PagedKvStatus::Ok;
}

void PagedKvCache::set_fault_config(const PagedKvFaultConfig & fc) {
    std::lock_guard<std::mutex> lk(mu_);
    fault_ = fc;
    alloc_calls_ = 0;
    copy_calls_ = 0;
}

PagedKvFaultConfig PagedKvCache::fault_config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return fault_;
}

int32_t PagedKvCache::tier_slot_capacity(KvTier tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    return static_cast<int32_t>(s.total_blocks * cfg_.block_size);
}

ggml_tensor * PagedKvCache::k_layer(int32_t il, KvTier tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    if (il < 0 || static_cast<size_t>(il) >= s.k_layers.size()) { return nullptr; }
    return s.k_layers[static_cast<size_t>(il)];
}

ggml_tensor * PagedKvCache::v_layer(int32_t il, KvTier tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    if (il < 0 || static_cast<size_t>(il) >= s.v_layers.size()) { return nullptr; }
    return s.v_layers[static_cast<size_t>(il)];
}

ggml_tensor * PagedKvCache::build_k_read_view(ggml_context * ctx, int32_t il, KvTier tier, int32_t n_kv) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    ggml_tensor * base = s.k_layers[static_cast<size_t>(il)];
    const int32_t cap = static_cast<int32_t>(s.total_blocks * cfg_.block_size);
    const int32_t rows = std::min(n_kv, cap);
    ggml_tensor * v = ggml_view_2d(ctx, base, base->ne[0], rows, base->nb[1], 0);
    return ggml_reshape_3d(ctx, v, cfg_.head_dim_k, cfg_.n_head_kv, rows);
}

ggml_tensor * PagedKvCache::build_v_read_view(ggml_context * ctx, int32_t il, KvTier tier, int32_t n_kv) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    ggml_tensor * base = s.v_layers[static_cast<size_t>(il)];
    const int32_t cap = static_cast<int32_t>(s.total_blocks * cfg_.block_size);
    const int32_t rows = std::min(n_kv, cap);
    ggml_tensor * v = ggml_view_2d(ctx, base, base->ne[0], rows, base->nb[1], 0);
    return ggml_reshape_3d(ctx, v, cfg_.head_dim_v, cfg_.n_head_kv, rows);
}

std::string PagedKvCache::default_private_domain(int32_t seq_id, uint32_t seq_gen) const {
    return "__private_seq_" + std::to_string(seq_id) + "_g" + std::to_string(seq_gen);
}

PagedKvCache::BlockEntry * PagedKvCache::lookup_block_locked(BlockHandle h, PagedKvStatus & st_out) {
    if (!allocated_ || !h.valid() || h.id >= blocks_.size()) {
        st_out = PagedKvStatus::InvalidHandle;
        return nullptr;
    }
    BlockEntry & b = blocks_[h.id];
    if (b.generation != h.generation || b.state == BlockState::Free) {
        st_out = PagedKvStatus::StaleHandle;
        return nullptr;
    }
    st_out = PagedKvStatus::Ok;
    return &b;
}

const PagedKvCache::BlockEntry * PagedKvCache::lookup_block_locked(BlockHandle h, PagedKvStatus & st_out) const {
    if (!allocated_ || !h.valid() || h.id >= blocks_.size()) {
        st_out = PagedKvStatus::InvalidHandle;
        return nullptr;
    }
    const BlockEntry & b = blocks_[h.id];
    if (b.generation != h.generation || b.state == BlockState::Free) {
        st_out = PagedKvStatus::StaleHandle;
        return nullptr;
    }
    st_out = PagedKvStatus::Ok;
    return &b;
}

PagedKvStatus PagedKvCache::alloc_tier_slot_locked(KvTier tier, uint32_t & out_slot) {
    TierSlab & s = slab(tier);
    if (s.total_blocks == 0) { return PagedKvStatus::Unsupported; }
    if (tier == KvTier::Gpu && fault_.force_gpu_exhaustion) {
        return PagedKvStatus::OutOfMemory;
    }
    for (uint32_t i = 0; i < s.total_blocks; ++i) {
        if (!s.slot_used[i]) {
            s.slot_used[i] = true;
            out_slot = i;
            return PagedKvStatus::Ok;
        }
    }
    return PagedKvStatus::OutOfMemory;
}

void PagedKvCache::free_tier_slot_locked(KvTier tier, uint32_t slot) {
    TierSlab & s = slab(tier);
    if (slot < s.slot_used.size()) {
        s.slot_used[slot] = false;
    }
}

void PagedKvCache::unindex_prefix_locked(uint32_t block_id) {
    if (block_id >= blocks_.size()) { return; }
    BlockEntry & b = blocks_[block_id];
    if (!b.has_prefix_key) { return; }
    auto it = prefix_index_.find(b.prefix_hash);
    if (it != prefix_index_.end()) {
        auto & vec = it->second;
        vec.erase(std::remove(vec.begin(), vec.end(), block_id), vec.end());
        if (vec.empty()) {
            prefix_index_.erase(it);
        }
    }
    b.has_prefix_key = false;
    b.prefix_hash = 0;
    b.prefix_key = {};
}

uint32_t PagedKvCache::reclaim_unused_locked(KvTier tier, uint32_t max_count) {
    if (max_count == 0) { return 0; }
    // Collect unreferenced, unpinned, non-migrating SharedImmutable blocks on `tier` in LRU order.
    std::vector<uint32_t> victims;
    for (uint32_t i = 0; i < static_cast<uint32_t>(blocks_.size()); ++i) {
        const BlockEntry & b = blocks_[i];
        if (b.tier == tier && b.state == BlockState::SharedImmutable && b.ref_count == 0 && b.exec_pins == 0 && !b.mig_pending) {
            victims.push_back(i);
        }
    }
    std::sort(victims.begin(), victims.end(), [&](uint32_t a, uint32_t c) {
        return blocks_[a].last_access_tick < blocks_[c].last_access_tick;
    });
    uint32_t reclaimed = 0;
    for (uint32_t id : victims) {
        if (reclaimed >= max_count) { break; }
        BlockEntry & b = blocks_[id];
        unindex_prefix_locked(id);
        free_tier_slot_locked(b.tier, b.slot_index);
        b.state = BlockState::Free;
        b.sealed_prefix = false;
        b.valid_tokens = 0;
        b.checksum = 0;
        b.slot_index = 0;
        b.generation = next_generation(b.generation);
        free_block_ids_.push_back(id);
        counters_.reclaims += 1;
        reclaimed += 1;
    }
    return reclaimed;
}

uint32_t PagedKvCache::reclaim_unused_blocks(KvTier tier, uint32_t max_count) {
    std::lock_guard<std::mutex> lk(mu_);
    return reclaim_unused_locked(tier, max_count);
}

PagedKvStatus PagedKvCache::allocate_block_locked(KvTier tier, BlockHandle & out_h, std::string * err_out) {
    out_h = {};
    if (!allocated_) {
        set_err(err_out, "paged KV cache not allocated");
        return PagedKvStatus::InvalidArgument;
    }
    if (tier == KvTier::Gpu && !has_gpu_) {
        set_err(err_out, "GPU tier unavailable");
        return PagedKvStatus::Unsupported;
    }
    if (slab(tier).total_blocks == 0) {
        set_err(err_out, "requested KV tier has zero blocks");
        return PagedKvStatus::Unsupported;
    }
    const int32_t call_idx = alloc_calls_++;
    if (fault_.fail_alloc_on_call >= 0 && call_idx == fault_.fail_alloc_on_call) {
        counters_.alloc_failures += 1;
        set_err(err_out, "injected allocation failure");
        return PagedKvStatus::OutOfMemory;
    }

    uint32_t slot = 0;
    PagedKvStatus st = alloc_tier_slot_locked(tier, slot);
    if (st == PagedKvStatus::OutOfMemory && !(tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
        if (reclaim_unused_locked(tier, 1) > 0) {
            st = alloc_tier_slot_locked(tier, slot);
        }
    }
    if (st != PagedKvStatus::Ok) {
        counters_.alloc_failures += 1;
        set_err(err_out, "no free physical slots on requested KV tier");
        return st;
    }
    if (free_block_ids_.empty()) {
        // Attempt reclaim on the other tier to free a logical BlockEntry descriptor if needed.
        const KvTier other = (tier == KvTier::Gpu) ? KvTier::Host : KvTier::Gpu;
        reclaim_unused_locked(other, 1);
    }
    if (free_block_ids_.empty()) {
        free_tier_slot_locked(tier, slot);
        counters_.alloc_failures += 1;
        set_err(err_out, "no free logical block descriptors");
        return PagedKvStatus::OutOfMemory;
    }

    const uint32_t id = free_block_ids_.back();
    free_block_ids_.pop_back();
    BlockEntry & b = blocks_[id];
    b.state = BlockState::PrivateWritable;
    b.tier = tier;
    b.slot_index = slot;
    b.ref_count = 1;
    b.exec_pins = 0;
    b.valid_tokens = 0;
    b.sealed_prefix = false;
    b.has_prefix_key = false;
    b.prefix_hash = 0;
    b.prefix_key = {};
    b.checksum = 0;
    b.last_access_tick = ++tick_;
    b.mig_prev_state = BlockState::Free;
    b.mig_event = nullptr;
    b.mig_pending = false;

    out_h.id = id;
    out_h.generation = b.generation;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::allocate_block(KvTier tier, BlockHandle & out_h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return allocate_block_locked(tier, out_h, err_out);
}

PagedKvStatus PagedKvCache::retain_block(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->ref_count == std::numeric_limits<uint32_t>::max()) {
        set_err(err_out, "ref_count overflow");
        return PagedKvStatus::RefCountOverflow;
    }
    b->ref_count += 1;
    if (b->ref_count > 1 && b->state == BlockState::PrivateWritable) {
        b->state = BlockState::SharedImmutable;
    }
    b->last_access_tick = ++tick_;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::release_block_locked(BlockHandle h, std::string * err_out) {
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->ref_count == 0) {
        set_err(err_out, "ref_count underflow");
        return PagedKvStatus::RefCountUnderflow;
    }
    if (b->ref_count == 1 && b->exec_pins > 0 && !(b->sealed_prefix && cfg_.enable_prefix_cache)) {
        set_err(err_out, "cannot free pinned block while execution is in flight");
        return PagedKvStatus::BlockPinned;
    }
    if (b->ref_count == 1 && b->state == BlockState::Migrating && !(b->sealed_prefix && cfg_.enable_prefix_cache)) {
        set_err(err_out, "cannot free block while migration is active");
        return PagedKvStatus::TransferIncomplete;
    }
    b->ref_count -= 1;
    b->last_access_tick = ++tick_;

    if (b->ref_count == 0) {
        if (b->sealed_prefix && b->has_prefix_key && cfg_.enable_prefix_cache) {
            // Keep in bounded evictable LRU prefix cache until evicted/reclaimed.
            b->state = BlockState::SharedImmutable;
            if (cfg_.max_cached_blocks > 0) {
                uint32_t cached = 0;
                for (const auto & e : blocks_) {
                    if (e.state == BlockState::SharedImmutable && e.ref_count == 0) { ++cached; }
                }
                if (cached > cfg_.max_cached_blocks) {
                    const uint32_t to_evict = cached - cfg_.max_cached_blocks;
                    uint32_t done = reclaim_unused_locked(KvTier::Host, to_evict);
                    if (done < to_evict) {
                        reclaim_unused_locked(KvTier::Gpu, to_evict - done);
                    }
                }
            }
            return PagedKvStatus::Ok;
        }
        unindex_prefix_locked(h.id);
        free_tier_slot_locked(b->tier, b->slot_index);
        b->state = BlockState::Free;
        b->sealed_prefix = false;
        b->valid_tokens = 0;
        b->checksum = 0;
        b->slot_index = 0;
        b->generation = next_generation(b->generation);
        free_block_ids_.push_back(h.id);
        counters_.reclaims += 1;
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::release_block(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return release_block_locked(h, err_out);
}

PagedKvStatus PagedKvCache::pin_block(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->exec_pins == std::numeric_limits<uint32_t>::max()) {
        set_err(err_out, "exec_pins overflow");
        return PagedKvStatus::RefCountOverflow;
    }
    b->exec_pins += 1;
    b->last_access_tick = ++tick_;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::unpin_block(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->exec_pins == 0) {
        set_err(err_out, "exec_pins underflow");
        return PagedKvStatus::RefCountUnderflow;
    }
    b->exec_pins -= 1;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::inspect_block(BlockHandle h, PagedBlockInfo & out_info) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return st; }
    out_info.handle = h;
    out_info.state = b->state;
    out_info.tier = b->tier;
    out_info.slot_index = b->slot_index;
    out_info.ref_count = b->ref_count;
    out_info.exec_pins = b->exec_pins;
    out_info.valid_tokens = b->valid_tokens;
    out_info.sealed_prefix = b->sealed_prefix;
    out_info.migration_active = (b->state == BlockState::Migrating);
    out_info.checksum = b->checksum;
    out_info.last_access_tick = b->last_access_tick;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::create_seq(int32_t requested_seq_id, int32_t & out_seq_id, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    out_seq_id = -1;
    if (!allocated_) {
        set_err(err_out, "paged KV cache not allocated");
        return PagedKvStatus::InvalidArgument;
    }
    int32_t chosen = requested_seq_id;
    if (chosen < 0) {
        if (chosen != -1) {
            set_err(err_out, "invalid negative seq_id");
            return PagedKvStatus::InvalidArgument;
        }
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            if (!seqs_[static_cast<size_t>(s)].active) {
                chosen = s;
                break;
            }
        }
        if (chosen < 0) {
            set_err(err_out, "no free sequence slots");
            return PagedKvStatus::OutOfMemory;
        }
    } else if (chosen >= cfg_.n_seq_max) {
        set_err(err_out, "seq_id exceeds n_seq_max");
        return PagedKvStatus::InvalidArgument;
    } else if (seqs_[static_cast<size_t>(chosen)].active) {
        set_err(err_out, "seq_id already active");
        return PagedKvStatus::InvalidArgument;
    }
    SeqState & sq = seqs_[static_cast<size_t>(chosen)];
    sq.active = true;
    sq.seq_gen = next_generation(sq.seq_gen);
    sq.n_used = 0;
    sq.isolation_domain.clear();
    sq.token_ids.clear();
    sq.blocks.clear();
    out_seq_id = chosen;
    return PagedKvStatus::Ok;
}

void PagedKvCache::release_seq_blocks_locked(SeqState & s) {
    for (const auto & h : s.blocks) {
        if (h.valid()) {
            release_block_locked(h, nullptr);
        }
    }
    s.blocks.clear();
    s.token_ids.clear();
    s.n_used = 0;
}

PagedKvStatus PagedKvCache::destroy_seq(int32_t seq_id, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    for (const auto & h : sq.blocks) {
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(h, st);
        if (b && b->ref_count == 1 && b->exec_pins > 0 && !(b->sealed_prefix && cfg_.enable_prefix_cache)) {
            set_err(err_out, "cannot destroy sequence with pinned in-flight block");
            return PagedKvStatus::BlockPinned;
        }
    }
    release_seq_blocks_locked(sq);
    sq.isolation_domain.clear();
    sq.active = false;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::reset_seq(int32_t seq_id, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    for (const auto & h : sq.blocks) {
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(h, st);
        if (b && b->ref_count == 1 && b->exec_pins > 0 && !(b->sealed_prefix && cfg_.enable_prefix_cache)) {
            set_err(err_out, "cannot reset sequence with pinned in-flight block");
            return PagedKvStatus::BlockPinned;
        }
    }
    release_seq_blocks_locked(sq);
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::set_seq_isolation_domain(int32_t seq_id, const std::string & domain, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    if (seqs_[static_cast<size_t>(seq_id)].n_used > 0 && seqs_[static_cast<size_t>(seq_id)].isolation_domain != domain) {
        set_err(err_out, "cannot change isolation_domain after sequence owns KV state");
        return PagedKvStatus::InvalidArgument;
    }
    seqs_[static_cast<size_t>(seq_id)].isolation_domain = domain;
    return PagedKvStatus::Ok;
}

std::string PagedKvCache::seq_isolation_domain(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        return {};
    }
    const SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    return sq.isolation_domain.empty() ? default_private_domain(seq_id, sq.seq_gen) : sq.isolation_domain;
}

bool PagedKvCache::is_seq_active(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_ && seq_id >= 0 && seq_id < cfg_.n_seq_max && seqs_[static_cast<size_t>(seq_id)].active;
}

int32_t PagedKvCache::seq_n_used(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) { return 0; }
    return seqs_[static_cast<size_t>(seq_id)].n_used;
}

int32_t PagedKvCache::seq_pos_max(int32_t seq_id) const {
    return seq_n_used(seq_id) - 1;
}

std::vector<BlockHandle> PagedKvCache::seq_block_handles(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) { return {}; }
    return seqs_[static_cast<size_t>(seq_id)].blocks;
}

PagedKvStatus PagedKvCache::resolve_position(
        int32_t       seq_id,
        int32_t       pos,
        KvTier &      out_tier,
        int64_t &     out_phys_slot,
        BlockHandle * out_h) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        return PagedKvStatus::InactiveSequence;
    }
    const SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    if (pos < 0 || pos >= sq.n_used) {
        return PagedKvStatus::InvalidArgument;
    }
    const uint32_t lb = static_cast<uint32_t>(pos) / cfg_.block_size;
    const uint32_t off = static_cast<uint32_t>(pos) % cfg_.block_size;
    if (lb >= sq.blocks.size()) { return PagedKvStatus::InternalError; }
    const BlockHandle h = sq.blocks[lb];
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return st; }
    if (b->state == BlockState::Migrating && b->mig_pending) {
        return PagedKvStatus::TransferIncomplete;
    }
    out_tier = b->tier;
    out_phys_slot = static_cast<int64_t>(b->slot_index) * static_cast<int64_t>(cfg_.block_size) + static_cast<int64_t>(off);
    if (out_h) { *out_h = h; }
    return PagedKvStatus::Ok;
}

bool PagedKvCache::try_get_slab_offset_locked(
        KvTier   tier,
        uint32_t slot,
        int32_t  il,
        bool     is_k,
        size_t & out_off,
        size_t & out_bytes) const {
    const TierSlab & s = slab(tier);
    if (il < 0 || static_cast<size_t>(il) >= s.k_layers.size() || slot >= s.total_blocks) {
        return false;
    }
    const size_t row_bytes = is_k ? k_row_bytes_ : v_row_bytes_;
    size_t row_start = 0;
    if (!checked_mul_sz(slot, cfg_.block_size, row_start) ||
        !checked_mul_sz(row_start, row_bytes, out_off) ||
        !checked_mul_sz(cfg_.block_size, row_bytes, out_bytes)) {
        return false;
    }
    return true;
}

uint64_t PagedKvCache::compute_checksum_locked(const BlockEntry & b) const {
    uint64_t h = 14695981039346656037ULL;
    const TierSlab & s = slab(b.tier);
    const uint32_t n_rows = std::min(b.valid_tokens, cfg_.block_size);
    if (n_rows == 0) { return h; }
    std::vector<uint8_t> tmp;
    for (int32_t il = 0; il < static_cast<int32_t>(cfg_.n_layers); ++il) {
        for (int is_k = 0; is_k < 2; ++is_k) {
            size_t off = 0, full_bytes = 0;
            if (!try_get_slab_offset_locked(b.tier, b.slot_index, il, is_k == 1, off, full_bytes)) { return 0; }
            const size_t nbytes = static_cast<size_t>(n_rows) * (is_k ? k_row_bytes_ : v_row_bytes_);
            ggml_tensor * t = is_k ? s.k_layers[static_cast<size_t>(il)] : s.v_layers[static_cast<size_t>(il)];
            if (b.tier == KvTier::Host) {
                const uint8_t * ptr = static_cast<const uint8_t *>(t->data) + off;
                h = fnv1a_update(h, ptr, nbytes);
            } else {
                tmp.resize(nbytes);
                ggml_backend_tensor_get(t, tmp.data(), off, nbytes);
                h = fnv1a_update(h, tmp.data(), nbytes);
            }
        }
    }
    return h;
}

uint64_t PagedKvCache::compute_block_checksum(BlockHandle h) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return 0; }
    return compute_checksum_locked(*b);
}

void PagedKvCache::refresh_stats_locked(PagedKvStats & out) const {
    out = counters_;
    out.block_size = cfg_.block_size;
    out.gpu_blocks_total = cfg_.gpu_blocks;
    out.host_blocks_total = cfg_.host_blocks;
    out.gpu_bytes_total = gpu_slab_.total_bytes;
    out.host_bytes_total = host_slab_.total_bytes;
    out.gpu_blocks_used = 0;
    out.gpu_blocks_pinned = 0;
    out.host_blocks_used = 0;
    out.host_blocks_pinned = 0;
    out.shared_blocks = 0;
    out.cached_unreferenced = 0;
    out.migrating_blocks = 0;
    out.active_sequences = 0;
    out.total_logical_tokens = 0;

    for (const auto & b : blocks_) {
        if (b.state == BlockState::Free) { continue; }
        if (b.tier == KvTier::Gpu) {
            out.gpu_blocks_used += 1;
            if (b.exec_pins > 0) { out.gpu_blocks_pinned += 1; }
        } else {
            out.host_blocks_used += 1;
            if (b.exec_pins > 0) { out.host_blocks_pinned += 1; }
        }
        if (b.state == BlockState::SharedImmutable) {
            if (b.ref_count == 0) { out.cached_unreferenced += 1; }
            else if (b.ref_count > 1) { out.shared_blocks += 1; }
        } else if (b.state == BlockState::Migrating) {
            out.migrating_blocks += 1;
        }
    }
    for (const auto & s : seqs_) {
        if (!s.active) { continue; }
        out.active_sequences += 1;
        out.total_logical_tokens += static_cast<uint64_t>(s.n_used);
    }
    const uint64_t row_all_layers = static_cast<uint64_t>(k_row_bytes_ + v_row_bytes_) * static_cast<uint64_t>(cfg_.n_layers);
    out.logical_kv_bytes = out.total_logical_tokens * row_all_layers;
    out.physical_kv_bytes_used = static_cast<uint64_t>(out.gpu_blocks_used + out.host_blocks_used) * block_bytes_all_layers_;
}

PagedKvStats PagedKvCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStats out{};
    refresh_stats_locked(out);
    return out;
}

bool PagedKvCache::check_invariants(std::string * err_out) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) { return true; }

    std::vector<uint32_t> expected_refs(blocks_.size(), 0);
    for (size_t sid = 0; sid < seqs_.size(); ++sid) {
        const SeqState & sq = seqs_[sid];
        if (!sq.active) {
            if (!sq.blocks.empty() || sq.n_used != 0) {
                return set_err(err_out, "inactive sequence still holds blocks or tokens");
            }
            continue;
        }
        if (static_cast<int32_t>(sq.token_ids.size()) != sq.n_used) {
            return set_err(err_out, "sequence token_ids size != n_used");
        }
        const size_t expected_blks = sq.n_used == 0 ? 0u : (static_cast<size_t>(sq.n_used) + cfg_.block_size - 1u) / cfg_.block_size;
        if (sq.blocks.size() != expected_blks) {
            return set_err(err_out, "sequence block table length mismatch");
        }
        for (size_t lb = 0; lb < sq.blocks.size(); ++lb) {
            const BlockHandle h = sq.blocks[lb];
            PagedKvStatus st = PagedKvStatus::Ok;
            const BlockEntry * b = lookup_block_locked(h, st);
            if (!b) {
                return set_err(err_out, "sequence references invalid/stale block handle");
            }
            if (b->ref_count == 0) {
                return set_err(err_out, "sequence references block with ref_count == 0");
            }
            expected_refs[h.id] += 1;
        }
    }

    uint32_t free_count = 0;
    std::vector<bool> gpu_seen(gpu_slab_.total_blocks, false);
    std::vector<bool> host_seen(host_slab_.total_blocks, false);
    for (uint32_t id = 0; id < static_cast<uint32_t>(blocks_.size()); ++id) {
        const BlockEntry & b = blocks_[id];
        if (b.generation == 0) {
            return set_err(err_out, "block has invalid generation == 0");
        }
        if (b.state == BlockState::Free) {
            ++free_count;
            if (b.ref_count != 0 || b.exec_pins != 0 || b.has_prefix_key || b.mig_pending) {
                return set_err(err_out, "free block retains ref/pin/prefix/migration state");
            }
            continue;
        }
        if (b.ref_count < expected_refs[id]) {
            return set_err(err_out, "block ref_count under-counts sequence references at id=" + std::to_string(id));
        }
        if (b.state == BlockState::PrivateWritable && b.ref_count != 1) {
            return set_err(err_out, "PrivateWritable block does not have ref_count == 1");
        }
        if (b.valid_tokens > cfg_.block_size) {
            return set_err(err_out, "block valid_tokens exceeds block_size");
        }
        auto & seen = (b.tier == KvTier::Gpu) ? gpu_seen : host_seen;
        if (b.slot_index >= seen.size() || seen[b.slot_index] || !slab(b.tier).slot_used[b.slot_index]) {
            return set_err(err_out, "duplicate or unmarked physical slab slot ownership");
        }
        seen[b.slot_index] = true;
        if (b.mig_pending) {
            auto & dseen = (b.mig_dst_tier == KvTier::Gpu) ? gpu_seen : host_seen;
            if (b.mig_dst_slot >= dseen.size() || dseen[b.mig_dst_slot] || !slab(b.mig_dst_tier).slot_used[b.mig_dst_slot]) {
                return set_err(err_out, "migration destination slot ownership mismatch");
            }
            dseen[b.mig_dst_slot] = true;
        }
    }
    if (free_count != static_cast<uint32_t>(free_block_ids_.size())) {
        return set_err(err_out, "free_block_ids size mismatch");
    }
    for (uint32_t i = 0; i < gpu_slab_.total_blocks; ++i) {
        if (gpu_slab_.slot_used[i] != gpu_seen[i]) {
            return set_err(err_out, "GPU slab slot_used leak or mismatch");
        }
    }
    for (uint32_t i = 0; i < host_slab_.total_blocks; ++i) {
        if (host_slab_.slot_used[i] != host_seen[i]) {
            return set_err(err_out, "Host slab slot_used leak or mismatch");
        }
    }
    return true;
}

} // namespace zwaan::native
