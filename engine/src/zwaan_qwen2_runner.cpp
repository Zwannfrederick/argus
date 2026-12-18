// Zwaan Native Qwen2 Dense Graph Execution Runtime (G3.4 / G3.5 / G3.7 / G3.8 / G3.10 / G3-P).
// Zero llama.cpp dependencies (uses libggml compute substrate + Zwaan G2/G3 native components).

#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <thread>

namespace zwaan::native {

namespace {

inline uint64_t elapsed_us(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

inline const char * getenv_zwaan_or_argus(const char * zwaan_key, const char * argus_key) {
    if (const char * v = std::getenv(zwaan_key); v && v[0] != '\0') { return v; }
    return std::getenv(argus_key);
}

// IEEE-754 float32 -> float16 conversion for causal mask values (0.0f and -INF).
inline uint16_t f32_to_f16_mask(float v) {
    if (v == 0.0f) { return 0x0000u; }
    if (std::isinf(v) && v < 0.0f) { return 0xFC00u; } // -INFINITY in IEEE-754 binary16
    return ggml_fp32_to_fp16(v);
}

} // namespace

Qwen2Runner::~Qwen2Runner() {
    set_abort_callback(nullptr, nullptr);
    release_last_temp_graph();
    invalidate_cached_graph();
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    pinned_logits_.release();
    pinned_embd_.release();
    pinned_tokens_.release();
    pinned_pos_.release();
    pinned_kv_idxs_.release();
    pinned_out_ids_.release();
    pinned_mask_.release();
    pinned_scalars_.release();
    kv_.destroy();
    pool_.destroy_all();
    if (gpu_backend_) {
        ggml_backend_free(gpu_backend_);
        gpu_backend_ = nullptr;
    }
    if (cpu_backend_) {
        ggml_backend_free(cpu_backend_);
        cpu_backend_ = nullptr;
    }
}

bool Qwen2Runner::check_aborted() const {
    if (cancel_flag_.load(std::memory_order_acquire)) {
        return true;
    }
    NativeAbortCallbackFn cb = nullptr;
    void * ud = nullptr;
    {
        std::lock_guard<std::mutex> lk(cb_mu_);
        cb = abort_cb_;
        ud = abort_ud_;
        if (cb) {
            cb_inflight_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    bool aborted = false;
    if (cb) {
        aborted = cb(ud);
        cb_inflight_.fetch_sub(1, std::memory_order_release);
    }
    return aborted;
}

bool Qwen2Runner::ggml_abort_trampoline(void * data) {
    auto * self = static_cast<Qwen2Runner *>(data);
    if (!self) { return false; }
    if (self->check_aborted()) {
        self->eval_aborted_.store(true, std::memory_order_release);
        return true;
    }
    return false;
}

bool Qwen2Runner::ggml_eval_observe_trampoline(ggml_tensor * t, bool ask, void * user_data) {
    auto * self = static_cast<Qwen2Runner *>(user_data);
    if (!self) { return true; }
    if (ask) {
        if (self->check_aborted()) {
            self->eval_aborted_.store(true, std::memory_order_release);
            return true;
        }
        if (!self->node_observer_ || !t || t->name[0] == '\0') { return false; }
        return !self->node_filter_ || self->node_filter_(std::string(t->name));
    }
    if (self->check_aborted()) {
        self->eval_aborted_.store(true, std::memory_order_release);
        return false;
    }
    if (self->node_observer_ && t && t->name[0] != '\0') {
        self->node_observer_(std::string(t->name), t);
    }
    return true;
}

void Qwen2Runner::invalidate_cached_graph() {
    if (cached_decode_.gctx) {
        ggml_free(cached_decode_.gctx);
    }
    cached_decode_ = GraphHandles{};
    cached_mask_pos_ = -2;
    cached_mask_nkv_ = 0;
    last_logits_tensor_ = nullptr;
    logits_host_valid_  = false;
    gpu_argmax_ready_   = false;
}

void Qwen2Runner::release_last_temp_graph() {
    if (last_temp_gh_.gctx) {
        ggml_free(last_temp_gh_.gctx);
    }
    last_temp_gh_ = GraphHandles{};
    last_logits_tensor_ = nullptr;
    logits_host_valid_  = false;
    gpu_argmax_ready_   = false;
}

void Qwen2Runner::ensure_host_logits() const {
    if (logits_host_valid_ || !last_logits_tensor_ || n_outputs_ <= 0) {
        return;
    }
    const size_t bytes = static_cast<size_t>(n_outputs_) *
                         static_cast<size_t>(model_->arch().n_vocab) * sizeof(float);
    pinned_logits_.ensure_bytes(bytes);
    ggml_backend_tensor_get(last_logits_tensor_, pinned_logits_.data(), 0, bytes);
    logits_host_valid_ = true;
}

void Qwen2Runner::set_cpu_threads(int32_t n_threads) {
    const int32_t clamped = std::max<int32_t>(1, n_threads);
    if (set_n_threads_fn_ && cpu_backend_ && cur_threads_ != clamped) {
        set_n_threads_fn_(cpu_backend_, clamped);
        cur_threads_ = clamped;
    }
}

bool Qwen2Runner::can_use_host_embd(bool need_eval_cb) const {
    // Keep ggml_get_rows inside graph when node_observer_ is active so "inp_embd" fires as an observed node.
    return host_embd_cap_ && !need_eval_cb;
}

bool Qwen2Runner::dequant_tokens_to_host(const int32_t * tokens, int32_t n_tokens, float * dst) const {
    const ggml_tensor * te = model_->tok_embd();
    if (!te || !te->data || !dst) { return false; }
    const int64_t n_embd = model_->arch().n_embd;
    const size_t  row_nb = te->nb[1];
    const uint8_t * base = static_cast<const uint8_t *>(te->data);

    if (te->type == GGML_TYPE_F32) {
        const size_t row_bytes = static_cast<size_t>(n_embd) * sizeof(float);
        for (int32_t i = 0; i < n_tokens; ++i) {
            std::memcpy(dst + static_cast<size_t>(i) * n_embd,
                        base + static_cast<size_t>(tokens[i]) * row_nb,
                        row_bytes);
        }
        return true;
    }

    const ggml_type_traits * traits = ggml_get_type_traits(te->type);
    if (!traits || !traits->to_float) { return false; }
    for (int32_t i = 0; i < n_tokens; ++i) {
        traits->to_float(base + static_cast<size_t>(tokens[i]) * row_nb,
                         dst + static_cast<size_t>(i) * n_embd,
                         n_embd);
    }
    return true;
}

bool Qwen2Runner::resolve_attention_dispatch(std::string & err_out) {
    const auto & arch = model_->arch();
    const bool kv_quantized = ggml_is_quantized(cfg_.kv_type_k) || ggml_is_quantized(cfg_.kv_type_v);
    const bool kv_is_f32    = (cfg_.kv_type_k == GGML_TYPE_F32 || cfg_.kv_type_v == GGML_TYPE_F32);

    auto backend_supports_fa = [&](ggml_backend_t be) -> bool {
        if (!be || kv_is_f32) { return false; }
        std::vector<uint8_t> tmp(ggml_tensor_overhead() * 16 + 2048);
        ggml_init_params gp{tmp.size(), tmp.data(), true};
        ggml_context * pctx = ggml_init(gp);
        if (!pctx) { return false; }
        ggml_tensor * q = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, arch.head_dim_k, 1, arch.n_head, 1);
        ggml_tensor * k = ggml_new_tensor_4d(pctx, cfg_.kv_type_k, arch.head_dim_k, 256, arch.n_head_kv, 1);
        ggml_tensor * v = ggml_new_tensor_4d(pctx, cfg_.kv_type_v, arch.head_dim_v, 256, arch.n_head_kv, 1);
        ggml_tensor * m = ggml_new_tensor_4d(pctx, GGML_TYPE_F16, 256, 1, 1, 1);
        ggml_tensor * fa = ggml_flash_attn_ext(
            pctx, q, k, v, m, 1.0f / std::sqrt(static_cast<float>(arch.head_dim_k)), 0.0f, 0.0f);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        const bool ok = ggml_backend_supports_op(be, fa);
        ggml_free(pctx);
        return ok;
    };

    ggml_backend_t attn_be = (gpu_backend_ && cfg_.kv_offload) ? gpu_backend_ : cpu_backend_;
    const bool fa_supported = backend_supports_fa(attn_be);

    if (cfg_.attn_dispatch == AttentionDispatch::FlashAttn) {
        if (!fa_supported) {
            err_out = "FlashAttention requested but unsupported by target backend for head_dim=" +
                      std::to_string(arch.head_dim_k) + " / KV types (" +
                      ggml_type_name(cfg_.kv_type_k) + "/" + ggml_type_name(cfg_.kv_type_v) + ")";
            return false;
        }
        use_flash_attn_ = true;
        return true;
    }
    if (cfg_.attn_dispatch == AttentionDispatch::Standard) {
        if (kv_quantized && ggml_is_quantized(cfg_.kv_type_v)) {
            err_out = "Standard attention unsupported with quantized V KV cache (" +
                      std::string(ggml_type_name(cfg_.kv_type_v)) + "); enable FlashAttention";
            return false;
        }
        use_flash_attn_ = false;
        return true;
    }

    if (fa_supported) {
        use_flash_attn_ = true;
        return true;
    }
    if (kv_quantized && ggml_is_quantized(cfg_.kv_type_v)) {
        err_out = "No supported attention path for quantized V KV cache on target backend";
        return false;
    }
    use_flash_attn_ = false;
    return true;
}

ExecResult Qwen2Runner::create(
        const NativeWeightModel &      model,
        const Qwen2ContextConfig &     cfg,
        std::unique_ptr<Qwen2Runner> & out_runner) {
    out_runner.reset();
    if (model.arch().kind != ArchKind::Qwen2Dense) {
        return {ExecStatus::Unsupported, "Qwen2Runner only supports ArchKind::Qwen2Dense"};
    }
    if (cfg.n_ctx <= 0 || cfg.n_ubatch <= 0) {
        return {ExecStatus::InvalidArgument, "n_ctx and n_ubatch must be positive"};
    }

    ensure_ggml_backends_loaded();
    auto r = std::make_unique<Qwen2Runner>();
    r->model_ = &model;
    r->cfg_   = cfg;
    r->cfg_.n_ubatch = std::min<int32_t>(cfg.n_ubatch, cfg.n_ctx);
    if (cfg.pool_budget_bytes > 0) {
        r->pool_.set_max_budget_bytes(cfg.pool_budget_bytes);
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        return {ExecStatus::InternalError, "no GGML CPU backend device available"};
    }
    r->cpu_backend_ = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!r->cpu_backend_) {
        return {ExecStatus::InternalError, "failed to initialize GGML CPU backend"};
    }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    if (cpu_reg) {
        r->set_n_threads_fn_ = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads"));
        r->cpu_abort_fn_ = reinterpret_cast<ggml_backend_set_abort_callback_t>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_abort_callback"));
    }
    r->set_cpu_threads(cfg.n_threads);
    if (r->cpu_abort_fn_) {
        r->cpu_abort_fn_(r->cpu_backend_, &Qwen2Runner::ggml_abort_trampoline, r.get());
    }

    ggml_backend_dev_t gpu_dev = model.gpu_device();
    if (gpu_dev) {
        r->gpu_backend_ = ggml_backend_dev_init(gpu_dev, nullptr);
        if (!r->gpu_backend_) {
            return {ExecStatus::InternalError, "failed to initialize GGML GPU backend"};
        }
        ggml_backend_reg_t gpu_reg = ggml_backend_dev_backend_reg(gpu_dev);
        if (gpu_reg) {
            r->gpu_abort_fn_ = reinterpret_cast<ggml_backend_set_abort_callback_t>(
                ggml_backend_reg_get_proc_address(gpu_reg, "ggml_backend_set_abort_callback"));
            if (r->gpu_abort_fn_) {
                r->gpu_abort_fn_(r->gpu_backend_, &Qwen2Runner::ggml_abort_trampoline, r.get());
            }
        }
    }

    std::string attn_err;
    if (!r->resolve_attention_dispatch(attn_err)) {
        return {ExecStatus::Unsupported, attn_err};
    }

    const auto & arch = model.arch();
    KvCacheConfig kv_cfg{};
    kv_cfg.n_layers   = arch.n_layers;
    kv_cfg.n_head_kv  = arch.n_head_kv;
    kv_cfg.head_dim_k = arch.head_dim_k;
    kv_cfg.head_dim_v = arch.head_dim_v;
    kv_cfg.n_ctx      = cfg.n_ctx;
    kv_cfg.type_k     = cfg.kv_type_k;
    kv_cfg.type_v     = cfg.kv_type_v;
    kv_cfg.kv_offload = cfg.kv_offload && (gpu_dev != nullptr);
    kv_cfg.flash_attn = r->use_flash_attn_;
    {
        const char * env_rd = getenv_zwaan_or_argus("ZWAAN_KV_ROT_DISABLE", "ARGUS_KV_ROT_DISABLE");
        kv_cfg.enable_kv_rotation = !(env_rd && std::strcmp(env_rd, "1") == 0);
    }

    std::string kv_err;
    if (!r->kv_.allocate(r->pool_, gpu_dev, kv_cfg, &kv_err)) {
        const ExecStatus st = (kv_err.find("unsupported") != std::string::npos ||
                               kv_err.find("requires flash_attn") != std::string::npos)
            ? ExecStatus::Unsupported
            : ExecStatus::OutOfMemory;
        return {st, kv_err};
    }

    // Determine whether single-GPU-split host embedding dequant is safe and beneficial:
    // true when GPU holds all transformer layers + output + KV, while token_embd stays on CPU mmap.
    const auto & ms = model.stats();
    const ggml_tensor * te = model.tok_embd();
    const bool te_dequant_ok = te && te->data &&
        (te->type == GGML_TYPE_F32 ||
         (ggml_get_type_traits(te->type) && ggml_get_type_traits(te->type)->to_float != nullptr));
    r->host_embd_cap_ = (r->gpu_backend_ != nullptr)
                     && r->kv_.on_gpu()
                     && !ms.tok_embd_on_gpu
                     && ms.output_on_gpu
                     && (ms.offloaded_layers == static_cast<uint32_t>(arch.n_layers))
                     && te_dequant_ok;

    // Capability check for GPU-side greedy argmax + finite guard (eliminates 608 KB D2H + CPU scan).
    if (r->gpu_backend_ && ms.output_on_gpu) {
        const char * env_ga = getenv_zwaan_or_argus("ZWAAN_NATIVE_GPU_ARGMAX", "ARGUS_NATIVE_GPU_ARGMAX");
        if (!env_ga || std::strcmp(env_ga, "0") != 0) {
            std::vector<uint8_t> tmp(ggml_tensor_overhead() * 8 + 1024);
            ggml_init_params gp{tmp.size(), tmp.data(), true};
            if (ggml_context * pctx = ggml_init(gp)) {
                ggml_tensor * lg = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, arch.n_vocab, 1);
                ggml_tensor * am = ggml_argmax(pctx, lg);
                ggml_tensor * sm = ggml_sum_rows(pctx, lg);
                r->gpu_argmax_cap_ = ggml_backend_supports_op(r->gpu_backend_, am) &&
                                     ggml_backend_supports_op(r->gpu_backend_, sm);
                ggml_free(pctx);
            }
        }
    }

    // Configure pinned host staging buffers (CUDA_Host when GPU active; pageable fallback on CPU).
    ggml_backend_buffer_type_t host_buft = gpu_dev ? ggml_backend_dev_host_buffer_type(gpu_dev) : nullptr;
    r->pinned_logits_.set_host_buft(host_buft);
    r->pinned_embd_.set_host_buft(host_buft);
    r->pinned_tokens_.set_host_buft(host_buft);
    r->pinned_pos_.set_host_buft(host_buft);
    r->pinned_kv_idxs_.set_host_buft(host_buft);
    r->pinned_out_ids_.set_host_buft(host_buft);
    r->pinned_mask_.set_host_buft(host_buft);
    r->pinned_scalars_.set_host_buft(host_buft);

    const size_t ubatch_sz = static_cast<size_t>(r->cfg_.n_ubatch);
    r->pinned_logits_.ensure_bytes(static_cast<size_t>(arch.n_vocab) * sizeof(float));
    if (r->host_embd_cap_) {
        r->pinned_embd_.ensure_bytes(ubatch_sz * static_cast<size_t>(arch.n_embd) * sizeof(float));
    }
    r->pinned_tokens_.ensure_bytes(ubatch_sz * sizeof(int32_t));
    r->pinned_pos_.ensure_bytes(ubatch_sz * sizeof(int32_t));
    r->pinned_kv_idxs_.ensure_bytes(ubatch_sz * sizeof(int64_t));
    r->pinned_out_ids_.ensure_bytes(ubatch_sz * sizeof(int32_t));
    const size_t mask_elem_bytes = r->use_flash_attn_ ? sizeof(uint16_t) : sizeof(float);
    r->pinned_mask_.ensure_bytes(ubatch_sz * static_cast<size_t>(r->kv_.kv_size_padded()) * mask_elem_bytes);
    r->pinned_scalars_.ensure_bytes(16);
    r->stats_.using_pinned_host = r->pinned_logits_.is_pinned();
    r->stats_.using_gpu_argmax  = r->gpu_argmax_cap_;

    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (r->gpu_backend_) {
        backends.push_back(r->gpu_backend_);
        bufts.push_back(ggml_backend_get_default_buffer_type(r->gpu_backend_));
    }
    backends.push_back(r->cpu_backend_);
    bufts.push_back(ggml_backend_get_default_buffer_type(r->cpu_backend_));

    const size_t graph_nodes_cap = std::max<size_t>(4096, static_cast<size_t>(arch.n_layers) * 96 + 512);
    r->sched_ = ggml_backend_sched_new(
        backends.data(), bufts.data(), static_cast<int>(backends.size()),
        graph_nodes_cap, /*parallel=*/false, /*op_offload=*/true);
    if (!r->sched_) {
        return {ExecStatus::OutOfMemory, "ggml_backend_sched_new failed"};
    }

    const size_t meta_bytes = ggml_tensor_overhead() * graph_nodes_cap
                            + ggml_graph_overhead_custom(graph_nodes_cap, false)
                            + 65536;
    r->graph_meta_buf_.resize(meta_bytes);

    // Pre-reserve compute workspace from worst-case measure graph (n_ubatch tokens, full kv_size_padded).
    GraphHandles measure{};
    std::vector<int32_t> measure_out = { r->cfg_.n_ubatch - 1 };
    if (!r->build_graph(r->cfg_.n_ubatch, r->kv_.kv_size_padded(), measure_out,
                        r->host_embd_cap_, r->gpu_argmax_cap_, measure)) {
        return {ExecStatus::InternalError, "failed to construct worst-case measure graph"};
    }
    r->pin_graph_inputs_to_gpu(measure);
    const bool reserved = ggml_backend_sched_reserve(r->sched_, measure.gf);
    ggml_free(measure.gctx);
    if (!reserved) {
        return {ExecStatus::OutOfMemory, "ggml_backend_sched_reserve failed (insufficient compute workspace)"};
    }

    if (r->gpu_backend_) {
        r->stats_.compute_workspace_gpu = ggml_backend_sched_get_buffer_size(r->sched_, r->gpu_backend_);
    }
    r->stats_.compute_workspace_cpu = ggml_backend_sched_get_buffer_size(r->sched_, r->cpu_backend_);
    r->stats_.kv_cache_bytes        = r->kv_.total_bytes();
    r->stats_.using_flash_attn      = r->use_flash_attn_;

    out_runner = std::move(r);
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::eval_ubatch(
        const int32_t *              tokens,
        int32_t                      n_tokens,
        int32_t                      pos_start,
        const std::vector<int32_t> & out_ids) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated; destroy and recreate"};
    }
    const auto & arch = model_->arch();
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= arch.n_vocab) {
            return {ExecStatus::InvalidArgument,
                    "token ID out of vocab range: " + std::to_string(tokens[i])};
        }
    }

    const KvWriteCheck wchk = kv_.check_write_range(pos_start, n_tokens);
    if (!wchk.ok) {
        const ExecStatus st = (wchk.error.find("overflow") != std::string::npos)
            ? ExecStatus::ContextOverflow : ExecStatus::InvalidArgument;
        return {st, wchk.error};
    }

    const auto t_cancel_check = std::chrono::steady_clock::now();
    if (check_aborted()) {
        stats_.last_cancel_us = elapsed_us(t_cancel_check, std::chrono::steady_clock::now());
        return {ExecStatus::Cancelled, "execution cancelled before launch"};
    }

    set_cpu_threads(n_tokens > 1 ? cfg_.n_threads_batch : cfg_.n_threads);
    eval_aborted_.store(false, std::memory_order_release);

    const int32_t prev_used = kv_.n_used();
    const int32_t n_kv = kv_.active_kv_padded(pos_start + n_tokens);

    const bool need_eval_cb = static_cast<bool>(node_observer_) || (abort_cb_ != nullptr);
    if (need_eval_cb != last_eval_cb_) {
        ggml_backend_sched_set_eval_callback(
            sched_,
            need_eval_cb ? &Qwen2Runner::ggml_eval_observe_trampoline : nullptr,
            need_eval_cb ? this : nullptr);
        last_eval_cb_ = need_eval_cb;
    }

    const bool use_host_embd  = can_use_host_embd(need_eval_cb);
    const bool use_gpu_argmax = gpu_argmax_cap_ && (out_ids.size() == 1) && !need_eval_cb;
    const bool can_cache_decode = (n_tokens == 1 && out_ids.size() == 1 && !need_eval_cb);
    const bool reusing_cached = can_cache_decode && cached_decode_.valid &&
                                cached_decode_.n_tokens == 1 &&
                                cached_decode_.n_kv == n_kv &&
                                cached_decode_.host_embd == use_host_embd &&
                                cached_decode_.gpu_argmax == use_gpu_argmax;

    GraphHandles local_gh{};
    GraphHandles * gh_ptr = nullptr;

    if (reusing_cached) {
        gh_ptr = &cached_decode_;
        logits_host_valid_  = false;
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        stats_.graph_reuses++;
        stats_.last_graph_build_us = 0;
        stats_.last_graph_alloc_us = 0;
    } else {
        release_last_temp_graph();
        invalidate_cached_graph();
        const auto t_build0 = std::chrono::steady_clock::now();
        GraphHandles & target = can_cache_decode ? cached_decode_ : local_gh;
        if (!build_graph(n_tokens, n_kv, out_ids, use_host_embd, use_gpu_argmax, target)) {
            return {ExecStatus::InternalError, "failed to build Qwen2 compute graph"};
        }
        const auto t_build1 = std::chrono::steady_clock::now();
        stats_.graph_builds++;
        stats_.last_graph_build_us = elapsed_us(t_build0, t_build1);

        const auto t_alloc0 = std::chrono::steady_clock::now();
        ggml_backend_sched_reset(sched_);
        pin_graph_inputs_to_gpu(target);
        const bool alloc_ok = ggml_backend_sched_alloc_graph(sched_, target.gf);
        const auto t_alloc1 = std::chrono::steady_clock::now();
        stats_.graph_allocs++;
        stats_.last_graph_alloc_us = elapsed_us(t_alloc0, t_alloc1);
        stats_.last_sched_splits = ggml_backend_sched_get_n_splits(sched_);

        if (!alloc_ok) {
            if (can_cache_decode) { invalidate_cached_graph(); }
            else { ggml_free(local_gh.gctx); }
            return {ExecStatus::OutOfMemory, "ggml_backend_sched_alloc_graph failed"};
        }
        gh_ptr = &target;
    }
    GraphHandles & gh = *gh_ptr;
    auto release_temp_graph_now = [&]() {
        if (!can_cache_decode && local_gh.gctx) {
            ggml_free(local_gh.gctx);
            local_gh.gctx = nullptr;
        }
    };

    // Helper: non-blocking async H2D from pinned host memory when tensor is on GPU (zero extra syncs!).
    auto set_input_pinned = [&](ggml_tensor * t, const void * pinned_src, size_t offset, size_t nbytes) {
        if (!t || nbytes == 0) { return; }
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched_, t);
        if (be && be == gpu_backend_ && pinned_logits_.is_pinned()) {
            ggml_backend_tensor_set_async(be, t, pinned_src, offset, nbytes);
        } else {
            ggml_backend_tensor_set(t, pinned_src, offset, nbytes);
        }
    };

    // 1. Upload token embeddings (host-dequantized single GPU split) OR token IDs
    if (gh.host_embd) {
        const size_t embd_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(arch.n_embd) * sizeof(float);
        pinned_embd_.ensure_bytes(embd_bytes);
        float * embd_dst = pinned_embd_.as<float>();
        if (!dequant_tokens_to_host(tokens, n_tokens, embd_dst)) {
            release_temp_graph_now();
            return {ExecStatus::InternalError, "host token embedding dequantization failed"};
        }
        set_input_pinned(gh.inp_embd, embd_dst, 0, embd_bytes);
    } else {
        const size_t tok_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
        pinned_tokens_.ensure_bytes(tok_bytes);
        std::memcpy(pinned_tokens_.data(), tokens, tok_bytes);
        set_input_pinned(gh.inp_tokens, pinned_tokens_.data(), 0, tok_bytes);
    }

    // 2. Upload positions and KV write indices (I64) from persistent pinned buffers
    const size_t pos_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
    const size_t idx_bytes = static_cast<size_t>(n_tokens) * sizeof(int64_t);
    pinned_pos_.ensure_bytes(pos_bytes);
    pinned_kv_idxs_.ensure_bytes(idx_bytes);
    int32_t * pos_ptr = pinned_pos_.as<int32_t>();
    int64_t * idx_ptr = pinned_kv_idxs_.as<int64_t>();
    for (int32_t i = 0; i < n_tokens; ++i) {
        pos_ptr[i] = pos_start + i;
        idx_ptr[i] = static_cast<int64_t>(pos_start + i);
    }
    set_input_pinned(gh.inp_pos, pos_ptr, 0, pos_bytes);
    set_input_pinned(gh.inp_kv_idxs, idx_ptr, 0, idx_bytes);

    if (gh.inp_out_id) {
        const size_t oid_bytes = out_ids.size() * sizeof(int32_t);
        pinned_out_ids_.ensure_bytes(oid_bytes);
        std::memcpy(pinned_out_ids_.data(), out_ids.data(), oid_bytes);
        set_input_pinned(gh.inp_out_id, pinned_out_ids_.data(), 0, oid_bytes);
    }

    // 3. Upload unpadded causal mask (O(1) 2-byte delta update on sequential cached decode!)
    const size_t mask_elems = static_cast<size_t>(n_kv) * static_cast<size_t>(n_tokens);
    if (use_flash_attn_) {
        const uint16_t h_zero = f32_to_f16_mask(0.0f);
        const uint16_t h_ninf = f32_to_f16_mask(-INFINITY);
        pinned_mask_.ensure_bytes(mask_elems * sizeof(uint16_t));
        uint16_t * mptr = pinned_mask_.as<uint16_t>();

        if (reusing_cached && n_tokens == 1 &&
            cached_mask_nkv_ == n_kv && pos_start == cached_mask_pos_ + 1 &&
            pos_start >= 0 && pos_start < n_kv) {
            // O(1) host incremental mask update; still upload the full 1-row mask (512-1024 B)
            // because ggml-alloc may alias inp_mask's GPU compute slot after layer-23 attention.
            mptr[pos_start] = h_zero;
            cached_mask_pos_ = pos_start;
            set_input_pinned(gh.inp_mask, mptr, 0, mask_elems * sizeof(uint16_t));
        } else {
            for (int32_t i = 0; i < n_tokens; ++i) {
                uint16_t * row = mptr + static_cast<size_t>(i) * static_cast<size_t>(n_kv);
                const int32_t n_zero = std::min<int32_t>(pos_start + i + 1, n_kv);
                if (n_zero > 0) {
                    std::memset(row, 0, static_cast<size_t>(n_zero) * sizeof(uint16_t));
                }
                if (n_zero < n_kv) {
                    std::fill_n(row + n_zero, static_cast<size_t>(n_kv - n_zero), h_ninf);
                }
            }
            if (can_cache_decode && n_tokens == 1) {
                cached_mask_pos_ = pos_start;
                cached_mask_nkv_ = n_kv;
            } else {
                cached_mask_pos_ = -2;
                cached_mask_nkv_ = 0;
            }
            set_input_pinned(gh.inp_mask, mptr, 0, mask_elems * sizeof(uint16_t));
        }
    } else {
        pinned_mask_.ensure_bytes(mask_elems * sizeof(float));
        float * mptr = pinned_mask_.as<float>();
        for (int32_t i = 0; i < n_tokens; ++i) {
            float * row = mptr + static_cast<size_t>(i) * static_cast<size_t>(n_kv);
            const int32_t n_zero = std::min<int32_t>(pos_start + i + 1, n_kv);
            if (n_zero > 0) {
                std::memset(row, 0, static_cast<size_t>(n_zero) * sizeof(float));
            }
            if (n_zero < n_kv) {
                std::fill_n(row + n_zero, static_cast<size_t>(n_kv - n_zero), -INFINITY);
            }
        }
        cached_mask_pos_ = -2;
        cached_mask_nkv_ = 0;
        set_input_pinned(gh.inp_mask, mptr, 0, mask_elems * sizeof(float));
    }

    // 4. Launch compute graph + queue async pinned output D2H BEFORE single synchronize!
    // On GPU greedy path (gh.gpu_argmax), transfer ONLY 8 bytes (argmax int32 + finite-guard float)
    // and keep gh.logits resident on GPU for lazy on-demand full logits_data() reads!
    const auto t_comp0 = std::chrono::steady_clock::now();
    const enum ggml_status st = ggml_backend_sched_graph_compute_async(sched_, gh.gf);

    bool async_scalar_queued = false;
    bool async_logits_queued = false;
    size_t logits_bytes = 0;
    if (st == GGML_STATUS_SUCCESS && gh.logits && gh.n_outputs > 0) {
        if (gh.gpu_argmax && gh.argmax && gh.logits_sum) {
            ggml_backend_t be_am = ggml_backend_sched_get_tensor_backend(sched_, gh.argmax);
            ggml_backend_t be_sm = ggml_backend_sched_get_tensor_backend(sched_, gh.logits_sum);
            if (be_am && be_sm) {
                ggml_backend_tensor_get_async(be_am, gh.argmax, pinned_scalars_.data(), 0, sizeof(int32_t));
                ggml_backend_tensor_get_async(be_sm, gh.logits_sum, pinned_scalars_.data() + 4, 0, sizeof(float));
                async_scalar_queued = true;
            }
        } else {
            logits_bytes = static_cast<size_t>(gh.n_outputs) * static_cast<size_t>(arch.n_vocab) * sizeof(float);
            pinned_logits_.ensure_bytes(logits_bytes);
            ggml_backend_t logits_be = ggml_backend_sched_get_tensor_backend(sched_, gh.logits);
            if (logits_be) {
                ggml_backend_tensor_get_async(logits_be, gh.logits, pinned_logits_.data(), 0, logits_bytes);
                async_logits_queued = true;
            }
        }
    }

    ggml_backend_sched_synchronize(sched_);
    const auto t_comp1 = std::chrono::steady_clock::now();
    stats_.last_compute_us = elapsed_us(t_comp0, t_comp1);

    const bool aborted = (st == GGML_STATUS_ABORTED) || eval_aborted_.load(std::memory_order_acquire) || check_aborted();
    if (aborted || st != GGML_STATUS_SUCCESS) {
        release_temp_graph_now();
        if (can_cache_decode) { invalidate_cached_graph(); }
        logits_generation_++;
        n_outputs_ = 0;
        if (wchk.is_overwrite) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {aborted ? ExecStatus::Cancelled : ExecStatus::InternalError,
                    "execution aborted/failed during KV overwrite; context invalidated for safety"};
        }
        kv_.truncate(prev_used);
        if (aborted) {
            stats_.last_cancel_us = elapsed_us(t_comp0, std::chrono::steady_clock::now());
            return {ExecStatus::Cancelled, "execution cancelled and KV watermark rolled back cleanly"};
        }
        return {ExecStatus::InternalError, "ggml_backend_sched_graph_compute_async failed with status " +
                                           std::to_string(static_cast<int>(st))};
    }

    if (gh.logits && gh.n_outputs > 0) {
        if (async_scalar_queued) {
            std::memcpy(&gpu_argmax_token_, pinned_scalars_.data(), sizeof(int32_t));
            std::memcpy(&gpu_logits_sum_, pinned_scalars_.data() + 4, sizeof(float));
            gpu_argmax_ready_   = true;
            last_logits_tensor_ = gh.logits;
            logits_host_valid_  = false;
            stats_.last_logits_d2h_us = 0;
            // Keep temp graph metadata alive so lazy logits_data() stays valid until next eval/reset!
            if (!can_cache_decode) {
                last_temp_gh_ = local_gh;
                local_gh.gctx = nullptr;
            }
        } else if (async_logits_queued) {
            gpu_argmax_ready_   = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_  = true;
            stats_.last_logits_d2h_us = 0;
            release_temp_graph_now();
        } else {
            const auto t_d2h0 = std::chrono::steady_clock::now();
            logits_bytes = static_cast<size_t>(gh.n_outputs) * static_cast<size_t>(arch.n_vocab) * sizeof(float);
            pinned_logits_.ensure_bytes(logits_bytes);
            ggml_backend_tensor_get(gh.logits, pinned_logits_.data(), 0, logits_bytes);
            stats_.last_logits_d2h_us = elapsed_us(t_d2h0, std::chrono::steady_clock::now());
            gpu_argmax_ready_   = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_  = true;
            release_temp_graph_now();
        }
        n_outputs_ = gh.n_outputs;
    } else {
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_  = false;
        n_outputs_ = 0;
        release_temp_graph_now();
    }

    kv_.commit_write(pos_start, n_tokens);
    logits_generation_++;
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::eval_tokens(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        bool            compute_last_logits) {
    if (!tokens || n_tokens == 0) {
        return {ExecStatus::InvalidArgument, "tokens pointer null or n_tokens == 0"};
    }
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated"};
    }

    const int32_t saved_watermark = kv_.n_used();
    const bool whole_is_overwrite = (pos_start < saved_watermark);

    uint64_t sum_build = 0, sum_alloc = 0, sum_comp = 0, sum_d2h = 0;
    size_t offset = 0;
    while (offset < n_tokens) {
        const int32_t chunk = static_cast<int32_t>(
            std::min<size_t>(n_tokens - offset, static_cast<size_t>(cfg_.n_ubatch)));
        const bool is_last_chunk = (offset + static_cast<size_t>(chunk) == n_tokens);
        std::vector<int32_t> out_ids;
        if (is_last_chunk && compute_last_logits) {
            out_ids.push_back(chunk - 1);
        }
        auto r = eval_ubatch(tokens + offset, chunk, pos_start + static_cast<int32_t>(offset), out_ids);
        if (!r.ok()) {
            if (!whole_is_overwrite && !invalidated_.load(std::memory_order_acquire)) {
                kv_.truncate(saved_watermark);
            } else if (whole_is_overwrite) {
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
            }
            return r;
        }
        sum_build += stats_.last_graph_build_us;
        sum_alloc += stats_.last_graph_alloc_us;
        sum_comp  += stats_.last_compute_us;
        sum_d2h   += stats_.last_logits_d2h_us;
        offset += static_cast<size_t>(chunk);
    }
    stats_.last_graph_build_us = sum_build;
    stats_.last_graph_alloc_us = sum_alloc;
    stats_.last_compute_us     = sum_comp;
    stats_.last_logits_d2h_us  = sum_d2h;

    if (n_tokens == 1) {
        stats_.eval_decode_calls++;
        stats_.tokens_decoded += 1;
    } else {
        stats_.eval_prefill_calls++;
        stats_.tokens_prefilled += n_tokens;
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::eval_tokens_masked(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        const uint8_t * logits_mask) {
    if (!tokens || n_tokens == 0) {
        return {ExecStatus::InvalidArgument, "tokens pointer null or n_tokens == 0"};
    }
    if (!logits_mask) {
        return eval_tokens(tokens, n_tokens, pos_start, true);
    }
    if (n_tokens > static_cast<size_t>(cfg_.n_ubatch)) {
        const int32_t saved_watermark = kv_.n_used();
        const bool whole_is_overwrite = (pos_start < saved_watermark);
        size_t offset = 0;
        while (offset < n_tokens) {
            const int32_t chunk = static_cast<int32_t>(
                std::min<size_t>(n_tokens - offset, static_cast<size_t>(cfg_.n_ubatch)));
            std::vector<int32_t> out_ids;
            for (int32_t i = 0; i < chunk; ++i) {
                if (logits_mask[offset + static_cast<size_t>(i)] != 0) {
                    out_ids.push_back(i);
                }
            }
            auto r = eval_ubatch(tokens + offset, chunk, pos_start + static_cast<int32_t>(offset), out_ids);
            if (!r.ok()) {
                if (!whole_is_overwrite && !invalidated_.load(std::memory_order_acquire)) {
                    kv_.truncate(saved_watermark);
                } else if (whole_is_overwrite) {
                    invalidated_.store(true, std::memory_order_release);
                    stats_.context_invalid = true;
                }
                return r;
            }
            offset += static_cast<size_t>(chunk);
        }
    } else {
        std::vector<int32_t> out_ids;
        for (size_t i = 0; i < n_tokens; ++i) {
            if (logits_mask[i] != 0) { out_ids.push_back(static_cast<int32_t>(i)); }
        }
        auto r = eval_ubatch(tokens, static_cast<int32_t>(n_tokens), pos_start, out_ids);
        if (!r.ok()) { return r; }
    }
    if (n_tokens == 1) {
        stats_.eval_decode_calls++;
        stats_.tokens_decoded += 1;
    } else {
        stats_.eval_prefill_calls++;
        stats_.tokens_prefilled += n_tokens;
    }
    return {ExecStatus::Ok, {}};
}

const float * Qwen2Runner::logits_data(int32_t output_index) const {
    if (n_outputs_ <= 0) { return nullptr; }
    const int32_t idx = (output_index < 0) ? (n_outputs_ - 1) : output_index;
    if (idx < 0 || idx >= n_outputs_) { return nullptr; }
    ensure_host_logits();
    if (!logits_host_valid_ || !pinned_logits_.data()) { return nullptr; }
    return pinned_logits_.as<float>() + static_cast<size_t>(idx) * static_cast<size_t>(model_->arch().n_vocab);
}

ExecResult Qwen2Runner::sample_greedy(int32_t output_index, int32_t & out_token) const {
    if (n_outputs_ <= 0) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    const int32_t idx = (output_index < 0) ? (n_outputs_ - 1) : output_index;
    if (idx < 0 || idx >= n_outputs_) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    const int64_t n_vocab = model_->arch().n_vocab;
    // GPU-side greedy fast path: 0 B extra D2H, 0 CPU scan when all logits are finite!
    if (gpu_argmax_ready_ && idx == n_outputs_ - 1 &&
        gpu_argmax_token_ >= 0 && gpu_argmax_token_ < n_vocab &&
        std::isfinite(gpu_logits_sum_)) {
        out_token = gpu_argmax_token_;
        return {ExecStatus::Ok, {}};
    }
    // Fallback (CPU-only, multi-output, non-finite guard triggered, or __KEEP_ZWAAN_NATIVE_GPU_ARGMAX__=0):
    const float * logits = logits_data(output_index);
    if (!logits) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    int32_t best_id = 0;
    float   best_v  = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isnan(v) && v > best_v) {
            best_v  = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    if (!std::isfinite(best_v)) {
        return {ExecStatus::InternalError, "non-finite logits encountered during greedy sampling"};
    }
    out_token = best_id;
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::reset() {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot be reset; recreate"};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    kv_.clear();
    n_outputs_ = 0;
    logits_generation_++;
    cancel_flag_.store(false, std::memory_order_release);
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::kv_rollback(int32_t pos_min, int32_t pos_max) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot roll back KV"};
    }
    const KvRollbackStatus st = kv_.rollback_range(pos_min, pos_max);
    release_last_temp_graph();
    invalidate_cached_graph();
    logits_generation_++;
    n_outputs_ = 0;
    if (st == KvRollbackStatus::Ok) {
        return {ExecStatus::Ok, {}};
    }
    if (st == KvRollbackStatus::NonContiguousHole) {
        invalidated_.store(true, std::memory_order_release);
        stats_.context_invalid = true;
        return {ExecStatus::ContextInvalid,
                "interior KV range deletion leaves a non-contiguous hole; context invalidated"};
    }
    return {ExecStatus::InvalidArgument, "invalid KV rollback range"};
}

void Qwen2Runner::cancel() {
    cancel_flag_.store(true, std::memory_order_release);
}

void Qwen2Runner::reset_cancel() {
    cancel_flag_.store(false, std::memory_order_release);
}

void Qwen2Runner::set_abort_callback(NativeAbortCallbackFn cb, void * user_data) {
    {
        std::lock_guard<std::mutex> lk(cb_mu_);
        abort_cb_ = cb;
        abort_ud_ = user_data;
    }
    while (cb_inflight_.load(std::memory_order_acquire) > 0) {
        std::this_thread::yield();
    }
}

void Qwen2Runner::set_node_observer(NodeObserverFn observer, NodeFilterFn filter) {
    node_observer_ = std::move(observer);
    node_filter_   = std::move(filter);
}

RunnerStats Qwen2Runner::stats() const {
    RunnerStats s = stats_;
    s.context_invalid = invalidated_.load(std::memory_order_acquire);
    return s;
}

} // namespace zwaan::native
