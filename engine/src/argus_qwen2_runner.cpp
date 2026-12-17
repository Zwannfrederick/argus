// ARGUS Native Qwen2 Dense Graph Execution implementation (G3.4 / G3.5 / G3.7 / G3.8 / G3.10).
// Zero llama.cpp dependencies (uses libggml compute substrate + ARGUS G2/G3 native components).

#include "argus_qwen2_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <thread>

namespace argus::native {

namespace {

constexpr int32_t kMaskRowPad = 64; // GGML_KQ_MASK_PAD for FlashAttention

inline int32_t pad_up_i32(int32_t v, int32_t q) {
    if (v <= 0) { return q; }
    return ((v + q - 1) / q) * q;
}

inline uint64_t elapsed_us(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

// IEEE-754 float32 -> float16 conversion for causal mask values (0.0f and -INF).
inline uint16_t f32_to_f16_mask(float v) {
    if (v == 0.0f) { return 0x0000u; }
    if (std::isinf(v) && v < 0.0f) { return 0xFC00u; } // -INFINITY in IEEE-754 binary16
    return ggml_fp32_to_fp16(v);
}

void set_indexed_name(ggml_tensor * t, const char * base, int32_t il) {
    if (!t || !base) { return; }
    if (il < 0) {
        ggml_set_name(t, base);
    } else {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s-%d", base, il);
        ggml_set_name(t, buf);
    }
}

} // namespace

Qwen2Runner::~Qwen2Runner() {
    set_abort_callback(nullptr, nullptr);
    invalidate_cached_graph();
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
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
    // Check user abort callback under inflight barrier so clear/free waits safely.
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
        // Observe named nodes AND allow mid-graph abort even between GPU splits.
        if (self->check_aborted()) {
            self->eval_aborted_.store(true, std::memory_order_release);
            return true;
        }
        if (!self->node_observer_ || !t || t->name[0] == '\0') { return false; }
        return !self->node_filter_ || self->node_filter_(std::string(t->name));
    }
    if (self->check_aborted()) {
        self->eval_aborted_.store(true, std::memory_order_release);
        return false; // cancels ggml_backend_sched_graph_compute_async cleanly!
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
}

void Qwen2Runner::set_cpu_threads(int32_t n_threads) {
    const int32_t clamped = std::max<int32_t>(1, n_threads);
    if (set_n_threads_fn_ && cpu_backend_ && cur_threads_ != clamped) {
        set_n_threads_fn_(cpu_backend_, clamped);
        cur_threads_ = clamped;
    }
}

bool Qwen2Runner::resolve_attention_dispatch(std::string & err_out) {
    const auto & arch = model_->arch();
    const bool kv_quantized = ggml_is_quantized(cfg_.kv_type_k) || ggml_is_quantized(cfg_.kv_type_v);
    const bool kv_is_f32    = (cfg_.kv_type_k == GGML_TYPE_F32 || cfg_.kv_type_v == GGML_TYPE_F32);

    // Build a tiny probe graph to query ggml_backend_supports_op(GGML_OP_FLASH_ATTN_EXT) dynamically
    // (capability-based dispatch — zero hardcoded GPU model checks!).
    auto backend_supports_fa = [&](ggml_backend_t be) -> bool {
        if (!be || kv_is_f32) { return false; }
        std::vector<uint8_t> tmp(ggml_tensor_overhead() * 16 + 2048);
        ggml_init_params gp{tmp.size(), tmp.data(), true};
        ggml_context * pctx = ggml_init(gp);
        if (!pctx) { return false; }
        ggml_tensor * q = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, arch.head_dim_k, 1, arch.n_head, 1);
        ggml_tensor * k = ggml_new_tensor_4d(pctx, cfg_.kv_type_k, arch.head_dim_k, 256, arch.n_head_kv, 1);
        ggml_tensor * v = ggml_new_tensor_4d(pctx, cfg_.kv_type_v, arch.head_dim_v, 256, arch.n_head_kv, 1);
        ggml_tensor * m = ggml_new_tensor_4d(pctx, GGML_TYPE_F16, 256, kMaskRowPad, 1, 1);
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

    // Auto dispatch: prefer FlashAttention when supported by target backend, else fall back to Standard.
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

    ggml_backend_load_all();
    auto r = std::make_unique<Qwen2Runner>();
    r->model_ = &model;
    r->cfg_   = cfg;
    r->cfg_.n_ubatch = std::min<int32_t>(cfg.n_ubatch, cfg.n_ctx);
    if (cfg.pool_budget_bytes > 0) {
        r->pool_.set_max_budget_bytes(cfg.pool_budget_bytes);
    }

    // Initialize CPU backend (always present as fallback / host embedding backend).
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

    // Initialize GPU backend if the model uses a GPU device (or KV offload requested on GPU).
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

    // Capability-based attention dispatch (G3.8).
    std::string attn_err;
    if (!r->resolve_attention_dispatch(attn_err)) {
        return {ExecStatus::Unsupported, attn_err};
    }

    // Allocate contiguous per-context KV cache on ArgusBufferPool (G3.3).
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

    std::string kv_err;
    if (!r->kv_.allocate(r->pool_, gpu_dev, kv_cfg, &kv_err)) {
        const ExecStatus st = (kv_err.find("unsupported") != std::string::npos ||
                               kv_err.find("requires flash_attn") != std::string::npos)
            ? ExecStatus::Unsupported
            : ExecStatus::OutOfMemory;
        return {st, kv_err};
    }

    // Build GGML backend scheduler (GPU first for priority, CPU second).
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

    // Pre-allocate reusable graph metadata arena (zero mallocs per decode step!).
    const size_t meta_bytes = ggml_tensor_overhead() * graph_nodes_cap
                            + ggml_graph_overhead_custom(graph_nodes_cap, false)
                            + 65536;
    r->graph_meta_buf_.resize(meta_bytes);

    // Pre-reserve compute workspace from worst-case measure graph (n_ubatch tokens, full kv_size_padded).
    GraphHandles measure{};
    std::vector<int32_t> measure_out = { r->cfg_.n_ubatch - 1 };
    if (!r->build_graph(r->cfg_.n_ubatch, r->kv_.kv_size_padded(), measure_out, measure)) {
        return {ExecStatus::InternalError, "failed to construct worst-case measure graph"};
    }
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

    // Pre-allocate host logits buffer for at least 1 output row.
    r->logits_host_.resize(static_cast<size_t>(arch.n_vocab), 0.0f);

    out_runner = std::move(r);
    return {ExecStatus::Ok, {}};
}

bool Qwen2Runner::build_graph(
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        GraphHandles &               out_h) {
    out_h = GraphHandles{};
    const auto & arch = model_->arch();
    const size_t graph_nodes_cap = std::max<size_t>(4096, static_cast<size_t>(arch.n_layers) * 96 + 512);

    ggml_init_params gp{};
    gp.mem_size   = graph_meta_buf_.size();
    gp.mem_buffer = graph_meta_buf_.data();
    gp.no_alloc   = true;
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) { return false; }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes_cap, false);

    // 1. Graph inputs (all position-dependent indices passed as graph inputs so decode graph is 100% invariant!)
    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_tokens, "inp_tokens");
    ggml_set_input(inp_tokens);

    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);

    ggml_tensor * inp_kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_name(inp_kv_idxs, "inp_kv_idxs");
    ggml_set_input(inp_kv_idxs);

    const ggml_type mask_type = use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const int32_t   mask_rows = use_flash_attn_ ? pad_up_i32(n_tokens, kMaskRowPad) : n_tokens;
    ggml_tensor * inp_mask = ggml_new_tensor_4d(ctx, mask_type, n_kv, mask_rows, 1, 1);
    ggml_set_name(inp_mask, "KQ_mask");
    ggml_set_input(inp_mask);

    const int32_t n_outputs = static_cast<int32_t>(out_ids.size());
    const bool slice_last_layer = (n_outputs > 0 && n_outputs < n_tokens);
    ggml_tensor * inp_out_id = nullptr;
    if (slice_last_layer) {
        inp_out_id = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_outputs);
        ggml_set_name(inp_out_id, "inp_out_ids");
        ggml_set_input(inp_out_id);
    }

    // 2. Token embedding lookup
    ggml_tensor * inpL = ggml_get_rows(ctx, model_->tok_embd(), inp_tokens);
    ggml_set_name(inpL, "inp_embd");

    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(arch.head_dim_k));
    const int32_t rope_type = static_cast<int32_t>(arch.rope_mode);

    // 3. Transformer blocks [0 .. n_layers - 1]
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = model_->layers()[static_cast<size_t>(il)];
        const int32_t layer_idx = static_cast<int32_t>(il);
        ggml_tensor * inpSA = inpL;

        // 3a. Attention RMSNorm
        ggml_tensor * cur = ggml_rms_norm(ctx, inpL, arch.rms_norm_eps);
        cur = ggml_mul(ctx, cur, lw.attn_norm);
        set_indexed_name(cur, "attn_norm", layer_idx);

        // 3b. Q / K / V projections + optional biases
        ggml_tensor * Qcur = ggml_mul_mat(ctx, lw.wq, cur);
        if (lw.bq) { Qcur = ggml_add(ctx, Qcur, lw.bq); }
        set_indexed_name(Qcur, "Qcur_proj", layer_idx);
        ggml_tensor * Kcur = ggml_mul_mat(ctx, lw.wk, cur);
        if (lw.bk) { Kcur = ggml_add(ctx, Kcur, lw.bk); }
        set_indexed_name(Kcur, "Kcur_proj", layer_idx);
        ggml_tensor * Vcur = ggml_mul_mat(ctx, lw.wv, cur);
        if (lw.bv) { Vcur = ggml_add(ctx, Vcur, lw.bv); }

        Qcur = ggml_reshape_3d(ctx, Qcur, arch.head_dim_k, arch.n_head, n_tokens);
        Kcur = ggml_reshape_3d(ctx, Kcur, arch.head_dim_k, arch.n_head_kv, n_tokens);

        // 3c. RoPE (NeoX for Qwen2)
        Qcur = ggml_rope_ext(
            ctx, Qcur, inp_pos, nullptr,
            static_cast<int>(arch.rope_dim), rope_type, static_cast<int>(arch.n_ctx_train),
            arch.rope_freq_base, arch.rope_freq_scale,
            /*ext_factor=*/0.0f, /*attn_factor=*/1.0f, /*beta_fast=*/32.0f, /*beta_slow=*/1.0f);
        Kcur = ggml_rope_ext(
            ctx, Kcur, inp_pos, nullptr,
            static_cast<int>(arch.rope_dim), rope_type, static_cast<int>(arch.n_ctx_train),
            arch.rope_freq_base, arch.rope_freq_scale,
            /*ext_factor=*/0.0f, /*attn_factor=*/1.0f, /*beta_fast=*/32.0f, /*beta_slow=*/1.0f);

        set_indexed_name(Qcur, "Qcur", layer_idx);
        set_indexed_name(Kcur, "Kcur", layer_idx);
        set_indexed_name(Vcur, "Vcur", layer_idx);

        // 3d. Position-invariant KV cache write via ggml_set_rows (enables static graph reuse + CUDA Graphs!)
        ggml_tensor * k_flat = ggml_view_2d(ctx, Kcur, arch.n_embd_k_gqa, n_tokens, Kcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_.k_layer(layer_idx), k_flat, inp_kv_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_.v_layer(layer_idx), Vcur,   inp_kv_idxs));

        // 3e. Causal Grouped-Query Attention (FlashAttention or Standard)
        ggml_tensor * q4 = ggml_view_4d(
            ctx, Qcur, Qcur->ne[0], Qcur->ne[1], n_tokens, 1,
            Qcur->nb[1], Qcur->nb[2], Qcur->nb[2] * n_tokens, 0);
        ggml_tensor * q_perm = ggml_permute(ctx, q4, 0, 2, 1, 3);
        ggml_tensor * k_perm = ggml_permute(ctx, kv_.build_k_read_view(ctx, layer_idx, n_kv), 0, 2, 1, 3);
        ggml_tensor * v_perm = ggml_permute(ctx, kv_.build_v_read_view(ctx, layer_idx, n_kv), 0, 2, 1, 3);

        if (use_flash_attn_) {
            cur = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm, inp_mask, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_n_kv_max(cur, n_kv);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            set_indexed_name(cur, "__fattn__", layer_idx);
            cur = ggml_reshape_2d(ctx, cur, arch.head_dim_v * arch.n_head, n_tokens);
        } else {
            ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, inp_mask, kq_scale, 0.0f);
            ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_perm));
            ggml_tensor * kqv = ggml_mul_mat(ctx, v_t, kq);
            cur = ggml_permute(ctx, kqv, 0, 2, 1, 3);
            cur = ggml_cont_2d(ctx, cur, arch.head_dim_v * arch.n_head, n_tokens);
        }

        // 3f. Attention output projection + optional bias
        cur = ggml_mul_mat(ctx, lw.wo, cur);
        if (lw.bo) { cur = ggml_add(ctx, cur, lw.bo); }
        set_indexed_name(cur, "attn_out", layer_idx);

        // On last layer, slice to only the requested output token rows BEFORE running the final FFN!
        if (il == arch.n_layers - 1 && slice_last_layer) {
            cur   = ggml_get_rows(ctx, cur, inp_out_id);
            inpSA = ggml_get_rows(ctx, inpSA, inp_out_id);
        }

        // 3g. Attention residual
        ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
        set_indexed_name(ffn_inp, "ffn_inp", layer_idx);

        // 3h. FFN RMSNorm
        cur = ggml_rms_norm(ctx, ffn_inp, arch.rms_norm_eps);
        cur = ggml_mul(ctx, cur, lw.ffn_norm);
        set_indexed_name(cur, "ffn_norm", layer_idx);

        // 3i. SwiGLU FFN: down(silu(gate(x)) * up(x))
        ggml_tensor * gate = ggml_mul_mat(ctx, lw.ffn_gate, cur);
        ggml_tensor * up   = ggml_mul_mat(ctx, lw.ffn_up, cur);
        cur = ggml_swiglu_split(ctx, gate, up);
        set_indexed_name(cur, "ffn_swiglu", layer_idx);
        cur = ggml_mul_mat(ctx, lw.ffn_down, cur);
        set_indexed_name(cur, "ffn_out", layer_idx);

        // 3j. FFN residual
        inpL = ggml_add(ctx, cur, ffn_inp);
        set_indexed_name(inpL, "l_out", layer_idx);
    }

    // 4. Final RMSNorm + LM Head (skip when n_outputs == 0 on intermediate prefill chunks!)
    ggml_tensor * logits = nullptr;
    if (n_outputs > 0) {
        ggml_tensor * cur = ggml_rms_norm(ctx, inpL, arch.rms_norm_eps);
        cur = ggml_mul(ctx, cur, model_->output_norm());
        ggml_set_name(cur, "result_norm");

        logits = ggml_mul_mat(ctx, model_->output(), cur);
        if (model_->output_b()) {
            logits = ggml_add(ctx, logits, model_->output_b());
        }
        ggml_set_name(logits, "result_output");
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
    } else {
        ggml_build_forward_expand(gf, inpL);
    }

    out_h.gctx        = ctx;
    out_h.gf          = gf;
    out_h.inp_tokens  = inp_tokens;
    out_h.inp_pos     = inp_pos;
    out_h.inp_kv_idxs = inp_kv_idxs;
    out_h.inp_mask    = inp_mask;
    out_h.inp_out_id  = inp_out_id;
    out_h.logits      = logits;
    out_h.n_tokens    = n_tokens;
    out_h.n_kv        = n_kv;
    out_h.n_outputs   = n_outputs;
    out_h.valid       = true;
    return true;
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

    // Attach eval observer / abort trampoline ONLY when needed (zero overhead on fast path unless observer/cb set).
    const bool need_eval_cb = static_cast<bool>(node_observer_) || (abort_cb_ != nullptr);
    ggml_backend_sched_set_eval_callback(
        sched_,
        need_eval_cb ? &Qwen2Runner::ggml_eval_observe_trampoline : nullptr,
        need_eval_cb ? this : nullptr);

    // Static Decode Graph Reuse: for single-token decode (n_tokens == 1, n_outputs == 1, no eval cb)
    // with the same n_kv quantum, reuse the already-built & scheduler-allocated graph directly
    // (0 graph rebuilds, 0 sched reallocs, and enables GGML CUDA Graph capture & replay!).
    const bool can_cache_decode = (n_tokens == 1 && out_ids.size() == 1 && !need_eval_cb);
    const bool reusing_cached = can_cache_decode && cached_decode_.valid &&
                                cached_decode_.n_tokens == 1 && cached_decode_.n_kv == n_kv;

    GraphHandles local_gh{};
    GraphHandles * gh_ptr = nullptr;

    if (reusing_cached) {
        gh_ptr = &cached_decode_;
        stats_.graph_reuses++;
        stats_.last_graph_build_us = 0;
        stats_.last_graph_alloc_us = 0;
    } else {
        invalidate_cached_graph();
        const auto t_build0 = std::chrono::steady_clock::now();
        GraphHandles & target = can_cache_decode ? cached_decode_ : local_gh;
        if (!build_graph(n_tokens, n_kv, out_ids, target)) {
            return {ExecStatus::InternalError, "failed to build Qwen2 compute graph"};
        }
        const auto t_build1 = std::chrono::steady_clock::now();
        stats_.graph_builds++;
        stats_.last_graph_build_us = elapsed_us(t_build0, t_build1);

        const auto t_alloc0 = std::chrono::steady_clock::now();
        ggml_backend_sched_reset(sched_);
        const bool alloc_ok = ggml_backend_sched_alloc_graph(sched_, target.gf);
        const auto t_alloc1 = std::chrono::steady_clock::now();
        stats_.graph_allocs++;
        stats_.last_graph_alloc_us = elapsed_us(t_alloc0, t_alloc1);

        if (!alloc_ok) {
            if (can_cache_decode) { invalidate_cached_graph(); }
            else { ggml_free(local_gh.gctx); }
            return {ExecStatus::OutOfMemory, "ggml_backend_sched_alloc_graph failed"};
        }
        gh_ptr = &target;
    }
    GraphHandles & gh = *gh_ptr;
    auto release_temp_graph = [&]() {
        if (!can_cache_decode && local_gh.gctx) {
            ggml_free(local_gh.gctx);
            local_gh.gctx = nullptr;
        }
    };

    // Upload inputs: tokens, positions, KV row indices (I64), output indices, and causal mask.
    ggml_backend_tensor_set(gh.inp_tokens, tokens, 0, static_cast<size_t>(n_tokens) * sizeof(int32_t));

    int32_t pos_stack[16];
    int64_t idx_stack[16];
    std::vector<int32_t> pos_heap;
    std::vector<int64_t> idx_heap;
    int32_t * pos_ptr = pos_stack;
    int64_t * idx_ptr = idx_stack;
    if (n_tokens > 16) {
        pos_heap.resize(static_cast<size_t>(n_tokens));
        idx_heap.resize(static_cast<size_t>(n_tokens));
        pos_ptr = pos_heap.data();
        idx_ptr = idx_heap.data();
    }
    for (int32_t i = 0; i < n_tokens; ++i) {
        pos_ptr[i] = pos_start + i;
        idx_ptr[i] = static_cast<int64_t>(pos_start + i);
    }
    ggml_backend_tensor_set(gh.inp_pos, pos_ptr, 0, static_cast<size_t>(n_tokens) * sizeof(int32_t));
    ggml_backend_tensor_set(gh.inp_kv_idxs, idx_ptr, 0, static_cast<size_t>(n_tokens) * sizeof(int64_t));

    if (gh.inp_out_id) {
        ggml_backend_tensor_set(gh.inp_out_id, out_ids.data(), 0, out_ids.size() * sizeof(int32_t));
    }

    const int32_t mask_rows = static_cast<int32_t>(gh.inp_mask->ne[1]);
    const size_t  mask_elems = static_cast<size_t>(n_kv) * static_cast<size_t>(mask_rows);
    if (use_flash_attn_) {
        const uint16_t h_zero = f32_to_f16_mask(0.0f);
        const uint16_t h_ninf = f32_to_f16_mask(-INFINITY);
        if (reusing_cached && n_tokens == 1 && mask_f16_scratch_.size() >= static_cast<size_t>(n_kv)) {
            // Fast path: padded rows 1..63 on device are already valid; update ONLY active row 0!
            uint16_t * row0 = mask_f16_scratch_.data();
            for (int32_t j = 0; j < n_kv; ++j) {
                row0[j] = (j <= pos_start) ? h_zero : h_ninf;
            }
            ggml_backend_tensor_set(gh.inp_mask, row0, 0, static_cast<size_t>(n_kv) * sizeof(uint16_t));
        } else {
            mask_f16_scratch_.resize(mask_elems);
            for (int32_t i = 0; i < mask_rows; ++i) {
                uint16_t * row = mask_f16_scratch_.data() + static_cast<size_t>(i) * n_kv;
                if (i < n_tokens) {
                    const int32_t q_pos = pos_start + i;
                    for (int32_t j = 0; j < n_kv; ++j) {
                        row[j] = (j <= q_pos) ? h_zero : h_ninf;
                    }
                } else {
                    // Padded query rows: keep col 0 valid (0.0) so softmax never divides by zero.
                    row[0] = h_zero;
                    for (int32_t j = 1; j < n_kv; ++j) { row[j] = h_ninf; }
                }
            }
            ggml_backend_tensor_set(gh.inp_mask, mask_f16_scratch_.data(), 0, mask_elems * sizeof(uint16_t));
        }
    } else {
        mask_f32_scratch_.resize(mask_elems);
        for (int32_t i = 0; i < mask_rows; ++i) {
            float * row = mask_f32_scratch_.data() + static_cast<size_t>(i) * n_kv;
            const int32_t q_pos = pos_start + i;
            for (int32_t j = 0; j < n_kv; ++j) {
                row[j] = (j <= q_pos) ? 0.0f : -INFINITY;
            }
        }
        ggml_backend_tensor_set(gh.inp_mask, mask_f32_scratch_.data(), 0, mask_elems * sizeof(float));
    }

    // Execute compute graph!
    const auto t_comp0 = std::chrono::steady_clock::now();
    const enum ggml_status st = ggml_backend_sched_graph_compute_async(sched_, gh.gf);
    ggml_backend_sched_synchronize(sched_);
    const auto t_comp1 = std::chrono::steady_clock::now();
    stats_.last_compute_us = elapsed_us(t_comp0, t_comp1);

    const bool aborted = (st == GGML_STATUS_ABORTED) || eval_aborted_.load(std::memory_order_acquire) || check_aborted();
    if (aborted || st != GGML_STATUS_SUCCESS) {
        release_temp_graph();
        if (can_cache_decode) { invalidate_cached_graph(); }
        logits_generation_++;
        n_outputs_ = 0;
        if (wchk.is_overwrite) {
            // Partial writes may have mutated previously committed KV prefix cells: watermark rollback unsafe!
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {aborted ? ExecStatus::Cancelled : ExecStatus::InternalError,
                    "execution aborted/failed during KV overwrite; context invalidated for safety"};
        }
        // Append-only failure/abort: clean O(1) watermark rollback to prev_used!
        kv_.truncate(prev_used);
        if (aborted) {
            stats_.last_cancel_us = elapsed_us(t_comp0, std::chrono::steady_clock::now());
            return {ExecStatus::Cancelled, "execution cancelled and KV watermark rolled back cleanly"};
        }
        return {ExecStatus::InternalError, "ggml_backend_sched_graph_compute_async failed with status " +
                                           std::to_string(static_cast<int>(st))};
    }

    // Read output logits back to host (only when requested).
    if (gh.logits && gh.n_outputs > 0) {
        const auto t_d2h0 = std::chrono::steady_clock::now();
        const size_t needed = static_cast<size_t>(gh.n_outputs) * static_cast<size_t>(arch.n_vocab);
        logits_host_.resize(needed);
        ggml_backend_tensor_get(gh.logits, logits_host_.data(), 0, needed * sizeof(float));
        const auto t_d2h1 = std::chrono::steady_clock::now();
        stats_.last_logits_d2h_us = elapsed_us(t_d2h0, t_d2h1);
        n_outputs_ = gh.n_outputs;
    } else {
        n_outputs_ = 0;
    }

    release_temp_graph();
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

    // Chunk into ubatch slices <= cfg_.n_ubatch so long prompts fit pre-reserved workspace and support mid-prefill abort!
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
            // Roll back all earlier chunks from this prefill call cleanly if append-only!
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
        // Multi-chunk masked eval: collect outputs only on chunks that have mask bits set (last chunk wins for logits_host_).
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
    if (n_outputs_ <= 0 || logits_host_.empty()) { return nullptr; }
    const int32_t idx = (output_index < 0) ? (n_outputs_ - 1) : output_index;
    if (idx < 0 || idx >= n_outputs_) { return nullptr; }
    return logits_host_.data() + static_cast<size_t>(idx) * static_cast<size_t>(model_->arch().n_vocab);
}

ExecResult Qwen2Runner::sample_greedy(int32_t output_index, int32_t & out_token) const {
    const float * logits = logits_data(output_index);
    if (!logits) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    const int64_t n_vocab = model_->arch().n_vocab;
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
    // Teardown barrier: wait until any in-flight invocation of the previous callback completes.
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

} // namespace argus::native
