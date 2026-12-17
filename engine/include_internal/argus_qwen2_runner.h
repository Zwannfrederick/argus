#pragma once
// ARGUS Native Qwen2 Dense Graph Execution Context (G3.4 / G3.5 / G3.7 / G3.8 / G3.10).
//
// Zero llama.cpp dependencies.
// Owns per-context execution state:
//   - GGML backend streams (optional GPU + CPU) and ggml_backend_sched_t with pre-reserved workspace
//   - Context-scoped ArgusBufferPool + NativeKvCache
//   - Reusable compute metadata arena (zero per-decode heap allocation)
//   - Optional node observation hook for layer-level differential verification (zero overhead when null)
//   - Atomic cancellation + abort callback teardown barrier + context invalidation contract

#include "argus_buffer_pool.h"
#include "argus_kv_cache.h"
#include "argus_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace argus::native {

enum class AttentionDispatch : uint8_t {
    Auto       = 0,
    FlashAttn  = 1,
    Standard   = 2,
};

struct Qwen2ContextConfig {
    int32_t           n_ctx          = 2048;
    int32_t           n_ubatch       = 512;
    int32_t           n_threads      = 4;
    int32_t           n_threads_batch = 4;
    ggml_type         kv_type_k      = GGML_TYPE_F16;
    ggml_type         kv_type_v      = GGML_TYPE_F16;
    bool              kv_offload     = true;
    AttentionDispatch attn_dispatch  = AttentionDispatch::Auto;
    uint64_t          pool_budget_bytes = 0; // 0 = unlimited (governed by live VRAM admission)
};

enum class ExecStatus : int32_t {
    Ok              = 0,
    InvalidArgument = 1,
    Unsupported     = 2,
    OutOfMemory     = 3,
    ContextOverflow = 4,
    Cancelled       = 5,
    ContextInvalid  = 6,
    InternalError   = 7,
};

struct ExecResult {
    ExecStatus  status = ExecStatus::Ok;
    std::string error;

    bool ok() const { return status == ExecStatus::Ok; }
    explicit operator bool() const { return ok(); }
};

struct RunnerStats {
    uint64_t eval_prefill_calls    = 0;
    uint64_t eval_decode_calls     = 0;
    uint64_t tokens_prefilled      = 0;
    uint64_t tokens_decoded        = 0;
    uint64_t graph_builds          = 0;
    uint64_t graph_allocs          = 0;
    uint64_t graph_reuses          = 0;
    uint64_t last_graph_build_us   = 0;
    uint64_t last_graph_alloc_us   = 0;
    uint64_t last_compute_us       = 0;
    uint64_t last_logits_d2h_us    = 0;
    uint64_t last_cancel_us        = 0;
    uint64_t compute_workspace_gpu = 0;
    uint64_t compute_workspace_cpu = 0;
    uint64_t kv_cache_bytes        = 0;
    bool     using_flash_attn      = false;
    bool     context_invalid       = false;
};

// Optional callback invoked for each named graph node during differential diagnostics.
// Zero overhead when unset (ggml_backend_sched_set_eval_callback is NULL).
using NodeObserverFn = std::function<void(const std::string & name, const ggml_tensor * t)>;
using NodeFilterFn   = std::function<bool(const std::string & name)>;

// Abort callback signature matching C ABI contract.
using NativeAbortCallbackFn = bool (*)(void * user_data);

class Qwen2Runner {
public:
    Qwen2Runner() = default;
    ~Qwen2Runner();

    Qwen2Runner(const Qwen2Runner &) = delete;
    Qwen2Runner & operator=(const Qwen2Runner &) = delete;

    // Create an execution context bound to immutable `model` (model MUST outlive this runner).
    static ExecResult create(
        const NativeWeightModel &      model,
        const Qwen2ContextConfig &     cfg,
        std::unique_ptr<Qwen2Runner> & out_runner);

    // Evaluate a contiguous sequence of tokens starting at `pos_start` (chunks by n_ubatch automatically).
    // When `compute_last_logits` is true, computes logits for the final token only (layer-23 FFN sliced).
    ExecResult eval_tokens(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        bool            compute_last_logits);

    // Evaluate with explicit per-token output mask (for batch API / multi-output diagnostics).
    ExecResult eval_tokens_masked(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        const uint8_t * logits_mask);

    // Borrowed host view of logits (output_index = -1 => last computed output row).
    const float * logits_data(int32_t output_index = -1) const;
    int32_t       n_outputs() const { return n_outputs_; }
    int32_t       vocab_size() const { return static_cast<int32_t>(model_->arch().n_vocab); }
    uint64_t      logits_generation() const { return logits_generation_; }

    // Deterministic greedy argmax directly over borrowed logits (first max on exact tie).
    ExecResult sample_greedy(int32_t output_index, int32_t & out_token) const;

    // Context lifecycle & KV controls
    bool       is_invalid() const { return invalidated_.load(std::memory_order_acquire); }
    ExecResult reset();
    ExecResult kv_rollback(int32_t pos_min, int32_t pos_max);
    int32_t    kv_pos_max() const { return kv_.pos_max(); }
    int32_t    kv_n_used() const { return kv_.n_used(); }

    // Lock-free atomic cancellation (safe from any thread while eval runs).
    void cancel();
    void reset_cancel();

    // Thread-safe abort callback registration with teardown barrier.
    void set_abort_callback(NativeAbortCallbackFn cb, void * user_data);

    // Optional differential node observer (pass empty std::function to disable).
    void set_node_observer(NodeObserverFn observer, NodeFilterFn filter = {});

    const NativeKvCache &      kv_cache() const { return kv_; }
    const ArgusBufferPool &    buffer_pool() const { return pool_; }
    const Qwen2ContextConfig & config() const { return cfg_; }
    RunnerStats                stats() const;

private:
    struct GraphHandles {
        ggml_context * gctx        = nullptr;
        ggml_cgraph *  gf          = nullptr;
        ggml_tensor *  inp_tokens  = nullptr;
        ggml_tensor *  inp_pos     = nullptr;
        ggml_tensor *  inp_kv_idxs = nullptr;
        ggml_tensor *  inp_mask    = nullptr;
        ggml_tensor *  inp_out_id  = nullptr;
        ggml_tensor *  logits      = nullptr;
        int32_t        n_tokens    = 0;
        int32_t        n_kv        = 0;
        int32_t        n_outputs   = 0;
        bool           valid       = false;
    };

    void invalidate_cached_graph();
    bool resolve_attention_dispatch(std::string & err_out);
    bool build_graph(
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        GraphHandles &               out_h);
    ExecResult eval_ubatch(
        const int32_t *              tokens,
        int32_t                      n_tokens,
        int32_t                      pos_start,
        const std::vector<int32_t> & out_ids);
    void set_cpu_threads(int32_t n_threads);
    bool check_aborted() const;

    static bool ggml_abort_trampoline(void * data);
    static bool ggml_eval_observe_trampoline(ggml_tensor * t, bool ask, void * user_data);

    const NativeWeightModel * model_           = nullptr;
    Qwen2ContextConfig        cfg_{};
    bool                      use_flash_attn_  = true;

    ggml_backend_t            gpu_backend_     = nullptr;
    ggml_backend_t            cpu_backend_     = nullptr;
    ggml_backend_sched_t      sched_           = nullptr;
    ggml_backend_set_n_threads_t set_n_threads_fn_ = nullptr;
    ggml_backend_set_abort_callback_t cpu_abort_fn_ = nullptr;
    ggml_backend_set_abort_callback_t gpu_abort_fn_ = nullptr;

    ArgusBufferPool           pool_;
    NativeKvCache             kv_;
    std::vector<uint8_t>      graph_meta_buf_;
    GraphHandles              cached_decode_{};
    std::vector<float>        logits_host_;
    std::vector<uint16_t>     mask_f16_scratch_;
    std::vector<float>        mask_f32_scratch_;

    int32_t                   n_outputs_         = 0;
    uint64_t                  logits_generation_ = 0;
    int32_t                   cur_threads_       = 0;

    std::atomic<bool>         invalidated_{false};
    std::atomic<bool>         cancel_flag_{false};
    std::atomic<bool>         eval_aborted_{false};

    mutable std::mutex        cb_mu_;
    NativeAbortCallbackFn     abort_cb_          = nullptr;
    void *                    abort_ud_          = nullptr;
    mutable std::atomic<int32_t> cb_inflight_{0};

    NodeObserverFn            node_observer_;
    NodeFilterFn              node_filter_;
    RunnerStats               stats_{};
};

} // namespace argus::native
