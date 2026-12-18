// Zwaan Native Qwen2 Runner: Sampling, Multi-Sequence Lifecycle, Rollback & Observability (Z1.0 / Z1.1).

#include "zwaan_qwen2_runner.h"

#include <cmath>
#include <limits>
#include <thread>

namespace zwaan::native {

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

ExecResult Qwen2Runner::sample_next(
        int32_t                output_index,
        const SamplingConfig & cfg,
        const int32_t *        recent_tokens,
        size_t                 n_recent_tokens,
        int32_t &              out_token) const {
    std::string err;
    if (!cfg.validate(&err)) {
        return {ExecStatus::InvalidArgument, err};
    }
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated"};
    }
    if (n_outputs_ <= 0) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    const int32_t idx = (output_index < 0) ? (n_outputs_ - 1) : output_index;
    if (idx < 0 || idx >= n_outputs_ || idx >= static_cast<int32_t>(output_seq_ids_.size())) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    const int32_t seq_id = output_seq_ids_[static_cast<size_t>(idx)];
    if (!kv_.is_seq_active(seq_id)) {
        return {ExecStatus::InvalidArgument, "output_index belongs to destroyed/inactive sequence"};
    }

    const bool use_gpu_fast_greedy =
        cfg.is_greedy() && (!cfg.has_penalties() || !recent_tokens || n_recent_tokens == 0);
    if (use_gpu_fast_greedy) {
        return sample_greedy(output_index, out_token);
    }

    const float * logits = logits_data(output_index);
    if (!logits) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    auto & st = samplers_[static_cast<size_t>(seq_id)];
    st.ensure_seeded(cfg.seed, static_cast<uint64_t>(seq_id) + 1u);
    if (!sample_logits(
            logits, vocab_size(), cfg, recent_tokens, n_recent_tokens,
            st.rng(), st.scratch(), out_token, err)) {
        return {ExecStatus::InternalError, err};
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::reset() {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot be reset; recreate"};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    kv_.clear();
    for (size_t s = 0; s < samplers_.size(); ++s) {
        samplers_[s].reset(42u, static_cast<uint64_t>(s) + 1u);
    }
    n_outputs_ = 0;
    output_seq_ids_.clear();
    logits_generation_++;
    cancel_flag_.store(false, std::memory_order_release);
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::kv_rollback(int32_t pos_min, int32_t pos_max) {
    return kv_rollback_seq(0, pos_min, pos_max);
}

ExecResult Qwen2Runner::kv_rollback_seq(int32_t seq_id, int32_t pos_min, int32_t pos_max) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot roll back KV"};
    }
    const KvRollbackStatus st = kv_.rollback_seq_range(seq_id, pos_min, pos_max);
    release_last_temp_graph();
    invalidate_cached_graph();
    logits_generation_++;
    n_outputs_ = 0;
    output_seq_ids_.clear();
    if (st == KvRollbackStatus::Ok) {
        return {ExecStatus::Ok, {}};
    }
    if (st == KvRollbackStatus::NonContiguousHole) {
        invalidated_.store(true, std::memory_order_release);
        stats_.context_invalid = true;
        return {ExecStatus::ContextInvalid,
                "interior KV range deletion leaves a non-contiguous hole; context invalidated"};
    }
    return {ExecStatus::InvalidArgument, "invalid KV rollback range or inactive seq_id"};
}

ExecResult Qwen2Runner::seq_create(int32_t requested_seq_id, int32_t & out_seq_id) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot create sequences"};
    }
    std::string err;
    if (!kv_.create_seq(requested_seq_id, out_seq_id, &err)) {
        const bool full = (err.find("no free sequence slots") != std::string::npos);
        return {full ? ExecStatus::OutOfMemory : ExecStatus::InvalidArgument, err};
    }
    samplers_[static_cast<size_t>(out_seq_id)].reset(42u, static_cast<uint64_t>(out_seq_id) + 1u);
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_destroy(int32_t seq_id) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot destroy sequences"};
    }
    std::string err;
    if (!kv_.destroy_seq(seq_id, &err)) {
        return {ExecStatus::InvalidArgument, err};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    logits_generation_++;
    samplers_[static_cast<size_t>(seq_id)].reset(42u, static_cast<uint64_t>(seq_id) + 1u);
    for (int32_t & os : output_seq_ids_) {
        if (os == seq_id) { os = -1; }
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_reset(int32_t seq_id) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot reset sequence"};
    }
    std::string err;
    if (!kv_.reset_seq(seq_id, &err)) {
        return {ExecStatus::InvalidArgument, err};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    logits_generation_++;
    samplers_[static_cast<size_t>(seq_id)].reset(42u, static_cast<uint64_t>(seq_id) + 1u);
    for (int32_t & os : output_seq_ids_) {
        if (os == seq_id) { os = -1; }
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_set_seed(int32_t seq_id, uint32_t seed) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated"};
    }
    if (!kv_.is_seq_active(seq_id)) {
        return {ExecStatus::InvalidArgument, "inactive or out-of-range seq_id " + std::to_string(seq_id)};
    }
    samplers_[static_cast<size_t>(seq_id)].set_explicit_seed(seed, static_cast<uint64_t>(seq_id) + 1u);
    return {ExecStatus::Ok, {}};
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
