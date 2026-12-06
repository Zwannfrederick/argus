// Lock-free decode profiler state & async CUDA hardware event timer hooks for libargus.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>

struct ggml_backend;
struct ggml_tensor;
struct ggml_cgraph;

enum ArgusExecPhase : uint8_t {
    ARGUS_PHASE_UNKNOWN = 0,
    ARGUS_PHASE_PREFILL = 1,
    ARGUS_PHASE_DECODE  = 2,
    ARGUS_PHASE_MIXED   = 3,
};

enum ArgusCudaProfTag : uint8_t {
    ARGUS_CUDA_PROF_POST           = 0, // GPU split (not pre-overlap, not last GPU split)
    ARGUS_CUDA_PROF_PRE_OVERLAP    = 1, // Hetero overlap GPU pre-launch
    ARGUS_CUDA_PROF_LAST_GPU_SPLIT = 2, // Last non-host GPU split (subset of gpu_post_hw_us)
    ARGUS_CUDA_PROF_LM_HEAD        = 3, // lm_head MUL_MAT inside GPU split (subset of last_gpu_split_hw_us)
    ARGUS_CUDA_PROF_LOGITS_D2H     = 4, // Post-split async logits D2H copy (disjoint from gpu_post_hw_us)
    ARGUS_CUDA_PROF_HEA_OVERLAP    = 5, // Parallel HEA GPU attention pre-launch overlapped with CPU K1 (subset of gpu_pre_hw_us)
    ARGUS_CUDA_PROF_HEA_MERGE      = 6, // Parallel HEA GPU LSE merge kernel (subset of gpu_post_hw_us)
};

struct ArgusCudaProfResolved {
    uint64_t gpu_pre_hw_us                 = 0;
    uint64_t gpu_post_hw_us                = 0;
    uint64_t last_gpu_split_hw_us          = 0;
    uint64_t lm_head_hw_us                 = 0;
    uint64_t lm_head_hw_samples            = 0;
    uint64_t lm_head_hw_skipped_cuda_graph = 0;
    uint64_t logits_d2h_hw_us              = 0;
    uint64_t logits_d2h_hw_samples         = 0;
    uint64_t logits_d2h_hw_skipped_cuda_graph = 0;
    uint64_t overlap_upper_bound_us        = 0;
    uint64_t hea_gpu_pre_hw_us             = 0;
    uint64_t hea_cpu_paired_us             = 0;
    uint64_t hea_overlap_upper_bound_us    = 0;
    uint64_t hea_overlap_samples           = 0;
    uint64_t hea_merge_hw_us               = 0;
    uint64_t hea_merge_samples             = 0;
    uint64_t overflows                     = 0;
};

struct ArgusDecodeProfileSnapshot {
    int32_t  level                         = 0;
    uint64_t decode_tokens                 = 0;
    // Non-overlapping host wall-clock buckets (sum <= decode_wall_us; remainder -> other_host_us)
    uint64_t decode_wall_us                = 0;
    uint64_t graph_build_us                = 0;
    uint64_t event_sync_us                 = 0;
    uint64_t h2d_copy_us                   = 0;
    uint64_t h2d_bytes                     = 0;
    uint64_t d2h_copy_us                   = 0;
    uint64_t d2h_bytes                     = 0;
    uint64_t d2h_sync_us                   = 0;
    uint64_t gpu_pre_submit_us             = 0;
    uint64_t cpu_split_us                  = 0;
    uint64_t gpu_split_submit_us           = 0;
    uint64_t final_sync_us                 = 0;
    uint64_t other_host_us                 = 0;
    // Concurrent GPU hardware timings via async CUDA events (separate from host wall-clock!)
    uint64_t gpu_pre_hw_us                 = 0;
    uint64_t gpu_post_hw_us                = 0; // includes last_gpu_split_hw_us (which includes lm_head_hw_us)
    uint64_t last_gpu_split_hw_us          = 0; // subset of gpu_post_hw_us (NOT added to gpu_active)
    uint64_t lm_head_hw_us                 = 0; // subset of last_gpu_split_hw_us (NOT added to gpu_active)
    uint64_t lm_head_hw_samples            = 0;
    uint64_t lm_head_hw_skipped_cuda_graph = 0;
    uint64_t logits_d2h_hw_us              = 0; // post-split logits D2H (disjoint from gpu_post_hw_us)
    uint64_t logits_d2h_hw_samples         = 0;
    uint64_t logits_d2h_hw_skipped_cuda_graph = 0;
    uint64_t logits_d2h_bytes              = 0;
    uint64_t overlap_upper_bound_us        = 0; // sum(min(cpu_split_us, gpu_pre_hw_us)) — theoretical upper bound
    uint64_t hea_gpu_pre_hw_us             = 0; // Parallel HEA GPU partials+reduce CUDA event time
    uint64_t hea_cpu_paired_us             = 0; // Parallel HEA paired CPU K1 split wall time
    uint64_t hea_overlap_upper_bound_us    = 0; // sum(min(hea_cpu_paired_us, hea_gpu_pre_hw_us))
    uint64_t hea_overlap_launches          = 0; // Count of actual scheduler-overlapped HEA attention splits
    uint64_t hea_merge_hw_us               = 0; // Parallel HEA GPU LSE merge CUDA event time
    uint64_t hea_merge_samples             = 0;
    uint64_t event_ring_overflows          = 0;
    // Non-perturbative host sampling cost (measured after llama_synchronize, never adds extra sync)
    uint64_t sample_us                     = 0;
    uint64_t sample_tokens                 = 0;
    // Split counts
    uint64_t n_splits                      = 0;
    uint64_t n_cpu_splits                  = 0;
    uint64_t n_gpu_splits                  = 0;
    uint64_t n_overlap_launches            = 0;
    // Level 2 (ARGUS_DECODE_PROFILE >= 2): inner CPU breakdown (thread 0)
    uint64_t cpu_mmid_prep_us              = 0;
    uint64_t cpu_mmid_compute_us           = 0;
    uint64_t cpu_mmid_calls                = 0;
    uint64_t cpu_mm_compute_us             = 0;
    uint64_t cpu_mm_calls                  = 0;
    uint64_t cpu_barrier_us                = 0;
    uint64_t cpu_barrier_calls             = 0;
    uint64_t cpu_other_ops_us              = 0;
};

struct ArgusDecodeProfileState {
    std::atomic<uint64_t> decode_tokens{0};
    std::atomic<uint64_t> decode_wall_us{0};
    std::atomic<uint64_t> graph_build_us{0};
    std::atomic<uint64_t> event_sync_us{0};
    std::atomic<uint64_t> h2d_copy_us{0};
    std::atomic<uint64_t> h2d_bytes{0};
    std::atomic<uint64_t> d2h_copy_us{0};
    std::atomic<uint64_t> d2h_bytes{0};
    std::atomic<uint64_t> d2h_sync_us{0};
    std::atomic<uint64_t> gpu_pre_submit_us{0};
    std::atomic<uint64_t> cpu_split_us{0};
    std::atomic<uint64_t> gpu_split_submit_us{0};
    std::atomic<uint64_t> final_sync_us{0};
    std::atomic<uint64_t> other_host_us{0};
    std::atomic<uint64_t> gpu_pre_hw_us{0};
    std::atomic<uint64_t> gpu_post_hw_us{0};
    std::atomic<uint64_t> last_gpu_split_hw_us{0};
    std::atomic<uint64_t> lm_head_hw_us{0};
    std::atomic<uint64_t> lm_head_hw_samples{0};
    std::atomic<uint64_t> lm_head_hw_skipped_cuda_graph{0};
    std::atomic<uint64_t> logits_d2h_hw_us{0};
    std::atomic<uint64_t> logits_d2h_hw_samples{0};
    std::atomic<uint64_t> logits_d2h_hw_skipped_cuda_graph{0};
    std::atomic<uint64_t> logits_d2h_bytes{0};
    std::atomic<uint64_t> overlap_upper_bound_us{0};
    std::atomic<uint64_t> hea_gpu_pre_hw_us{0};
    std::atomic<uint64_t> hea_cpu_paired_us{0};
    std::atomic<uint64_t> hea_overlap_upper_bound_us{0};
    std::atomic<uint64_t> hea_overlap_launches{0};
    std::atomic<uint64_t> hea_merge_hw_us{0};
    std::atomic<uint64_t> hea_merge_samples{0};
    std::atomic<uint64_t> event_ring_overflows{0};
    std::atomic<uint64_t> sample_us{0};
    std::atomic<uint64_t> sample_tokens{0};
    std::atomic<int64_t>  last_sync_end_us{0};
    std::atomic<uint64_t> n_splits{0};
    std::atomic<uint64_t> n_cpu_splits{0};
    std::atomic<uint64_t> n_gpu_splits{0};
    std::atomic<uint64_t> n_overlap_launches{0};
    std::atomic<uint64_t> cpu_mmid_prep_us{0};
    std::atomic<uint64_t> cpu_mmid_compute_us{0};
    std::atomic<uint64_t> cpu_mmid_calls{0};
    std::atomic<uint64_t> cpu_mm_compute_us{0};
    std::atomic<uint64_t> cpu_mm_calls{0};
    std::atomic<uint64_t> cpu_barrier_us{0};
    std::atomic<uint64_t> cpu_barrier_calls{0};
    std::atomic<uint64_t> cpu_other_ops_us{0};
};

inline int32_t argus_decode_profile_level() {
    static const int32_t level = []() -> int32_t {
        const char * v = std::getenv("ARGUS_DECODE_PROFILE");
        if (!v || !v[0]) {
            return 0;
        }
        const int val = std::atoi(v);
        return val < 0 ? 0 : (val > 2 ? 2 : val);
    }();
    return level;
}

inline ArgusDecodeProfileState & argus_decode_profile_state() {
    static ArgusDecodeProfileState st{};
    return st;
}

inline void argus_decode_profile_reset() {
    auto & s = argus_decode_profile_state();
    s.decode_tokens.store(0, std::memory_order_relaxed);
    s.decode_wall_us.store(0, std::memory_order_relaxed);
    s.graph_build_us.store(0, std::memory_order_relaxed);
    s.event_sync_us.store(0, std::memory_order_relaxed);
    s.h2d_copy_us.store(0, std::memory_order_relaxed);
    s.h2d_bytes.store(0, std::memory_order_relaxed);
    s.d2h_copy_us.store(0, std::memory_order_relaxed);
    s.d2h_bytes.store(0, std::memory_order_relaxed);
    s.d2h_sync_us.store(0, std::memory_order_relaxed);
    s.gpu_pre_submit_us.store(0, std::memory_order_relaxed);
    s.cpu_split_us.store(0, std::memory_order_relaxed);
    s.gpu_split_submit_us.store(0, std::memory_order_relaxed);
    s.final_sync_us.store(0, std::memory_order_relaxed);
    s.other_host_us.store(0, std::memory_order_relaxed);
    s.gpu_pre_hw_us.store(0, std::memory_order_relaxed);
    s.gpu_post_hw_us.store(0, std::memory_order_relaxed);
    s.last_gpu_split_hw_us.store(0, std::memory_order_relaxed);
    s.lm_head_hw_us.store(0, std::memory_order_relaxed);
    s.lm_head_hw_samples.store(0, std::memory_order_relaxed);
    s.lm_head_hw_skipped_cuda_graph.store(0, std::memory_order_relaxed);
    s.logits_d2h_hw_us.store(0, std::memory_order_relaxed);
    s.logits_d2h_hw_samples.store(0, std::memory_order_relaxed);
    s.logits_d2h_hw_skipped_cuda_graph.store(0, std::memory_order_relaxed);
    s.logits_d2h_bytes.store(0, std::memory_order_relaxed);
    s.overlap_upper_bound_us.store(0, std::memory_order_relaxed);
    s.hea_gpu_pre_hw_us.store(0, std::memory_order_relaxed);
    s.hea_cpu_paired_us.store(0, std::memory_order_relaxed);
    s.hea_overlap_upper_bound_us.store(0, std::memory_order_relaxed);
    s.hea_overlap_launches.store(0, std::memory_order_relaxed);
    s.hea_merge_hw_us.store(0, std::memory_order_relaxed);
    s.hea_merge_samples.store(0, std::memory_order_relaxed);
    s.event_ring_overflows.store(0, std::memory_order_relaxed);
    s.sample_us.store(0, std::memory_order_relaxed);
    s.sample_tokens.store(0, std::memory_order_relaxed);
    s.n_splits.store(0, std::memory_order_relaxed);
    s.n_cpu_splits.store(0, std::memory_order_relaxed);
    s.n_gpu_splits.store(0, std::memory_order_relaxed);
    s.n_overlap_launches.store(0, std::memory_order_relaxed);
    s.cpu_mmid_prep_us.store(0, std::memory_order_relaxed);
    s.cpu_mmid_compute_us.store(0, std::memory_order_relaxed);
    s.cpu_mmid_calls.store(0, std::memory_order_relaxed);
    s.cpu_mm_compute_us.store(0, std::memory_order_relaxed);
    s.cpu_mm_calls.store(0, std::memory_order_relaxed);
    s.cpu_barrier_us.store(0, std::memory_order_relaxed);
    s.cpu_barrier_calls.store(0, std::memory_order_relaxed);
    s.cpu_other_ops_us.store(0, std::memory_order_relaxed);
}

inline ArgusDecodeProfileSnapshot argus_decode_profile_snapshot() {
    const auto & s = argus_decode_profile_state();
    ArgusDecodeProfileSnapshot out{};
    out.level                            = argus_decode_profile_level();
    out.decode_tokens                    = s.decode_tokens.load(std::memory_order_relaxed);
    out.decode_wall_us                   = s.decode_wall_us.load(std::memory_order_relaxed);
    out.graph_build_us                   = s.graph_build_us.load(std::memory_order_relaxed);
    out.event_sync_us                    = s.event_sync_us.load(std::memory_order_relaxed);
    out.h2d_copy_us                      = s.h2d_copy_us.load(std::memory_order_relaxed);
    out.h2d_bytes                        = s.h2d_bytes.load(std::memory_order_relaxed);
    out.d2h_copy_us                      = s.d2h_copy_us.load(std::memory_order_relaxed);
    out.d2h_bytes                        = s.d2h_bytes.load(std::memory_order_relaxed);
    out.d2h_sync_us                      = s.d2h_sync_us.load(std::memory_order_relaxed);
    out.gpu_pre_submit_us                = s.gpu_pre_submit_us.load(std::memory_order_relaxed);
    out.cpu_split_us                     = s.cpu_split_us.load(std::memory_order_relaxed);
    out.gpu_split_submit_us              = s.gpu_split_submit_us.load(std::memory_order_relaxed);
    out.final_sync_us                    = s.final_sync_us.load(std::memory_order_relaxed);
    out.other_host_us                    = s.other_host_us.load(std::memory_order_relaxed);
    out.gpu_pre_hw_us                    = s.gpu_pre_hw_us.load(std::memory_order_relaxed);
    out.gpu_post_hw_us                   = s.gpu_post_hw_us.load(std::memory_order_relaxed);
    out.last_gpu_split_hw_us             = s.last_gpu_split_hw_us.load(std::memory_order_relaxed);
    out.lm_head_hw_us                    = s.lm_head_hw_us.load(std::memory_order_relaxed);
    out.lm_head_hw_samples               = s.lm_head_hw_samples.load(std::memory_order_relaxed);
    out.lm_head_hw_skipped_cuda_graph    = s.lm_head_hw_skipped_cuda_graph.load(std::memory_order_relaxed);
    out.logits_d2h_hw_us                 = s.logits_d2h_hw_us.load(std::memory_order_relaxed);
    out.logits_d2h_hw_samples            = s.logits_d2h_hw_samples.load(std::memory_order_relaxed);
    out.logits_d2h_hw_skipped_cuda_graph = s.logits_d2h_hw_skipped_cuda_graph.load(std::memory_order_relaxed);
    out.logits_d2h_bytes                 = s.logits_d2h_bytes.load(std::memory_order_relaxed);
    out.overlap_upper_bound_us           = s.overlap_upper_bound_us.load(std::memory_order_relaxed);
    out.hea_gpu_pre_hw_us                = s.hea_gpu_pre_hw_us.load(std::memory_order_relaxed);
    out.hea_cpu_paired_us                = s.hea_cpu_paired_us.load(std::memory_order_relaxed);
    out.hea_overlap_upper_bound_us       = s.hea_overlap_upper_bound_us.load(std::memory_order_relaxed);
    out.hea_overlap_launches             = s.hea_overlap_launches.load(std::memory_order_relaxed);
    out.hea_merge_hw_us                  = s.hea_merge_hw_us.load(std::memory_order_relaxed);
    out.hea_merge_samples                = s.hea_merge_samples.load(std::memory_order_relaxed);
    out.event_ring_overflows             = s.event_ring_overflows.load(std::memory_order_relaxed);
    out.sample_us                        = s.sample_us.load(std::memory_order_relaxed);
    out.sample_tokens                    = s.sample_tokens.load(std::memory_order_relaxed);
    out.n_splits                         = s.n_splits.load(std::memory_order_relaxed);
    out.n_cpu_splits                     = s.n_cpu_splits.load(std::memory_order_relaxed);
    out.n_gpu_splits                     = s.n_gpu_splits.load(std::memory_order_relaxed);
    out.n_overlap_launches               = s.n_overlap_launches.load(std::memory_order_relaxed);
    out.cpu_mmid_prep_us                 = s.cpu_mmid_prep_us.load(std::memory_order_relaxed);
    out.cpu_mmid_compute_us              = s.cpu_mmid_compute_us.load(std::memory_order_relaxed);
    out.cpu_mmid_calls                   = s.cpu_mmid_calls.load(std::memory_order_relaxed);
    out.cpu_mm_compute_us                = s.cpu_mm_compute_us.load(std::memory_order_relaxed);
    out.cpu_mm_calls                     = s.cpu_mm_calls.load(std::memory_order_relaxed);
    out.cpu_barrier_us                   = s.cpu_barrier_us.load(std::memory_order_relaxed);
    out.cpu_barrier_calls                = s.cpu_barrier_calls.load(std::memory_order_relaxed);
    out.cpu_other_ops_us                 = s.cpu_other_ops_us.load(std::memory_order_relaxed);
    return out;
}

struct ArgusCudaProfRing;

#if defined(ARGUS_CUDA) || defined(ARGUS_HIP)
ArgusCudaProfRing * argus_cuda_prof_create();
void                argus_cuda_prof_destroy(ArgusCudaProfRing * ring);
int                 argus_cuda_prof_begin(void * ctx, struct ggml_backend * backend, uint8_t tag);
void                argus_cuda_prof_end(void * ctx, struct ggml_backend * backend, int slot);
void                argus_cuda_prof_pair_cpu(void * ctx, int slot, uint64_t cpu_us);
void                argus_cuda_prof_set_active_ring(ArgusCudaProfRing * ring);
void                argus_cuda_prof_register_op_hooks();
ArgusCudaProfResolved argus_cuda_prof_resolve(ArgusCudaProfRing * ring);
#else
inline ArgusCudaProfRing * argus_cuda_prof_create() { return nullptr; }
inline void                argus_cuda_prof_destroy(ArgusCudaProfRing *) {}
inline int                 argus_cuda_prof_begin(void *, struct ggml_backend *, uint8_t) { return -1; }
inline void                argus_cuda_prof_end(void *, struct ggml_backend *, int) {}
inline void                argus_cuda_prof_pair_cpu(void *, int, uint64_t) {}
inline void                argus_cuda_prof_set_active_ring(ArgusCudaProfRing *) {}
inline void                argus_cuda_prof_register_op_hooks() {}
inline ArgusCudaProfResolved argus_cuda_prof_resolve(ArgusCudaProfRing *) { return ArgusCudaProfResolved{}; }
#endif
