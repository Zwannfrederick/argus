// The one external custom operation ARGUS registers with the CUDA/HIP backend, and the kind
// dispatch behind it.
#include "ggml_cuda_external.h"
#include "argus_config.h"
#include "argus_decode_profile.h"
#include "argus_gpu_runtime.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

struct ArgusCudaProfRing;
namespace {
int argus_hea_merge_prof_begin(void * raw_stream);
void argus_hea_merge_prof_end(void * raw_stream, int slot);

void cpu_refused(ggml_tensor *, int, int, void *) { GGML_ABORT("ARGUS CUDA operation assigned to CPU"); }

constexpr size_t scale_offset = sizeof(ggml_custom_op_params);
constexpr size_t kind_offset = scale_offset + sizeof(float);
constexpr size_t extra_offset = kind_offset + sizeof(int32_t);
static_assert(extra_offset + sizeof(int64_t) <= GGML_MAX_OP_PARAMS, "op_params hold params, scale, kind and extra");

void compute(ggml_tensor * dst, int device, void * stream) {
    switch (argus_cuda_external_kind(dst)) {
        case argus_kind_decode_partials:
        case argus_kind_partials_reduce:
        case argus_kind_tier_append: argus_cuda_split_compute(dst, device, stream); return;
        case argus_kind_merge_partials: {
            const int slot = argus_hea_merge_prof_begin(stream);
            argus_cuda_split_compute(dst, device, stream);
            if (slot >= 0) { argus_hea_merge_prof_end(stream, slot); }
            return;
        }
        default: GGML_ABORT("ARGUS CUDA node of unknown kind");
    }
}

bool can_capture_external_op(const ggml_tensor * dst) {
    static const bool opt_in = [] {
        const char * env = std::getenv("ARGUS_CUDA_GRAPH_EXT");
        return env && std::strcmp(env, "1") == 0;
    }();
    static const bool prof_kernels = [] {
        const char * env = std::getenv("ARGUS_PROFILE_KERNELS");
        return env && std::strcmp(env, "1") == 0;
    }();
    if (!opt_in || prof_kernels || !dst) {
        return false;
    }
    switch (argus_cuda_external_kind(dst)) {
        case argus_kind_decode_partials:
        case argus_kind_partials_reduce:
        case argus_kind_tier_append:
        case argus_kind_merge_partials:
            return true;
        default:
            return false;
    }
}

void register_external_op() {
    static const bool registered = [] {
        ggml_backend_cuda_register_custom_op(cpu_refused, compute);
        ggml_backend_cuda_register_custom_op_capture_safe(can_capture_external_op);
        return true;
    }();
    (void) registered;
}
} // namespace

ggml_tensor * argus_cuda_external_op(ggml_context * ctx, int64_t ne0, int64_t ne1, int64_t ne2,
                                     ggml_tensor ** args, int n_args, ArgusCudaKind kind, float scale,
                                     int64_t extra) {
    register_external_op();
    ggml_tensor * result = ggml_custom_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, 1, args, n_args, cpu_refused, 1, nullptr);
    std::memcpy(reinterpret_cast<char *>(result->op_params) + scale_offset, &scale, sizeof scale);
    const int32_t value = kind;
    std::memcpy(reinterpret_cast<char *>(result->op_params) + kind_offset, &value, sizeof value);
    std::memcpy(reinterpret_cast<char *>(result->op_params) + extra_offset, &extra, sizeof extra);
    return result;
}

ggml_tensor * argus_cuda_external_inplace(ggml_context * ctx, ggml_tensor * a, ggml_tensor ** args, int n_args,
                                          ArgusCudaKind kind, float scale, int64_t extra) {
    register_external_op();
    ggml_tensor * result = ggml_custom_inplace(ctx, a, args, n_args, cpu_refused, 1, nullptr);
    std::memcpy(reinterpret_cast<char *>(result->op_params) + scale_offset, &scale, sizeof scale);
    const int32_t value = kind;
    std::memcpy(reinterpret_cast<char *>(result->op_params) + kind_offset, &value, sizeof value);
    std::memcpy(reinterpret_cast<char *>(result->op_params) + extra_offset, &extra, sizeof extra);
    return result;
}

int32_t argus_cuda_external_kind(const ggml_tensor * tensor) {
    if (tensor->op != GGML_OP_CUSTOM) { return -1; }
    ggml_custom_op_params params;
    std::memcpy(&params, tensor->op_params, sizeof params);
    if (params.fun != cpu_refused) { return -1; }
    int32_t kind;
    std::memcpy(&kind, reinterpret_cast<const char *>(tensor->op_params) + kind_offset, sizeof kind);
    return kind;
}

float argus_cuda_external_scale(const ggml_tensor * tensor) {
    float scale;
    std::memcpy(&scale, reinterpret_cast<const char *>(tensor->op_params) + scale_offset, sizeof scale);
    return scale;
}

int64_t argus_cuda_external_extra(const ggml_tensor * tensor) {
    int64_t extra;
    std::memcpy(&extra, reinterpret_cast<const char *>(tensor->op_params) + extra_offset, sizeof extra);
    return extra;
}

struct ArgusCudaProfRing {
    static constexpr int kCapacity = 512;
    argus_gpu_event_t start[kCapacity]{};
    argus_gpu_event_t end[kCapacity]{};
    uint8_t     tag[kCapacity]{};
    bool        ended[kCapacity]{};
    uint64_t    paired_cpu_us[kCapacity]{};
    uint64_t    skipped_cuda_graph[7]{};
    int         count     = 0;
    uint64_t    overflows = 0;
    bool        valid     = false;
};

namespace {
thread_local ArgusCudaProfRing * tls_active_prof_ring = nullptr;

bool is_lm_head_node(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (std::strcmp(dst->name, "result_output") == 0) {
        return true;
    }
    if (dst->src[1] && std::strcmp(dst->src[1]->name, "result_norm") == 0 &&
        dst->src[0] &&
        (std::strcmp(dst->src[0]->name, "output.weight") == 0 ||
         std::strcmp(dst->src[0]->name, "token_embd.weight") == 0)) {
        return true;
    }
    return false;
}

int prof_begin_stream(ArgusCudaProfRing * ring, argus_gpu_stream_t stream, uint8_t tag) {
    if (!ring || !ring->valid || !stream) { return -1; }
    argus_gpu_capture_status_t cap = argus_gpu_capture_none;
    if (argus_gpu_stream_is_capturing(stream, &cap) == argus_gpu_success && cap != argus_gpu_capture_none) {
        if (tag < 7) {
            ring->skipped_cuda_graph[tag] += 1;
        }
        return -1;
    }
    if (ring->count >= ArgusCudaProfRing::kCapacity) {
        ring->overflows += 1;
        return -1;
    }
    const int slot = ring->count++;
    ring->tag[slot]           = tag;
    ring->ended[slot]         = false;
    ring->paired_cpu_us[slot] = 0;
    if (argus_gpu_event_record(ring->start[slot], stream) != argus_gpu_success) {
        ring->count -= 1;
        return -1;
    }
    return slot;
}

void prof_end_stream(ArgusCudaProfRing * ring, argus_gpu_stream_t stream, int slot) {
    if (!ring || !ring->valid || !stream || slot < 0 || slot >= ring->count) { return; }
    if (argus_gpu_event_record(ring->end[slot], stream) == argus_gpu_success) {
        ring->ended[slot] = true;
    }
}

int argus_hea_merge_prof_begin(void * raw_stream) {
    ArgusCudaProfRing * ring = tls_active_prof_ring;
    if (!ring || !raw_stream) { return -1; }
    return prof_begin_stream(ring, static_cast<argus_gpu_stream_t>(raw_stream), ARGUS_CUDA_PROF_HEA_MERGE);
}

void argus_hea_merge_prof_end(void * raw_stream, int slot) {
    ArgusCudaProfRing * ring = tls_active_prof_ring;
    if (!ring || !raw_stream || slot < 0) { return; }
    prof_end_stream(ring, static_cast<argus_gpu_stream_t>(raw_stream), slot);
}

int argus_cuda_op_prof_begin_cb(void * raw_stream, const struct ggml_tensor * dst) {
    ArgusCudaProfRing * ring = tls_active_prof_ring;
    if (!ring || !raw_stream || !is_lm_head_node(dst)) {
        return -1;
    }
    return prof_begin_stream(ring, static_cast<argus_gpu_stream_t>(raw_stream), ARGUS_CUDA_PROF_LM_HEAD);
}

void argus_cuda_op_prof_end_cb(void * raw_stream, int slot) {
    ArgusCudaProfRing * ring = tls_active_prof_ring;
    if (!ring || !raw_stream || slot < 0) {
        return;
    }
    prof_end_stream(ring, static_cast<argus_gpu_stream_t>(raw_stream), slot);
}

void argus_cuda_op_prof_replay_cb(const struct ggml_cgraph * cgraph) {
    ArgusCudaProfRing * ring = tls_active_prof_ring;
    if (!ring || !cgraph) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (is_lm_head_node(cgraph->nodes[i])) {
            ring->skipped_cuda_graph[ARGUS_CUDA_PROF_LM_HEAD] += 1;
            return;
        }
    }
}
} // namespace

ArgusCudaProfRing * argus_cuda_prof_create() {
    auto * ring = new ArgusCudaProfRing();
    for (int i = 0; i < ArgusCudaProfRing::kCapacity; ++i) {
        if (argus_gpu_event_create(&ring->start[i]) != argus_gpu_success ||
            argus_gpu_event_create(&ring->end[i]) != argus_gpu_success) {
            for (int j = 0; j <= i; ++j) {
                if (ring->start[j]) { argus_gpu_event_destroy(ring->start[j]); }
                if (ring->end[j]) { argus_gpu_event_destroy(ring->end[j]); }
            }
            delete ring;
            return nullptr;
        }
    }
    ring->valid = true;
    return ring;
}

void argus_cuda_prof_destroy(ArgusCudaProfRing * ring) {
    if (!ring) { return; }
    if (tls_active_prof_ring == ring) {
        tls_active_prof_ring = nullptr;
    }
    for (int i = 0; i < ArgusCudaProfRing::kCapacity; ++i) {
        if (ring->start[i]) { argus_gpu_event_destroy(ring->start[i]); }
        if (ring->end[i]) { argus_gpu_event_destroy(ring->end[i]); }
    }
    delete ring;
}

void argus_cuda_prof_set_active_ring(ArgusCudaProfRing * ring) {
    tls_active_prof_ring = ring;
}

void argus_cuda_prof_register_op_hooks() {
    static const bool registered = []() {
        ggml_backend_cuda_register_argus_op_prof(
            argus_cuda_op_prof_begin_cb,
            argus_cuda_op_prof_end_cb,
            argus_cuda_op_prof_replay_cb);
        return true;
    }();
    (void) registered;
}

int argus_cuda_prof_begin(void * ctx, struct ggml_backend * backend, uint8_t tag) {
    auto * ring = static_cast<ArgusCudaProfRing *>(ctx);
    if (!ring || !ring->valid || !backend) { return -1; }
    void * raw_stream = ggml_backend_cuda_get_stream(backend);
    if (!raw_stream) { return -1; }
    return prof_begin_stream(ring, static_cast<argus_gpu_stream_t>(raw_stream), tag);
}

void argus_cuda_prof_end(void * ctx, struct ggml_backend * backend, int slot) {
    auto * ring = static_cast<ArgusCudaProfRing *>(ctx);
    if (!ring || !ring->valid || !backend || slot < 0 || slot >= ring->count) { return; }
    void * raw_stream = ggml_backend_cuda_get_stream(backend);
    if (!raw_stream) { return; }
    prof_end_stream(ring, static_cast<argus_gpu_stream_t>(raw_stream), slot);
}

void argus_cuda_prof_pair_cpu(void * ctx, int slot, uint64_t cpu_us) {
    auto * ring = static_cast<ArgusCudaProfRing *>(ctx);
    if (!ring || !ring->valid || slot < 0 || slot >= ring->count) { return; }
    ring->paired_cpu_us[slot] = cpu_us;
}

ArgusCudaProfResolved argus_cuda_prof_resolve(ArgusCudaProfRing * ring) {
    ArgusCudaProfResolved out{};
    if (!ring || !ring->valid) {
        return out;
    }
    out.overflows                        = ring->overflows;
    out.lm_head_hw_skipped_cuda_graph    = ring->skipped_cuda_graph[ARGUS_CUDA_PROF_LM_HEAD];
    out.logits_d2h_hw_skipped_cuda_graph = ring->skipped_cuda_graph[ARGUS_CUDA_PROF_LOGITS_D2H];
    for (int i = 0; i < ring->count; ++i) {
        if (!ring->ended[i]) { continue; }
        float ms = 0.0f;
        if (argus_gpu_event_elapsed_ms(&ms, ring->start[i], ring->end[i]) == argus_gpu_success && ms >= 0.0f) {
            const uint64_t hw_us = static_cast<uint64_t>(ms * 1000.0f + 0.5f);
            switch (ring->tag[i]) {
                case ARGUS_CUDA_PROF_PRE_OVERLAP:
                    out.gpu_pre_hw_us += hw_us;
                    out.overlap_upper_bound_us += std::min(ring->paired_cpu_us[i], hw_us);
                    break;
                case ARGUS_CUDA_PROF_HEA_OVERLAP:
                    out.gpu_pre_hw_us              += hw_us;
                    out.overlap_upper_bound_us     += std::min(ring->paired_cpu_us[i], hw_us);
                    out.hea_gpu_pre_hw_us          += hw_us;
                    out.hea_cpu_paired_us          += ring->paired_cpu_us[i];
                    out.hea_overlap_upper_bound_us += std::min(ring->paired_cpu_us[i], hw_us);
                    out.hea_overlap_samples        += 1;
                    break;
                case ARGUS_CUDA_PROF_HEA_MERGE:
                    // Proper subset of gpu_post_hw_us (NOT added to gpu_active_hw_us).
                    out.hea_merge_hw_us   += hw_us;
                    out.hea_merge_samples += 1;
                    break;
                case ARGUS_CUDA_PROF_POST:
                    out.gpu_post_hw_us += hw_us;
                    break;
                case ARGUS_CUDA_PROF_LAST_GPU_SPLIT:
                    // Proper subset of gpu_post_hw_us: recorded in both gpu_post_hw_us and last_gpu_split_hw_us
                    // so gpu_active_hw_us = gpu_pre_hw_us + gpu_post_hw_us + logits_d2h_hw_us never double-counts.
                    out.gpu_post_hw_us       += hw_us;
                    out.last_gpu_split_hw_us += hw_us;
                    break;
                case ARGUS_CUDA_PROF_LM_HEAD:
                    // Proper subset of last_gpu_split_hw_us (NOT added to gpu_post_hw_us).
                    out.lm_head_hw_us      += hw_us;
                    out.lm_head_hw_samples += 1;
                    break;
                case ARGUS_CUDA_PROF_LOGITS_D2H:
                    // Post-split D2H copy on compute stream (disjoint from gpu_post_hw_us).
                    out.logits_d2h_hw_us      += hw_us;
                    out.logits_d2h_hw_samples += 1;
                    break;
                default:
                    break;
            }
        }
    }
    ring->count     = 0;
    ring->overflows = 0;
    std::memset(ring->skipped_cuda_graph, 0, sizeof(ring->skipped_cuda_graph));
    return out;
}

// ---------------------------------------------------------------------------
// P2: Double-buffered async P3 DMA engine (dedicated CUDA copy stream +
// 2x16 MiB pinned host bounce ring + background staging worker thread).
// ---------------------------------------------------------------------------
struct ArgusP3Job {
    int slot = 0;
    int layer_idx = -1;
    std::vector<ArgusP3UploadItem> items;
    bool release_overflow = false;
    ArgusP3PostCopyFn post_cb = nullptr;
};

struct ArgusP3Dma {
    size_t chunk_bytes = size_t(2) << 20;   // configurable via ARGUS_P3_CHUNK_MIB (default 2 MiB)
    struct UnrepackSlice {
        ArgusP3UnrepackKind kind = argus_unrepack_none;
        void * dst = nullptr;
        const void * src = nullptr;
        int64_t nblocks = 0;
        int64_t nstrips = 0;
    };

    int device = 0;
    int unrepack_threads = 1;
    argus_gpu_stream_t dma_stream = nullptr;
    void * bounce[2] = {nullptr, nullptr};
    argus_gpu_event_t bounce_done[2] = {nullptr, nullptr};
    argus_gpu_event_t dma_done[2] = {nullptr, nullptr};
    argus_gpu_event_t compute_done[2] = {nullptr, nullptr};
    std::atomic<bool> yield_requested{false};

    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::deque<ArgusP3Job> queue;
    bool slot_busy[2] = {false, false};
    bool slot_has_dma_event[2] = {false, false};
    bool slot_compute_recorded[2] = {false, false};
    bool stop = false;
    std::thread worker;

    std::mutex helper_mtx;
    std::condition_variable helper_cv;
    UnrepackSlice helper_slice{};
    bool helper_has_work = false;
    bool helper_stop = false;
    std::thread helper_worker;
};

static void argus_unrepack_dispatch(const ArgusP3Dma::UnrepackSlice & sl) {
    if (sl.kind == argus_unrepack_q4_0_8x8) {
        argus_unrepack_q4_0x8_strips(sl.dst, sl.src, sl.nblocks, sl.nstrips);
    } else if (sl.kind == argus_unrepack_q4_k_8x8) {
        argus_unrepack_q4_kx8_strips(sl.dst, sl.src, sl.nblocks, sl.nstrips, 8);
    } else if (sl.kind == argus_unrepack_q4_k_8x4) {
        argus_unrepack_q4_kx8_strips(sl.dst, sl.src, sl.nblocks, sl.nstrips, 4);
    }
}

static void argus_p3_helper_loop(ArgusP3Dma * dma) {
    while (true) {
        ArgusP3Dma::UnrepackSlice sl{};
        {
            std::unique_lock<std::mutex> lk(dma->helper_mtx);
            dma->helper_cv.wait(lk, [&] { return dma->helper_stop || dma->helper_has_work; });
            if (dma->helper_stop && !dma->helper_has_work) {
                break;
            }
            sl = dma->helper_slice;
        }
        argus_unrepack_dispatch(sl);
        {
            std::lock_guard<std::mutex> lk(dma->helper_mtx);
            dma->helper_has_work = false;
        }
        dma->helper_cv.notify_one();
    }
}

static void argus_unrepack_chunk(
        ArgusP3Dma * dma, ArgusP3UnrepackKind kind, void * dst, const void * src,
        int64_t nblocks, size_t strip_bytes, int64_t cur_strips) {
    if (dma->unrepack_threads >= 2 && cur_strips >= 4 && dma->helper_worker.joinable()) {
        const int64_t mid = cur_strips / 2;
        const size_t mid_bytes = static_cast<size_t>(mid) * strip_bytes;
        {
            std::lock_guard<std::mutex> lk(dma->helper_mtx);
            dma->helper_slice = {
                kind,
                static_cast<uint8_t *>(dst) + mid_bytes,
                static_cast<const uint8_t *>(src) + mid_bytes,
                nblocks,
                cur_strips - mid,
            };
            dma->helper_has_work = true;
        }
        dma->helper_cv.notify_one();
        argus_unrepack_dispatch({kind, dst, src, nblocks, mid});
        std::unique_lock<std::mutex> lk(dma->helper_mtx);
        dma->helper_cv.wait(lk, [&] { return !dma->helper_has_work; });
    } else {
        argus_unrepack_dispatch({kind, dst, src, nblocks, cur_strips});
    }
}

static void argus_p3_dma_worker_loop(ArgusP3Dma * dma) {
    argus_gpu_set_device(dma->device);
    bool bounce_in_flight[2] = {false, false};
    size_t chunk_seq = 0;

    while (true) {
        ArgusP3Job job;
        bool wait_compute_event = false;
        {
            std::unique_lock<std::mutex> lk(dma->mtx);
            dma->cv_work.wait(lk, [&] { return dma->stop || !dma->queue.empty(); });
            if (dma->stop && dma->queue.empty()) {
                break;
            }
            job = std::move(dma->queue.front());
            dma->queue.pop_front();
            wait_compute_event = dma->slot_compute_recorded[job.slot];
            dma->slot_compute_recorded[job.slot] = false;
        }

        if (job.items.empty()) {
            std::lock_guard<std::mutex> lk(dma->mtx);
            dma->slot_has_dma_event[job.slot] = false;
            dma->slot_busy[job.slot] = false;
            dma->cv_done.notify_all();
            continue;
        }

        if (wait_compute_event) {
            argus_gpu_stream_wait_event(dma->dma_stream, dma->compute_done[job.slot], 0);
        }

        for (const auto & item : job.items) {
            if (!item.dst_dev || !item.src_host || item.nbytes == 0) {
                continue;
            }
            const uint8_t * src_base = static_cast<const uint8_t *>(item.src_host);
            uint8_t * dst_base = static_cast<uint8_t *>(item.dst_dev);

            const bool is_q40 = (item.unrepack_kind == argus_unrepack_q4_0_8x8 && item.ne0 >= 32 && item.nrows >= 8);
            const bool is_q4k = ((item.unrepack_kind == argus_unrepack_q4_k_8x8 ||
                                  item.unrepack_kind == argus_unrepack_q4_k_8x4) &&
                                 item.ne0 >= 256 && item.nrows >= 8);

            if (is_q40 || is_q4k) {
                const int64_t nblocks = is_q40 ? (item.ne0 / 32) : (item.ne0 / 256);
                const size_t strip_bytes = static_cast<size_t>(nblocks) * (is_q40 ? 144u : 1152u);
                const int64_t total_strips = item.nrows / 8;
                GGML_ASSERT(strip_bytes <= dma->chunk_bytes);
                const int64_t max_strips = std::max<int64_t>(1, static_cast<int64_t>(dma->chunk_bytes / strip_bytes));
                for (int64_t s = 0; s < total_strips; s += max_strips) {
                    while (dma->yield_requested.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                    const int64_t cur_strips = std::min(max_strips, total_strips - s);
                    const size_t off = static_cast<size_t>(s) * strip_bytes;
                    const size_t len = static_cast<size_t>(cur_strips) * strip_bytes;
                    const int bi = static_cast<int>(chunk_seq++ & 1u);
                    if (bounce_in_flight[bi]) {
                        argus_gpu_event_sync(dma->bounce_done[bi]);
                    }
                    argus_unrepack_chunk(dma, item.unrepack_kind, dma->bounce[bi], src_base + off, nblocks, strip_bytes, cur_strips);
                    while (dma->yield_requested.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                    argus_gpu_memcpy_async_h2d(dst_base + off, dma->bounce[bi], len, dma->dma_stream);
                    argus_gpu_event_record(dma->bounce_done[bi], dma->dma_stream);
                    bounce_in_flight[bi] = true;
                }
            } else {
                for (size_t off = 0; off < item.nbytes; off += dma->chunk_bytes) {
                    while (dma->yield_requested.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                    const size_t len = std::min(dma->chunk_bytes, item.nbytes - off);
                    const int bi = static_cast<int>(chunk_seq++ & 1u);
                    if (bounce_in_flight[bi]) {
                        argus_gpu_event_sync(dma->bounce_done[bi]);
                    }
                    std::memcpy(dma->bounce[bi], src_base + off, len);
                    while (dma->yield_requested.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                    argus_gpu_memcpy_async_h2d(dst_base + off, dma->bounce[bi], len, dma->dma_stream);
                    argus_gpu_event_record(dma->bounce_done[bi], dma->dma_stream);
                    bounce_in_flight[bi] = true;
                }
            }

            if (job.post_cb && item.host_tensor) {
                job.post_cb(item.host_tensor, job.layer_idx, job.release_overflow);
            }
        }

        argus_gpu_event_record(dma->dma_done[job.slot], dma->dma_stream);
        {
            std::lock_guard<std::mutex> lk(dma->mtx);
            dma->slot_has_dma_event[job.slot] = true;
            dma->slot_busy[job.slot] = false;
            dma->cv_done.notify_all();
        }
    }
}

ArgusP3Dma * argus_p3_dma_create() {
    auto * dma = new ArgusP3Dma();
    dma->chunk_bytes = argus_get_config().p3_chunk_bytes;
    dma->unrepack_threads = (std::thread::hardware_concurrency() >= 4u) ? 2 : 1;
    if (const char * env = std::getenv("ARGUS_P3_UNREPACK_THREADS")) {
        if (std::strcmp(env, "1") == 0) { dma->unrepack_threads = 1; }
        else if (std::strcmp(env, "2") == 0) { dma->unrepack_threads = 2; }
    }
    argus_gpu_get_device(&dma->device);
    int least_prio = 0, greatest_prio = 0;
    argus_gpu_device_stream_priority_range(&least_prio, &greatest_prio);
    bool ok = argus_gpu_stream_create_priority(&dma->dma_stream, argus_gpu_stream_non_blocking, least_prio) == argus_gpu_success;
    if (!ok) {
        ok = argus_gpu_stream_create_flags(&dma->dma_stream, argus_gpu_stream_non_blocking) == argus_gpu_success;
    }
    for (int i = 0; i < 2 && ok; ++i) {
        ok = ok && (argus_gpu_host_alloc(&dma->bounce[i], dma->chunk_bytes, argus_gpu_host_alloc_default) == argus_gpu_success);
        ok = ok && (argus_gpu_event_create_flags(&dma->bounce_done[i], argus_gpu_event_disable_timing) == argus_gpu_success);
        ok = ok && (argus_gpu_event_create_flags(&dma->dma_done[i], argus_gpu_event_disable_timing) == argus_gpu_success);
        ok = ok && (argus_gpu_event_create_flags(&dma->compute_done[i], argus_gpu_event_disable_timing) == argus_gpu_success);
    }
    if (!ok) {
        argus_p3_dma_destroy(dma);
        return nullptr;
    }
    if (dma->unrepack_threads >= 2) {
        dma->helper_worker = std::thread(argus_p3_helper_loop, dma);
    }
    dma->worker = std::thread(argus_p3_dma_worker_loop, dma);
    return dma;
}

void argus_p3_dma_destroy(ArgusP3Dma * dma) {
    if (!dma) { return; }
    dma->yield_requested.store(false, std::memory_order_release);
    if (dma->worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(dma->mtx);
            dma->stop = true;
        }
        dma->cv_work.notify_all();
        dma->worker.join();
    }
    if (dma->helper_worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(dma->helper_mtx);
            dma->helper_stop = true;
        }
        dma->helper_cv.notify_all();
        dma->helper_worker.join();
    }
    if (dma->dma_stream) {
        argus_gpu_stream_sync(dma->dma_stream);
        argus_gpu_stream_destroy(dma->dma_stream);
    }
    for (int i = 0; i < 2; ++i) {
        if (dma->bounce[i]) { argus_gpu_free_host(dma->bounce[i]); }
        if (dma->bounce_done[i]) { argus_gpu_event_destroy(dma->bounce_done[i]); }
        if (dma->dma_done[i]) { argus_gpu_event_destroy(dma->dma_done[i]); }
        if (dma->compute_done[i]) { argus_gpu_event_destroy(dma->compute_done[i]); }
    }
    delete dma;
}

void argus_p3_dma_submit(
        ArgusP3Dma * dma, int slot, int layer_idx,
        const ArgusP3UploadItem * items, size_t n_items,
        bool release_overflow, ArgusP3PostCopyFn post_cb) {
    if (!dma || slot < 0 || slot > 1) { return; }
    ArgusP3Job job;
    job.slot = slot;
    job.layer_idx = layer_idx;
    if (items && n_items > 0) {
        job.items.assign(items, items + n_items);
    }
    job.release_overflow = release_overflow;
    job.post_cb = post_cb;
    {
        std::unique_lock<std::mutex> lk(dma->mtx);
        // Ensure any earlier queued upload for the same slot has completed before reusing it.
        dma->cv_done.wait(lk, [&] { return !dma->slot_busy[slot]; });
        dma->slot_busy[slot] = true;
        dma->slot_has_dma_event[slot] = false;
        dma->queue.push_back(std::move(job));
    }
    dma->cv_work.notify_one();
}

void argus_p3_dma_wait_slot(ArgusP3Dma * dma, int slot, struct ggml_backend * compute_backend) {
    if (!dma || slot < 0 || slot > 1) { return; }
    bool has_event = false;
    {
        std::unique_lock<std::mutex> lk(dma->mtx);
        dma->cv_done.wait(lk, [&] { return !dma->slot_busy[slot]; });
        has_event = dma->slot_has_dma_event[slot];
    }
    if (!has_event) { return; }
    void * raw_stream = compute_backend ? ggml_backend_cuda_get_stream(compute_backend) : nullptr;
    if (raw_stream) {
        argus_gpu_stream_wait_event(static_cast<argus_gpu_stream_t>(raw_stream), dma->dma_done[slot], 0);
    } else {
        argus_gpu_event_sync(dma->dma_done[slot]);
    }
}

void argus_p3_dma_mark_compute_done(ArgusP3Dma * dma, int slot, struct ggml_backend * compute_backend) {
    if (!dma || slot < 0 || slot > 1) { return; }
    void * raw_stream = compute_backend ? ggml_backend_cuda_get_stream(compute_backend) : nullptr;
    if (raw_stream) {
        argus_gpu_event_record(dma->compute_done[slot], static_cast<argus_gpu_stream_t>(raw_stream));
        std::lock_guard<std::mutex> lk(dma->mtx);
        dma->slot_compute_recorded[slot] = true;
    }
}

void argus_p3_dma_set_yield(ArgusP3Dma * dma, bool pause) {
    if (!dma) { return; }
    dma->yield_requested.store(pause, std::memory_order_release);
}

void argus_p3_dma_drain(ArgusP3Dma * dma) {
    if (!dma) { return; }
    dma->yield_requested.store(false, std::memory_order_release);
    {
        std::unique_lock<std::mutex> lk(dma->mtx);
        dma->cv_done.wait(lk, [&] { return dma->queue.empty() && !dma->slot_busy[0] && !dma->slot_busy[1]; });
        dma->slot_compute_recorded[0] = false;
        dma->slot_compute_recorded[1] = false;
        dma->slot_has_dma_event[0] = false;
        dma->slot_has_dma_event[1] = false;
    }
    argus_gpu_stream_sync(dma->dma_stream);
}

