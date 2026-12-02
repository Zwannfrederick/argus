// The one external custom operation ARGUS registers with the CUDA backend, and the kind
// dispatch behind it.
#include "ggml_cuda_external.h"
#include "argus_decode_profile.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <cstring>

namespace {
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
        default: GGML_ABORT("ARGUS CUDA node of unknown kind");
    }
}

void register_external_op() {
    static const bool registered = [] {
        ggml_backend_cuda_register_custom_op(cpu_refused, compute);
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
    static constexpr int kCapacity = 256;
    cudaEvent_t start[kCapacity]{};
    cudaEvent_t end[kCapacity]{};
    bool        is_overlap_pre[kCapacity]{};
    bool        ended[kCapacity]{};
    uint64_t    paired_cpu_us[kCapacity]{};
    int         count     = 0;
    uint64_t    overflows = 0;
    bool        valid     = false;
};

ArgusCudaProfRing * argus_cuda_prof_create() {
    auto * ring = new ArgusCudaProfRing();
    for (int i = 0; i < ArgusCudaProfRing::kCapacity; ++i) {
        if (cudaEventCreate(&ring->start[i]) != cudaSuccess ||
            cudaEventCreate(&ring->end[i]) != cudaSuccess) {
            for (int j = 0; j <= i; ++j) {
                if (ring->start[j]) { cudaEventDestroy(ring->start[j]); }
                if (ring->end[j]) { cudaEventDestroy(ring->end[j]); }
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
    for (int i = 0; i < ArgusCudaProfRing::kCapacity; ++i) {
        if (ring->start[i]) { cudaEventDestroy(ring->start[i]); }
        if (ring->end[i]) { cudaEventDestroy(ring->end[i]); }
    }
    delete ring;
}

int argus_cuda_prof_begin(void * ctx, struct ggml_backend * backend, bool is_overlap_pre) {
    auto * ring = static_cast<ArgusCudaProfRing *>(ctx);
    if (!ring || !ring->valid || !backend) { return -1; }
    void * raw_stream = ggml_backend_cuda_get_stream(backend);
    if (!raw_stream) { return -1; }
    if (ring->count >= ArgusCudaProfRing::kCapacity) {
        ring->overflows += 1;
        return -1;
    }
    const int slot = ring->count++;
    ring->is_overlap_pre[slot] = is_overlap_pre;
    ring->ended[slot]          = false;
    ring->paired_cpu_us[slot]  = 0;
    if (cudaEventRecord(ring->start[slot], static_cast<cudaStream_t>(raw_stream)) != cudaSuccess) {
        ring->count -= 1;
        return -1;
    }
    return slot;
}

void argus_cuda_prof_end(void * ctx, struct ggml_backend * backend, int slot) {
    auto * ring = static_cast<ArgusCudaProfRing *>(ctx);
    if (!ring || !ring->valid || !backend || slot < 0 || slot >= ring->count) { return; }
    void * raw_stream = ggml_backend_cuda_get_stream(backend);
    if (!raw_stream) { return; }
    if (cudaEventRecord(ring->end[slot], static_cast<cudaStream_t>(raw_stream)) == cudaSuccess) {
        ring->ended[slot] = true;
    }
}

void argus_cuda_prof_pair_cpu(void * ctx, int slot, uint64_t cpu_us) {
    auto * ring = static_cast<ArgusCudaProfRing *>(ctx);
    if (!ring || !ring->valid || slot < 0 || slot >= ring->count) { return; }
    ring->paired_cpu_us[slot] = cpu_us;
}

void argus_cuda_prof_resolve(
        ArgusCudaProfRing * ring,
        uint64_t * gpu_pre_hw_us,
        uint64_t * gpu_post_hw_us,
        uint64_t * overlap_upper_bound_us,
        uint64_t * overflows) {
    uint64_t pre_us  = 0;
    uint64_t post_us = 0;
    uint64_t ov_ub   = 0;
    uint64_t ovf     = 0;
    if (ring && ring->valid) {
        ovf = ring->overflows;
        for (int i = 0; i < ring->count; ++i) {
            if (!ring->ended[i]) { continue; }
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ring->start[i], ring->end[i]) == cudaSuccess && ms >= 0.0f) {
                const uint64_t hw_us = static_cast<uint64_t>(ms * 1000.0f + 0.5f);
                if (ring->is_overlap_pre[i]) {
                    pre_us += hw_us;
                    ov_ub  += std::min(ring->paired_cpu_us[i], hw_us);
                } else {
                    post_us += hw_us;
                }
            }
        }
        ring->count     = 0;
        ring->overflows = 0;
    }
    if (gpu_pre_hw_us) { *gpu_pre_hw_us = pre_us; }
    if (gpu_post_hw_us) { *gpu_post_hw_us = post_us; }
    if (overlap_upper_bound_us) { *overlap_upper_bound_us = ov_ub; }
    if (overflows) { *overflows = ovf; }
}

