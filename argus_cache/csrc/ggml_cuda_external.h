// ARGUS CUDA graph nodes: every one is the same external custom operation registered with
// the CUDA backend, told apart by a kind stored in op_params after the attention scale.
// Not an API.
#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

enum ArgusCudaKind : int32_t {
    argus_kind_decode_partials = 0,  // S1: per-chunk decode partials over GPU-resident cells
    argus_kind_partials_reduce = 1,  // S1: chunk partials merged into one per row
    argus_kind_tier_append = 2,      // tiers: new K/V rows into pinned host storage and its mirror
};

// A CUDA node of `kind` with an F32 result of shape [ne0, ne1, ne2]. `scale` and `extra`
// are stored for the kinds that read them back.
ggml_tensor * argus_cuda_external_op(ggml_context * ctx, int64_t ne0, int64_t ne1, int64_t ne2,
                                     ggml_tensor ** args, int n_args, ArgusCudaKind kind, float scale,
                                     int64_t extra = 0);
// The same as an in-place node on `a` (the result is a view of it, so GGML's scheduler places
// the node wherever `a` lives); args become src[1..].
ggml_tensor * argus_cuda_external_inplace(ggml_context * ctx, ggml_tensor * a, ggml_tensor ** args, int n_args,
                                          ArgusCudaKind kind, float scale, int64_t extra = 0);
int32_t argus_cuda_external_kind(const ggml_tensor * tensor); // -1 for any other node
float argus_cuda_external_scale(const ggml_tensor * tensor);
int64_t argus_cuda_external_extra(const ggml_tensor * tensor);

// Handler of every kind, run on the CUDA backend's stream.
void argus_cuda_split_compute(ggml_tensor * dst, int device, void * stream);

// Bit-exact inverse of ggml CPU_REPACK Q4_0_8x8 (`repack_q4_0_to_q4_0_8_bl`) for streaming
// repacked host MoE tensors into standard Q4_0 CUDA buffers during P3 layer-major prefill.
// `n_strip8` is the number of 8-row strips (`rows / 8`); `nblocks = ne0 / 32`.
inline void argus_unrepack_q4_0x8_strips(
        void * dst_q4, const void * src_q4x8, int64_t nblocks, int64_t n_strip8) {
    constexpr uint64_t xor_mask = 0x8888888888888888ULL;
    const size_t strip_bytes = static_cast<size_t>(nblocks) * 144u;
    const uint8_t * sbase = static_cast<const uint8_t *>(src_q4x8);
    uint8_t * dbase = static_cast<uint8_t *>(dst_q4);
    for (int64_t s = 0; s < n_strip8; ++s) {
        const uint8_t * src = sbase + static_cast<size_t>(s) * strip_bytes;
        uint8_t * dst = dbase + static_cast<size_t>(s) * strip_bytes;
        for (int64_t x = 0; x < nblocks; ++x) {
            const uint8_t * bx = src + static_cast<size_t>(x) * 144u;
            const uint8_t * d_src = bx;
            const uint8_t * q_src = bx + 16u;
            for (int i = 0; i < 8; ++i) {
                uint8_t * out_blk = dst + (static_cast<size_t>(i) * static_cast<size_t>(nblocks) + static_cast<size_t>(x)) * 18u;
                std::memcpy(out_blk, d_src + static_cast<size_t>(i) * 2u, 2u);
                uint64_t lo, hi;
                std::memcpy(&lo, q_src + static_cast<size_t>(i) * 8u, 8u);
                std::memcpy(&hi, q_src + static_cast<size_t>(i + 8) * 8u, 8u);
                lo ^= xor_mask;
                hi ^= xor_mask;
                std::memcpy(out_blk + 2u, &lo, 8u);
                std::memcpy(out_blk + 10u, &hi, 8u);
            }
        }
    }
}

// Double-buffered async P3 DMA engine (dedicated CUDA copy stream + 2x16 MiB pinned bounce ring
// + background staging thread so unpinned mmap or CPU_REPACK tensors truly overlap with compute).
struct ArgusP3Dma;
struct ArgusP3UploadItem {
    void * dst_dev = nullptr;
    const void * src_host = nullptr;
    size_t nbytes = 0;
    bool unrepack_q4_0_8x8 = false;
    int64_t ne0 = 0;
    int64_t nrows = 0;
    ggml_tensor * host_tensor = nullptr;
};
using ArgusP3PostCopyFn = void (*)(ggml_tensor * host_tensor, int layer_idx, bool release_overflow);

#ifdef ARGUS_CUDA
ArgusP3Dma * argus_p3_dma_create();
void         argus_p3_dma_destroy(ArgusP3Dma * dma);
void         argus_p3_dma_submit(ArgusP3Dma * dma, int slot, int layer_idx,
                                 const ArgusP3UploadItem * items, size_t n_items,
                                 bool release_overflow, ArgusP3PostCopyFn post_cb);
void         argus_p3_dma_wait_slot(ArgusP3Dma * dma, int slot, struct ggml_backend * compute_backend);
void         argus_p3_dma_mark_compute_done(ArgusP3Dma * dma, int slot, struct ggml_backend * compute_backend);
void         argus_p3_dma_set_yield(ArgusP3Dma * dma, bool pause);
void         argus_p3_dma_drain(ArgusP3Dma * dma);
#else
inline ArgusP3Dma * argus_p3_dma_create() { return nullptr; }
inline void         argus_p3_dma_destroy(ArgusP3Dma *) {}
inline void         argus_p3_dma_submit(ArgusP3Dma *, int, int, const ArgusP3UploadItem *, size_t, bool, ArgusP3PostCopyFn) {}
inline void         argus_p3_dma_wait_slot(ArgusP3Dma *, int, struct ggml_backend *) {}
inline void         argus_p3_dma_mark_compute_done(ArgusP3Dma *, int, struct ggml_backend *) {}
inline void         argus_p3_dma_set_yield(ArgusP3Dma *, bool) {}
inline void         argus_p3_dma_drain(ArgusP3Dma *) {}
#endif
