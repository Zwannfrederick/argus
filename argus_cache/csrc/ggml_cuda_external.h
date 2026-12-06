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
    argus_kind_merge_partials = 3,   // HEA: GPU log-sum-exp merge of GPU partial + CPU partial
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

// Bit-exact inverse of ggml CPU_REPACK Q4_K_8x8 / Q4_K_8x4 (`repack_q4_K_to_q4_K_8_bl`) for
// streaming repacked host MoE tensors into standard Q4_K CUDA buffers during P3 layer-major prefill.
// `n_strip8` is the number of 8-row strips (`rows / 8`); `nblocks = ne0 / 256`; `interleave_block` is 8 or 4.
inline void argus_unrepack_q4_kx8_strips(
        void * dst_q4k, const void * src_q4kx8, int64_t nblocks, int64_t n_strip8, int interleave_block) {
    if (interleave_block != 8 && interleave_block != 4) { return; }
    constexpr size_t kBlockQ4KBytes = 144u;
    constexpr size_t kBlockQ4Kx8Bytes = 1152u;
    const size_t strip_bytes = static_cast<size_t>(nblocks) * kBlockQ4Kx8Bytes;
    const uint8_t * sbase = static_cast<const uint8_t *>(src_q4kx8);
    uint8_t * dbase = static_cast<uint8_t *>(dst_q4k);
    const size_t groups = 128u / static_cast<size_t>(interleave_block);
    const size_t ib = static_cast<size_t>(interleave_block);

    for (int64_t s = 0; s < n_strip8; ++s) {
        const uint8_t * src = sbase + static_cast<size_t>(s) * strip_bytes;
        uint8_t * dst = dbase + static_cast<size_t>(s) * strip_bytes;
        for (int64_t x = 0; x < nblocks; ++x) {
            const uint8_t * bx = src + static_cast<size_t>(x) * kBlockQ4Kx8Bytes;
            const uint8_t * d_src = bx;
            const uint8_t * dmin_src = bx + 16u;
            const uint8_t * sc_src = bx + 32u;
            const uint8_t * q_src = bx + 128u;

            uint8_t * out_blks[8];
            for (int j = 0; j < 8; ++j) {
                uint8_t * blk = dst + (static_cast<size_t>(j) * static_cast<size_t>(nblocks) + static_cast<size_t>(x)) * kBlockQ4KBytes;
                out_blks[j] = blk;
                std::memcpy(blk, d_src + static_cast<size_t>(j) * 2u, 2u);
                std::memcpy(blk + 2u, dmin_src + static_cast<size_t>(j) * 2u, 2u);
            }

            // Reconstruct the 12-byte Q4_K scales array per row from the 96-byte interleaved scales.
            for (int i = 0; i < 4; ++i) {
                const uint8_t * g0 = sc_src + static_cast<size_t>(i) * 12u;
                const uint8_t * g1 = sc_src + 48u + static_cast<size_t>(i) * 12u;
                uint8_t s0[8], m0[8], s1[8], m1[8];
                for (int r = 0; r < 4; ++r) {
                    s0[r]     = g0[r] & 63u;
                    s0[r + 4] = static_cast<uint8_t>(((g0[r] >> 2) & 48u) | (g0[r + 8] & 15u));
                    m0[r]     = g0[r + 4] & 63u;
                    m0[r + 4] = static_cast<uint8_t>(((g0[r + 4] >> 2) & 48u) | ((g0[r + 8] >> 4) & 15u));

                    s1[r]     = g1[r] & 63u;
                    s1[r + 4] = static_cast<uint8_t>(((g1[r] >> 2) & 48u) | (g1[r + 8] & 15u));
                    m1[r]     = g1[r + 4] & 63u;
                    m1[r + 4] = static_cast<uint8_t>(((g1[r + 4] >> 2) & 48u) | ((g1[r + 8] >> 4) & 15u));
                }
                for (int j = 0; j < 8; ++j) {
                    uint8_t * sc_out = out_blks[j] + 4u;
                    sc_out[i]     = static_cast<uint8_t>((s0[j] & 63u) | ((s1[j] & 48u) << 2));
                    sc_out[i + 4] = static_cast<uint8_t>((m0[j] & 63u) | ((m1[j] & 48u) << 2));
                    sc_out[i + 8] = static_cast<uint8_t>((s1[j] & 15u) | ((m1[j] & 15u) << 4));
                }
            }

            // De-interleave 1024 bytes of 4-bit quants across the 8 rows (128 bytes per row).
            if (interleave_block == 8) {
                for (size_t g = 0; g < 16u; ++g) {
                    const uint8_t * qg = q_src + g * 64u;
                    const size_t qoff = 16u + g * 8u;
                    for (int j = 0; j < 8; ++j) {
                        std::memcpy(out_blks[j] + qoff, qg + static_cast<size_t>(j) * 8u, 8u);
                    }
                }
            } else {
                for (size_t g = 0; g < groups; ++g) {
                    const uint8_t * qg = q_src + g * (8u * ib);
                    const size_t qoff = 16u + g * ib;
                    for (int j = 0; j < 8; ++j) {
                        std::memcpy(out_blks[j] + qoff, qg + static_cast<size_t>(j) * ib, ib);
                    }
                }
            }
        }
    }
}

enum ArgusP3UnrepackKind : uint8_t {
    argus_unrepack_none     = 0,
    argus_unrepack_q4_0_8x8 = 1,
    argus_unrepack_q4_k_8x8 = 2,
    argus_unrepack_q4_k_8x4 = 3,
};

// Double-buffered async P3 DMA engine (dedicated CUDA copy stream + 2x2 MiB pinned bounce ring
// + background staging thread so unpinned mmap or CPU_REPACK tensors truly overlap with compute).
struct ArgusP3Dma;
struct ArgusP3UploadItem {
    void * dst_dev = nullptr;
    const void * src_host = nullptr;
    size_t nbytes = 0;
    ArgusP3UnrepackKind unrepack_kind = argus_unrepack_none;
    int64_t ne0 = 0;
    int64_t nrows = 0;
    ggml_tensor * host_tensor = nullptr;
};
using ArgusP3PostCopyFn = void (*)(ggml_tensor * host_tensor, int layer_idx, bool release_overflow);

#if defined(ARGUS_CUDA) || defined(ARGUS_HIP)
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
