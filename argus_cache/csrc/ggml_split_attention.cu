// S1, GPU side: decode partials over GPU-resident KV cells, then one merge per row.
// A block is 8 warps over one (KV head, chunk of cells, group of up to 8 query rows), one
// warp per row. Tiles of K, then of V, are staged in shared memory with coalesced loads;
// a lane computes whole dot products of its cell (no per-cell reductions), the softmax is
// updated once per tile, and each lane owns D/32 output elements. A second kernel merges
// the chunks of a row in order. Accumulation is F32 throughout.
#include "ggml_split_attention.h"
#include "ggml_cuda_external.h"
#include "ggml_decode_attention.h"
#include "argus_config.h"
#include "argus_gpu_runtime.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
constexpr int rows_per_block = 8;  // one warp per query row
constexpr int chunk_cells = 512;

// Cells per tile, and lanes per cell so that a warp covers a tile.
template <int D> constexpr int tile_cells = D >= 512 ? 16 : 32;
// half2 words per shared tile row: odd, so lanes reading different rows at the same column
// fall in different banks.
template <int D> constexpr int row_words = D / 2 + 1;

void check(argus_gpu_error_t status) {
    if (status != argus_gpu_success) { throw std::runtime_error(std::string("ARGUS split attention: ") + argus_gpu_get_error_string(status)); }
}

std::atomic<uint64_t> gpu_kernel_ns[ARGUS_MAX_TRACKED_LAYERS];

ArgusK1Stats get_gpu_layer_stats(int il) {
    if (il < 0 || il >= ARGUS_MAX_TRACKED_LAYERS) { return {}; }
    return {gpu_kernel_ns[il].load(std::memory_order_relaxed)};
}

void reset_gpu_stats() {
    for (auto & ns : gpu_kernel_ns) { ns.store(0, std::memory_order_relaxed); }
}

bool profile_kernels_enabled() {
    static const bool enabled = [] {
        const char * prof = std::getenv("ARGUS_PROFILE_KERNELS");
        return prof && std::strcmp(prof, "1") == 0;
    }();
    return enabled;
}

struct Problem {
    const char * q; size_t q_head, q_token;
    const char * k; size_t k_head, k_cell;
    const char * v; size_t v_head, v_cell;
    const char * mask; size_t mask_token; bool mask_f16; long long mask_cell0;
    int cells, rows, group, heads_kv;
    float scale;
    int layer_il;
    int k_type, v_type;  // GGML_TYPE_F16, or Q8_0 / Q4_0 for a mirror kept in the host's blocks
};

__device__ float warp_sum(float x) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) { x += argus_shfl_xor_32(x, offset); }
    return x;
}

__device__ float warp_max(float x) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) { x = fmaxf(x, argus_shfl_xor_32(x, offset)); }
    return x;
}

__device__ float bias_at(const Problem & p, int token, int cell) {
    const char * row = p.mask + token * p.mask_token;
    const long long column = p.mask_cell0 + cell;
    return p.mask_f16 ? __half2float(reinterpret_cast<const __half *>(row)[column])
                      : reinterpret_cast<const float *>(row)[column];
}

// Pair w of a Q8_0 / Q4_0 row, rounded to F16 exactly as dequant_mirror_kernel rounds it, so a
// quantized mirror yields the same tile, and the same output, as the F16 mirror it replaces.
__device__ __half2 quant_pair(const char * row, int type, int w) {
    const int e = 2 * w, blk = e / 32, lane = e % 32;
    if (type == GGML_TYPE_Q8_0) {
        const char * b = row + blk * 34;
        const float d = __half2float(*reinterpret_cast<const __half *>(b));
        const int8_t * qs = reinterpret_cast<const int8_t *>(b + 2);
        return __halves2half2(__float2half_rn(d * static_cast<float>(qs[lane])),
                              __float2half_rn(d * static_cast<float>(qs[lane + 1])));
    }
    const char * b = row + blk * 18;
    const float d = __half2float(*reinterpret_cast<const __half *>(b));
    const uint8_t * qs = reinterpret_cast<const uint8_t *>(b + 2);
    const int lo = lane < 16 ? (qs[lane] & 0x0F) : (qs[lane - 16] >> 4);
    const int hi = lane < 16 ? (qs[lane + 1] & 0x0F) : (qs[lane - 15] >> 4);
    return __halves2half2(__float2half_rn(d * static_cast<float>(lo - 8)), __float2half_rn(d * static_cast<float>(hi - 8)));
}

// n rows of one KV head, from cell `first`, into the shared tile (16-byte global loads for F16).
template <int D>
__device__ void load_tile(const char * base, size_t head_stride, size_t cell_stride, int type, int head_kv, int first,
                          int n, __half2 (*tile)[row_words<D>]) {
    if (type != GGML_TYPE_F16) {
        for (int i = threadIdx.x; i < n * (D / 2); i += blockDim.x) {
            const int c = i / (D / 2), w = i % (D / 2);
            tile[c][w] = quant_pair(base + head_kv * head_stride + (first + c) * cell_stride, type, w);
        }
        return;
    }
    constexpr int units = D / 8;  // 16-byte units per row
    for (int i = threadIdx.x; i < n * units; i += blockDim.x) {
        const int c = i / units, u = i % units;
        const uint4 raw = *reinterpret_cast<const uint4 *>(base + head_kv * head_stride + (first + c) * cell_stride + u * 16);
        const __half2 * pairs = reinterpret_cast<const __half2 *>(&raw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { tile[c][4 * u + j] = pairs[j]; }
    }
}

// grid (chunks, heads_kv, row groups), block 8 warps. partials[chunk][head_kv * rows + row][D + 2].
template <int D>
__global__ void __launch_bounds__(rows_per_block * 32) decode_partials(Problem p, float * partials) {
    constexpr int T = tile_cells<D>, lanes_per_cell = 32 / T, E = D / 32;
    constexpr int part_words = D / 2 / lanes_per_cell;
    __shared__ float q_shared[rows_per_block][D];
    __shared__ __half2 tile[T][row_words<D>];
    __shared__ float weights[rows_per_block][T];
    __shared__ int shared_last_valid_cell;

    const int lane = threadIdx.x % 32, r = threadIdx.x / 32;
    const int chunk = blockIdx.x, head_kv = blockIdx.y, row0 = blockIdx.z * rows_per_block;
    const int rows = min(rows_per_block, p.rows - row0);
    const bool active = r < rows;
    const int row = row0 + r, token = active ? row / p.group : 0;
    for (int i = threadIdx.x; i < rows * D; i += blockDim.x) {
        const int rr = i / D, d = i % D, rw = row0 + rr;
        const int t = rw / p.group, head = head_kv * p.group + rw % p.group;
        q_shared[rr][d] = reinterpret_cast<const float *>(p.q + head * p.q_head + t * p.q_token)[d];
    }

    const int c0 = chunk * chunk_cells, c_end = min(c0 + chunk_cells, p.cells);
    if (r == 0) {
        int found = c0 - 1;
        const int min_tok = row0 / p.group;
        const int max_tok = (row0 + rows - 1) / p.group;
        for (int c_base = c_end - 1; c_base >= c0; c_base -= 32) {
            const int c_idx = c_base - lane;
            bool ok = false;
            if (c_idx >= c0) {
                for (int tk = min_tok; tk <= max_tok; ++tk) {
                    if (bias_at(p, tk, c_idx) != -INFINITY) { ok = true; break; }
                }
            }
            const uint32_t m_ok = argus_ballot_32(ok);
            if (m_ok != 0u) {
                found = c_base - (argus_ffs_u32(m_ok) - 1);
                break;
            }
        }
        if (lane == 0) { shared_last_valid_cell = found; }
    }
    __syncthreads();

    float m = -INFINITY, l = 0.0f, acc[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) { acc[e] = 0.0f; }
    const int c1 = shared_last_valid_cell + 1;
    const int cell = lane / lanes_per_cell, part = lane % lanes_per_cell;

    for (int t0 = c0; t0 < c1; t0 += T) {
        const int n = min(T, c1 - t0);
        __syncthreads();  // the previous tile's V is no longer read
        load_tile<D>(p.k, p.k_head, p.k_cell, p.k_type, head_kv, t0, n, tile);
        __syncthreads();
        if (active) {
            float dot = 0.0f;
            if (cell < n) {
                const float2 * q2 = reinterpret_cast<const float2 *>(q_shared[r]);
                #pragma unroll 8
                for (int w = part * part_words; w < (part + 1) * part_words; ++w) {
                    const float2 k2 = __half22float2(tile[cell][w]);
                    const float2 qq = q2[w];
                    dot = fmaf(qq.x, k2.x, fmaf(qq.y, k2.y, dot));
                }
            }
            #pragma unroll
            for (int offset = lanes_per_cell / 2; offset > 0; offset /= 2) { dot += argus_shfl_xor_32(dot, offset); }
            float score = -INFINITY;
            if (cell < n) {
                const float bias = bias_at(p, token, t0 + cell);
                if (bias != -INFINITY) { score = fmaf(dot, p.scale, bias); }
            }
            const float top = fmaxf(m, warp_max(score));
            const float weight = score == -INFINITY ? 0.0f : expf(score - top);
            const float keep = m == -INFINITY ? 0.0f : expf(m - top);
            l = l * keep + warp_sum(part == 0 ? weight : 0.0f);
            m = top;
            #pragma unroll
            for (int e = 0; e < E; ++e) { acc[e] *= keep; }
            if (part == 0) { weights[r][cell] = weight; }
        }
        __syncthreads();  // every warp is done with K
        load_tile<D>(p.v, p.v_head, p.v_cell, p.v_type, head_kv, t0, n, tile);
        __syncthreads();
        if (active) {
            for (int c = 0; c < n; ++c) {
                const float weight = weights[r][c];
                if (weight == 0.0f) { continue; }
                #pragma unroll
                for (int e2 = 0; e2 < E / 2; ++e2) {
                    const float2 v2 = __half22float2(tile[c][e2 * 32 + lane]);
                    acc[2 * e2 + 0] = fmaf(weight, v2.x, acc[2 * e2 + 0]);
                    acc[2 * e2 + 1] = fmaf(weight, v2.y, acc[2 * e2 + 1]);
                }
            }
        }
    }
    if (active) {
        float * out = partials + (static_cast<size_t>(chunk) * p.heads_kv * p.rows + head_kv * p.rows + row) * (D + 2);
        if (lane == 0) { out[0] = m; out[1] = l; }
        #pragma unroll
        for (int e2 = 0; e2 < E / 2; ++e2) {
            const int base_d = 2 * (e2 * 32 + lane);
            out[2 + base_d + 0] = acc[2 * e2 + 0];
            out[2 + base_d + 1] = acc[2 * e2 + 1];
        }
    }
}

// grid (rows total), block 256: merge the chunks of one row in chunk order. With group > 0
// the row is normalized and written to its (head, token) place in [dv, n_head, n_tokens];
// otherwise it stays a partial in [rows][dv + 2].
__global__ void reduce_partials(const float * partials, const float * sinks, float * out, int chunks, int rows_total,
                                int dv, int group, int n_head, int rows_per_head) {
    const int row = blockIdx.x, stride = dv + 2;
    float max = -INFINITY, sum = 0.0f;
    float acc[2] = {0.0f, 0.0f};  // dv <= 512 over 256 threads
    for (int j = 0; j < chunks; ++j) {
        const float * partial = partials + (static_cast<size_t>(j) * rows_total + row) * stride;
        if (partial[1] == 0.0f) { continue; }
        const float merged = fmaxf(max, partial[0]);
        const float keep = expf(max - merged), add = expf(partial[0] - merged);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = threadIdx.x + i * blockDim.x;
            if (d < dv) { acc[i] = acc[i] * keep + partial[2 + d] * add; }
        }
        sum = sum * keep + partial[1] * add;
        max = merged;
    }
    if (group > 0) {
        const int head_kv = row / rows_per_head, r = row % rows_per_head;
        const int token = r / group, head = head_kv * group + r % group;
        if (sinks) {
            const float s = sinks[head];
            const float merged = fmaxf(max, s);
            const float keep = max == -INFINITY ? 0.0f : expf(max - merged);
            #pragma unroll
            for (int i = 0; i < 2; ++i) { acc[i] *= keep; }
            sum = sum * keep + expf(s - merged);
        }
        const float inverse = sum == 0.0f ? 0.0f : 1.0f / sum;
        float * result = out + (static_cast<size_t>(token) * n_head + head) * dv;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = threadIdx.x + i * blockDim.x;
            if (d < dv) { result[d] = acc[i] * inverse; }
        }
        return;
    }
    float * result = out + static_cast<size_t>(row) * stride;
    if (threadIdx.x == 0) { result[0] = max; result[1] = sum; }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d = threadIdx.x + i * blockDim.x;
        if (d < dv) { result[2 + d] = acc[i]; }
    }
}

// Parallel HEA GPU LSE merge: grid (rows_total), block 256.
// Combines two unnormalized partials [dv + 2, rows_total, 1] ({max, sum, unnormalized_out[dv]})
// using numerically stable log-sum-exp, applies optional sinks, and writes normalized [dv, n_head, n_tokens].
__global__ void merge_two_partials(const float * partial_a, const float * partial_b, const float * sinks,
                                   float * out, int rows_total, int dv, int group, int n_head, int rows_per_head) {
    const int row = blockIdx.x, stride = dv + 2;
    if (row >= rows_total) { return; }
    const float * pa = partial_a + static_cast<size_t>(row) * stride;
    const float * pb = partial_b + static_cast<size_t>(row) * stride;
    const float ma = pa[0], la = pa[1];
    const float mb = pb[0], lb = pb[1];

    float max_val = -INFINITY, sum = 0.0f;
    float acc[2] = {0.0f, 0.0f};
    if (la > 0.0f) {
        max_val = ma;
        sum = la;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = threadIdx.x + i * blockDim.x;
            if (d < dv) { acc[i] = pa[2 + d]; }
        }
    }
    if (lb > 0.0f) {
        const float merged = fmaxf(max_val, mb);
        const float keep = (max_val == -INFINITY) ? 0.0f : expf(max_val - merged);
        const float add = expf(mb - merged);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = threadIdx.x + i * blockDim.x;
            if (d < dv) { acc[i] = acc[i] * keep + pb[2 + d] * add; }
        }
        sum = sum * keep + lb * add;
        max_val = merged;
    }

    const int head_kv = row / rows_per_head, r = row % rows_per_head;
    const int token = r / group, head = head_kv * group + r % group;
    if (sinks) {
        const float s = sinks[head];
        const float merged = fmaxf(max_val, s);
        const float keep = (max_val == -INFINITY) ? 0.0f : expf(max_val - merged);
        #pragma unroll
        for (int i = 0; i < 2; ++i) { acc[i] *= keep; }
        sum = sum * keep + expf(s - merged);
    }
    const float inverse = (sum == 0.0f) ? 0.0f : (1.0f / sum);
    float * result = out + (static_cast<size_t>(token) * n_head + head) * dv;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d = threadIdx.x + i * blockDim.x;
        if (d < dv) { result[d] = acc[i] * inverse; }
    }
}

// grid (rows, ceil(width / 256)), block 256: row r of `rows` (F32) goes, rounded to F16 like
// GGML's CPU conversion (to nearest, ties to even), to mirror row min(indices[r], cells)
// and to host row indices[r] (F16, Q8_0, or Q4_0).
// A mirror of the host's type (mirror_quant) gets the same blocks as the host row; an F16 mirror
// gets the row rounded to F16.
__global__ void tier_append(const char * rows, size_t row_stride, const int64_t * indices, int width,
                            char * host, size_t host_row_bytes, int host_type, char * mirror, bool mirror_quant,
                            long long cells) {
    const int r = blockIdx.x, e = blockIdx.y * blockDim.x + threadIdx.x;
    if (e >= width) { return; }
    const long long target = indices[r];
    const float x = reinterpret_cast<const float *>(rows + r * row_stride)[e];
    const __half value = __float2half_rn(x);
    if (!mirror_quant) { reinterpret_cast<__half *>(mirror)[min(target, cells) * width + e] = value; }
    if (host_type == GGML_TYPE_F16) {
        reinterpret_cast<__half *>(host + target * host_row_bytes)[e] = value;
        return;
    }
    const int lane = threadIdx.x % 32, blk = e / 32;
    char * const mrow = mirror_quant ? mirror + min(target, cells) * host_row_bytes : nullptr;
    if (host_type == GGML_TYPE_Q8_0) {
        const float amax = warp_max(fabsf(x));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const __half dh = __float2half_rn(d);
        const int8_t q = static_cast<int8_t>(roundf(x * id));
        char * const dsts[2] = {host + target * host_row_bytes + blk * 34, mrow ? mrow + blk * 34 : nullptr};
        for (char * dst : dsts) {
            if (!dst) { continue; }
            if (lane == 0) { *reinterpret_cast<__half *>(dst) = dh; }
            reinterpret_cast<int8_t *>(dst + 2)[lane] = q;
        }
    } else if (host_type == GGML_TYPE_Q4_0) {
        float amax = fabsf(x), vmax = x;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            const float o_amax = argus_shfl_xor_32(amax, offset);
            const float o_vmax = argus_shfl_xor_32(vmax, offset);
            const int o_lane = lane ^ offset;
            if (o_amax > amax || (o_amax == amax && o_lane < lane)) { amax = o_amax; vmax = o_vmax; }
        }
        const float d = vmax / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const float x_hi = argus_shfl_down_32(x, 16);
        const __half dh = __float2half_rn(d);
        const uint8_t q0 = static_cast<uint8_t>(min(15, max(0, static_cast<int>(x * id + 8.5f))));
        const uint8_t q1 = static_cast<uint8_t>(min(15, max(0, static_cast<int>(x_hi * id + 8.5f))));
        char * const dsts[2] = {host + target * host_row_bytes + blk * 18, mrow ? mrow + blk * 18 : nullptr};
        for (char * dst : dsts) {
            if (!dst) { continue; }
            if (lane == 0) { *reinterpret_cast<__half *>(dst) = dh; }
            if (lane < 16) { reinterpret_cast<uint8_t *>(dst + 2)[lane] = static_cast<uint8_t>(q0 | (q1 << 4)); }
        }
    }
}

Problem problem_of(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    static std::once_flag registered;
    std::call_once(registered, [] { argus_register_external_stats(get_gpu_layer_stats, reset_gpu_stats); });
    return {static_cast<const char *>(q->data), q->nb[1], q->nb[2],
            static_cast<const char *>(k->data), k->nb[1], k->nb[2],
            static_cast<const char *>(v->data), v->nb[1], v->nb[2],
            static_cast<const char *>(mask->data), mask->nb[1], mask->type == GGML_TYPE_F16,
            static_cast<long long>(argus_cuda_external_extra(dst)),
            static_cast<int>(k->ne[2]), static_cast<int>(q->ne[2] * (q->ne[1] / k->ne[1])),
            static_cast<int>(q->ne[1] / k->ne[1]), static_cast<int>(k->ne[1]),
            argus_cuda_external_scale(dst), argus_parse_layer_il(k), static_cast<int>(k->type), static_cast<int>(v->type)};
}

template <int D>
void launch_partials(const Problem & p, float * partials, argus_gpu_stream_t stream) {
    const dim3 grid((p.cells + chunk_cells - 1) / chunk_cells, p.heads_kv, (p.rows + rows_per_block - 1) / rows_per_block);
    decode_partials<D><<<grid, rows_per_block * 32, 0, stream>>>(p, partials);
}
} // namespace

void argus_cuda_split_compute(ggml_tensor * dst, int device, void * raw_stream) {
    (void) device;
    const auto stream = static_cast<argus_gpu_stream_t>(raw_stream);
    if (argus_cuda_external_kind(dst) == argus_kind_tier_append) {
        // src[0] the mirror, src[1] the F32 rows, src[2] their I64 cell indices (on the device);
        // extra the host tensor, in pinned memory the device writes through its mapping.
        const ggml_tensor * mirror = dst->src[0], * rows = dst->src[1], * indices = dst->src[2];
        const auto * host = reinterpret_cast<const ggml_tensor *>(argus_cuda_external_extra(dst));
        const int width = static_cast<int>(mirror->ne[0]);
        const dim3 grid(static_cast<unsigned>(rows->ne[1]), static_cast<unsigned>((width + 255) / 256));
        tier_append<<<grid, 256, 0, stream>>>(static_cast<const char *>(rows->data), rows->nb[1],
            static_cast<const int64_t *>(indices->data), width, static_cast<char *>(host->data), host->nb[1],
            static_cast<int>(host->type), static_cast<char *>(mirror->data), mirror->type != GGML_TYPE_F16,
            static_cast<long long>(mirror->ne[1] - 1));
        check(argus_gpu_get_last_error());
        return;
    }
    if (argus_cuda_external_kind(dst) == argus_kind_merge_partials) {
        // src[0] = cpu_partial (copied H2D), src[1] = gpu_partial (VRAM), src[2] = optional sinks.
        const ggml_tensor * cpu_part = dst->src[0];
        const ggml_tensor * gpu_part = dst->src[1];
        const float * sinks = dst->src[2] ? static_cast<const float *>(dst->src[2]->data) : nullptr;
        const int dv = static_cast<int>(dst->ne[0]);
        const int n_head = static_cast<int>(dst->ne[1]);
        const int n_tokens = static_cast<int>(dst->ne[2]);
        const int rows_total = n_head * n_tokens;
        const int group = static_cast<int>(argus_cuda_external_extra(dst));
        const int rows_per_head = group > 0 ? rows_total / (n_head / group) : rows_total;
        const bool do_prof = profile_kernels_enabled();
        argus_gpu_event_t ev0 = nullptr, ev1 = nullptr;
        if (do_prof) {
            argus_gpu_event_create(&ev0);
            argus_gpu_event_create(&ev1);
            argus_gpu_event_record(ev0, stream);
        }
        merge_two_partials<<<static_cast<unsigned>(rows_total), 256, 0, stream>>>(
            static_cast<const float *>(gpu_part->data), static_cast<const float *>(cpu_part->data),
            sinks, static_cast<float *>(dst->data), rows_total, dv, group, n_head, rows_per_head);
        check(argus_gpu_get_last_error());
        if (do_prof) {
            argus_gpu_event_record(ev1, stream);
            argus_gpu_event_sync(ev1);
            float ms = 0.0f;
            argus_gpu_event_elapsed_ms(&ms, ev0, ev1);
            argus_gpu_event_destroy(ev0);
            argus_gpu_event_destroy(ev1);
            const int il = (gpu_part->src[0] && gpu_part->src[0]->src[1]) ? argus_parse_layer_il(gpu_part->src[0]->src[1]) : 0;
            if (il >= 0 && il < ARGUS_MAX_TRACKED_LAYERS) {
                gpu_kernel_ns[il].fetch_add(static_cast<uint64_t>(ms * 1e6f), std::memory_order_relaxed);
            }
        }
        return;
    }
    if (argus_cuda_external_kind(dst) == argus_kind_partials_reduce) {
        // extra holds the query group of a final (normalized) result, 0 for a partial.
        const ggml_tensor * partials = dst->src[0];
        const float * sinks = (argus_cuda_external_extra(dst) && dst->src[1])
            ? static_cast<const float *>(dst->src[1]->data)
            : nullptr;
        const int group = static_cast<int>(argus_cuda_external_extra(dst));
        const int rows_total = static_cast<int>(partials->ne[1]), dv = static_cast<int>(partials->ne[0] - 2);
        const int n_head = group ? static_cast<int>(dst->ne[1]) : 0;
        const int rows_per_head = group ? rows_total / (n_head / group) : 0;
        const bool do_prof = profile_kernels_enabled();
        argus_gpu_event_t ev0 = nullptr, ev1 = nullptr;
        if (do_prof) {
            argus_gpu_event_create(&ev0);
            argus_gpu_event_create(&ev1);
            argus_gpu_event_record(ev0, stream);
        }
        reduce_partials<<<static_cast<unsigned>(rows_total), 256, 0, stream>>>(
            static_cast<const float *>(partials->data), sinks, static_cast<float *>(dst->data),
            static_cast<int>(partials->ne[2]), rows_total, dv, group, n_head, rows_per_head);
        check(argus_gpu_get_last_error());
        if (do_prof) {
            argus_gpu_event_record(ev1, stream);
            argus_gpu_event_sync(ev1);
            float ms = 0.0f;
            argus_gpu_event_elapsed_ms(&ms, ev0, ev1);
            argus_gpu_event_destroy(ev0);
            argus_gpu_event_destroy(ev1);
            const int il = partials->src[1] ? argus_parse_layer_il(partials->src[1]) : 0;
            if (il >= 0 && il < ARGUS_MAX_TRACKED_LAYERS) {
                gpu_kernel_ns[il].fetch_add(static_cast<uint64_t>(ms * 1e6f), std::memory_order_relaxed);
            }
        }
        return;
    }
    const Problem p = problem_of(dst);
    auto * partials = static_cast<float *>(dst->data);
    const bool do_prof = profile_kernels_enabled();
    argus_gpu_event_t ev0 = nullptr, ev1 = nullptr;
    if (do_prof) {
        argus_gpu_event_create(&ev0);
        argus_gpu_event_create(&ev1);
        argus_gpu_event_record(ev0, stream);
    }
    switch (dst->src[1]->ne[0]) {
        case 64: launch_partials<64>(p, partials, stream); break;
        case 128: launch_partials<128>(p, partials, stream); break;
        case 256: launch_partials<256>(p, partials, stream); break;
        case 512: launch_partials<512>(p, partials, stream); break;
        default: throw std::runtime_error("ARGUS split attention: unsupported head dimension");
    }
    check(argus_gpu_get_last_error());
    if (do_prof) {
        argus_gpu_event_record(ev1, stream);
        argus_gpu_event_sync(ev1);
        float ms = 0.0f;
        argus_gpu_event_elapsed_ms(&ms, ev0, ev1);
        argus_gpu_event_destroy(ev0);
        argus_gpu_event_destroy(ev1);
        if (p.layer_il >= 0 && p.layer_il < ARGUS_MAX_TRACKED_LAYERS) {
            gpu_kernel_ns[p.layer_il].fetch_add(static_cast<uint64_t>(ms * 1e6f), std::memory_order_relaxed);
        }
    }
}

namespace {
ggml_tensor * decode_graph(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask,
                           int64_t mask_cell0, float scale, bool final, ggml_tensor * sinks = nullptr) {
    const int64_t d = k->ne[0];
    // F16 rows take 16-byte loads; Q8_0 / Q4_0 rows are read in 1- and 2-byte units.
    const auto kv_ok = [](const ggml_tensor * t) {
        if (t->type == GGML_TYPE_F16) {
            return t->nb[0] == sizeof(ggml_fp16_t) && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0;
        }
        return (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0) && t->nb[0] == ggml_type_size(t->type) &&
               t->nb[1] % 2 == 0 && t->nb[2] % 2 == 0;
    };
    const bool supported =
        (d == 64 || d == 128 || d == 256 || d == 512) && v->ne[0] == d && q->ne[0] == d &&
        q->type == GGML_TYPE_F32 && kv_ok(k) && kv_ok(v) && q->nb[0] == sizeof(float) &&
        q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 && k->ne[1] == v->ne[1] && k->ne[2] == v->ne[2] &&
        k->ne[2] > 0 && q->ne[1] % k->ne[1] == 0 &&
        (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32) && mask->ne[1] >= q->ne[2] &&
        mask_cell0 >= 0 && mask->ne[0] >= mask_cell0 + k->ne[2] && mask->ne[2] == 1 && mask->ne[3] == 1 &&
        (!sinks || (sinks->type == GGML_TYPE_F32 && sinks->ne[0] == q->ne[1] && ggml_is_contiguous(sinks)));
    if (!supported) { return nullptr; }
    const int64_t rows_total = q->ne[1] * q->ne[2], group = q->ne[1] / k->ne[1];
    const int64_t chunks = (k->ne[2] + chunk_cells - 1) / chunk_cells;
    ggml_tensor * inputs[] = {q, k, v, mask};
    ggml_tensor * partials = argus_cuda_external_op(ctx, d + 2, rows_total, chunks, inputs, 4,
                                                    argus_kind_decode_partials, scale, mask_cell0);
    ggml_tensor * reduce_inputs[] = {partials, sinks};
    if (final) {
        return argus_cuda_external_op(ctx, d, q->ne[1], q->ne[2], reduce_inputs, sinks ? 2 : 1,
                                      argus_kind_partials_reduce, 0.0f, group);
    }
    return argus_cuda_external_op(ctx, d + 2, rows_total, 1, reduce_inputs, 1, argus_kind_partials_reduce, 0.0f, 0);
}
} // namespace

ggml_tensor * argus_ggml_cuda_decode_partials(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                              ggml_tensor * mask, int64_t mask_cell0, float scale) {
    return decode_graph(ctx, q, k, v, mask, mask_cell0, scale, false, nullptr);
}

ggml_tensor * argus_ggml_cuda_decode_attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                               ggml_tensor * mask, float scale, ggml_tensor * sinks) {
    return decode_graph(ctx, q, k, v, mask, 0, scale, true, sinks);
}

ggml_tensor * argus_ggml_cuda_merge_partials(ggml_context * ctx, ggml_tensor * cpu_partial, ggml_tensor * gpu_partial,
                                             ggml_tensor * q, ggml_tensor * k, ggml_tensor * sinks) {
    if (!ctx || !cpu_partial || !gpu_partial || !q || !k) { return nullptr; }
    const int64_t dv = gpu_partial->ne[0] - 2;
    const int64_t rows_total = q->ne[1] * q->ne[2];
    if ((dv != 64 && dv != 128 && dv != 256 && dv != 512) ||
        cpu_partial->type != GGML_TYPE_F32 || gpu_partial->type != GGML_TYPE_F32 ||
        cpu_partial->ne[0] != dv + 2 || cpu_partial->ne[1] != rows_total || cpu_partial->ne[2] != 1 ||
        gpu_partial->ne[1] != rows_total || gpu_partial->ne[2] != 1 ||
        k->ne[1] <= 0 || q->ne[1] % k->ne[1] != 0 ||
        (sinks && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != q->ne[1] || !ggml_is_contiguous(sinks)))) {
        return nullptr;
    }
    const int64_t group = q->ne[1] / k->ne[1];
    // Order src[0]=cpu_partial, src[1]=gpu_partial so graph DFS places CPU K1 before GPU partials,
    // allowing ggml_backend_sched hetero_overlap to launch GPU partials concurrently with CPU K1.
    ggml_tensor * inputs[] = {cpu_partial, gpu_partial, sinks};
    ggml_tensor * merged = argus_cuda_external_op(ctx, dv, q->ne[1], q->ne[2], inputs, sinks ? 3 : 2,
                                                  argus_kind_merge_partials, 0.0f, group);
    ggml_set_name(merged, "argus_hea_merge");
    return merged;
}

ggml_tensor * argus_ggml_cuda_tier_append(ggml_context * ctx, ggml_tensor * mirror, ggml_tensor * rows,
                                          ggml_tensor * indices, const ggml_tensor * host) {
    const bool valid_host = host->type == GGML_TYPE_F16 ||
                            ((host->type == GGML_TYPE_Q8_0 || host->type == GGML_TYPE_Q4_0) && host->ne[0] % 32 == 0);
    if ((mirror->type != GGML_TYPE_F16 && mirror->type != host->type) || !valid_host || rows->type != GGML_TYPE_F32 ||
        indices->type != GGML_TYPE_I64 || rows->ne[0] != mirror->ne[0] || host->ne[0] != mirror->ne[0] ||
        rows->nb[0] != sizeof(float) || !ggml_is_contiguous(indices) || indices->ne[0] != rows->ne[1] ||
        rows->ne[2] != 1 || rows->ne[3] != 1 || host->nb[1] != ggml_row_size(host->type, host->ne[0])) {
        return nullptr;
    }
    ggml_tensor * args[] = {rows, indices};
    return argus_cuda_external_inplace(ctx, mirror, args, 2, argus_kind_tier_append, 0.0f,
                                       static_cast<int64_t>(reinterpret_cast<intptr_t>(host)));
}

namespace {
__global__ void dequant_mirror_kernel(const char * host, size_t host_row_bytes, int host_type, int width,
                                      __half * mirror) {
    const int c = blockIdx.x, e = blockIdx.y * blockDim.x + threadIdx.x;
    if (e >= width) { return; }
    const int blk = e / 32, lane = e % 32;
    const char * src = host + static_cast<size_t>(c) * host_row_bytes;
    float val = 0.0f;
    if (host_type == GGML_TYPE_Q8_0) {
        const char * b = src + blk * 34;
        const float d = __half2float(*reinterpret_cast<const __half *>(b));
        val = d * static_cast<float>(reinterpret_cast<const int8_t *>(b + 2)[lane]);
    } else if (host_type == GGML_TYPE_Q4_0) {
        const char * b = src + blk * 18;
        const float d = __half2float(*reinterpret_cast<const __half *>(b));
        const uint8_t byte = reinterpret_cast<const uint8_t *>(b + 2)[lane % 16];
        const int q = (lane < 16 ? (byte & 0x0F) : (byte >> 4)) - 8;
        val = d * static_cast<float>(q);
    }
    mirror[static_cast<size_t>(c) * width + e] = __float2half_rn(val);
}
} // namespace

bool argus_cuda_sync_mirror_from_host(const ggml_tensor * host, ggml_tensor * device, int64_t cells) {
    if (cells <= 0 || !host || !device || device->type != GGML_TYPE_F16 || host->ne[0] % 32 != 0 ||
        (host->type != GGML_TYPE_Q8_0 && host->type != GGML_TYPE_Q4_0)) {
        return false;
    }
    argus_gpu_pointer_attributes_t attr{};
    if (argus_gpu_pointer_get_attributes(&attr, host->data) != argus_gpu_success || !attr.devicePointer) {
        argus_gpu_get_last_error();
        return false;
    }
    const int width = static_cast<int>(host->ne[0]);
    const dim3 grid(static_cast<unsigned>(cells), static_cast<unsigned>((width + 255) / 256));
    dequant_mirror_kernel<<<grid, 256>>>(static_cast<const char *>(attr.devicePointer), host->nb[1],
                                         static_cast<int>(host->type), width, static_cast<__half *>(device->data));
    check(argus_gpu_device_sync());
    return true;
}
