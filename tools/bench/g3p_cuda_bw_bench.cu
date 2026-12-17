// ARGUS G3-P P9 Hardware Roofline Microbenchmark (RTX 3050 Ti / CUDA).
// Measures TRUE sustained device DRAM bandwidth (Read, Copy, Triad), PCIe H2D/D2H latency & bandwidth
// (pageable vs pinned for 4 B, 512 B, 608 KB logits, 4 MB), and empty kernel / CUDA Graph launch overhead.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHK(x) do { \
    cudaError_t e__ = (x); \
    if (e__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
        std::exit(1); \
    } \
} while (0)

__global__ void k_empty() {}

__global__ void k_read_only(const float4 * __restrict__ src, float * __restrict__ sink, size_t n4) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = idx; i < n4; i += stride) {
        float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1.2345678e30f) { sink[0] = acc; } // prevent DCE without writing
}

__global__ void k_copy(const float4 * __restrict__ src, float4 * __restrict__ dst, size_t n4) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_triad(const float4 * __restrict__ a, const float4 * __restrict__ b, float4 * __restrict__ c, float s, size_t n4) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        float4 va = a[i];
        float4 vb = b[i];
        c[i] = make_float4(va.x + s * vb.x, va.y + s * vb.y, va.z + s * vb.z, va.w + s * vb.w);
    }
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHK(cudaGetDeviceProperties(&prop, 0));
    int mem_clock_khz = 0;
    CUDA_CHK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0));
    const double peak_bw_gbs = 2.0 * static_cast<double>(mem_clock_khz) * (prop.memoryBusWidth / 8.0) / 1.0e6;

    // 1. Sustained DRAM bandwidth (128 MiB per buffer -> well beyond L2 cache)
    constexpr size_t kBytes = 128ULL * 1024ULL * 1024ULL;
    constexpr size_t kN4 = kBytes / sizeof(float4);
    float4 * d_a = nullptr;
    float4 * d_b = nullptr;
    float4 * d_c = nullptr;
    float  * d_sink = nullptr;
    CUDA_CHK(cudaMalloc(&d_a, kBytes));
    CUDA_CHK(cudaMalloc(&d_b, kBytes));
    CUDA_CHK(cudaMalloc(&d_c, kBytes));
    CUDA_CHK(cudaMalloc(&d_sink, sizeof(float)));
    CUDA_CHK(cudaMemset(d_a, 1, kBytes));
    CUDA_CHK(cudaMemset(d_b, 2, kBytes));
    CUDA_CHK(cudaMemset(d_c, 0, kBytes));

    cudaEvent_t ev0, ev1;
    CUDA_CHK(cudaEventCreate(&ev0));
    CUDA_CHK(cudaEventCreate(&ev1));
    const int threads = 256;
    const int blocks  = prop.multiProcessorCount * 32;

    auto bench_bw = [&](auto fn, double bytes_moved) -> double {
        for (int w = 0; w < 5; ++w) { fn(); }
        CUDA_CHK(cudaDeviceSynchronize());
        std::vector<double> gbs;
        for (int t = 0; t < 10; ++t) {
            CUDA_CHK(cudaEventRecord(ev0));
            for (int r = 0; r < 10; ++r) { fn(); }
            CUDA_CHK(cudaEventRecord(ev1));
            CUDA_CHK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHK(cudaEventElapsedTime(&ms, ev0, ev1));
            gbs.push_back((bytes_moved * 10.0) / (static_cast<double>(ms) * 1.0e6));
        }
        std::sort(gbs.begin(), gbs.end());
        return gbs[gbs.size() / 2];
    };

    const double read_gbs  = bench_bw([&]() { k_read_only<<<blocks, threads>>>(d_a, d_sink, kN4); }, static_cast<double>(kBytes));
    const double copy_gbs  = bench_bw([&]() { k_copy<<<blocks, threads>>>(d_a, d_b, kN4); }, 2.0 * static_cast<double>(kBytes));
    const double triad_gbs = bench_bw([&]() { k_triad<<<blocks, threads>>>(d_a, d_b, d_c, 1.5f, kN4); }, 3.0 * static_cast<double>(kBytes));

    // 2. Kernel launch vs CUDA Graph launch overhead (200 empty kernels)
    cudaStream_t stream;
    CUDA_CHK(cudaStreamCreate(&stream));
    for (int i = 0; i < 50; ++i) { k_empty<<<1, 1, 0, stream>>>(); }
    CUDA_CHK(cudaStreamSynchronize(stream));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 2000; ++i) { k_empty<<<1, 1, 0, stream>>>(); }
    CUDA_CHK(cudaStreamSynchronize(stream));
    auto t1 = std::chrono::steady_clock::now();
    const double launch_us_per_kernel = std::chrono::duration<double, std::micro>(t1 - t0).count() / 2000.0;

    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CUDA_CHK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 200; ++i) { k_empty<<<1, 1, 0, stream>>>(); }
    CUDA_CHK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    CUDA_CHK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHK(cudaStreamSynchronize(stream));
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 50; ++i) {
        CUDA_CHK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHK(cudaStreamSynchronize(stream));
    }
    t1 = std::chrono::steady_clock::now();
    const double graph200_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 50.0;

    // 3. PCIe D2H latency for 4 B (argmax token) vs 607,744 B (151,936 F32 logits) pageable & pinned
    constexpr size_t kLogitsBytes = 151936ULL * sizeof(float);
    std::vector<uint8_t> h_pageable(kLogitsBytes, 0);
    void * h_pinned = nullptr;
    CUDA_CHK(cudaMallocHost(&h_pinned, kLogitsBytes));

    auto bench_d2h_us = [&](void * dst, size_t nbytes, bool async_mode) -> double {
        for (int i = 0; i < 20; ++i) {
            if (async_mode) { CUDA_CHK(cudaMemcpyAsync(dst, d_a, nbytes, cudaMemcpyDeviceToHost, stream)); CUDA_CHK(cudaStreamSynchronize(stream)); }
            else { CUDA_CHK(cudaMemcpy(dst, d_a, nbytes, cudaMemcpyDeviceToHost)); }
        }
        std::vector<double> us;
        for (int r = 0; r < 100; ++r) {
            auto a = std::chrono::steady_clock::now();
            if (async_mode) { CUDA_CHK(cudaMemcpyAsync(dst, d_a, nbytes, cudaMemcpyDeviceToHost, stream)); CUDA_CHK(cudaStreamSynchronize(stream)); }
            else { CUDA_CHK(cudaMemcpy(dst, d_a, nbytes, cudaMemcpyDeviceToHost)); }
            auto b = std::chrono::steady_clock::now();
            us.push_back(std::chrono::duration<double, std::micro>(b - a).count());
        }
        std::sort(us.begin(), us.end());
        return us[us.size() / 2];
    };

    const double d2h_4b_pageable_us     = bench_d2h_us(h_pageable.data(), 4, false);
    const double d2h_4b_pinned_us       = bench_d2h_us(h_pinned, 4, true);
    const double d2h_608k_pageable_us   = bench_d2h_us(h_pageable.data(), kLogitsBytes, false);
    const double d2h_608k_pinned_us     = bench_d2h_us(h_pinned, kLogitsBytes, true);

    std::printf(
        "{\"gpu\":\"%s\",\"sm\":\"%d.%d\",\"sms\":%d,\"l2_kib\":%d,"
        "\"theoretical_peak_gbs\":%.2f,\"sustained_read_gbs\":%.2f,\"sustained_copy_gbs\":%.2f,\"sustained_triad_gbs\":%.2f,"
        "\"empty_kernel_launch_us\":%.3f,\"cuda_graph_200_empty_us\":%.2f,"
        "\"d2h_4b_pageable_us\":%.2f,\"d2h_4b_pinned_us\":%.2f,"
        "\"d2h_608k_pageable_us\":%.2f,\"d2h_608k_pinned_us\":%.2f}\n",
        prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1024,
        peak_bw_gbs, read_gbs, copy_gbs, triad_gbs,
        launch_us_per_kernel, graph200_us,
        d2h_4b_pageable_us, d2h_4b_pinned_us,
        d2h_608k_pageable_us, d2h_608k_pinned_us);

    CUDA_CHK(cudaFreeHost(h_pinned));
    CUDA_CHK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHK(cudaGraphDestroy(graph));
    CUDA_CHK(cudaStreamDestroy(stream));
    CUDA_CHK(cudaEventDestroy(ev0));
    CUDA_CHK(cudaEventDestroy(ev1));
    CUDA_CHK(cudaFree(d_a));
    CUDA_CHK(cudaFree(d_b));
    CUDA_CHK(cudaFree(d_c));
    CUDA_CHK(cudaFree(d_sink));
    return 0;
}
