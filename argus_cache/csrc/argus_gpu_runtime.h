// Minimal CUDA / ROCm-HIP runtime & Wave32/Wave64 compatibility layer for libargus GPU kernels.
// On NVIDIA CUDA, every warp helper compiles directly to the original Wave32 intrinsic (zero change).
// On AMD HIP (RDNA Wave32 & CDNA/MI300X Wave64), warp helpers enforce 32-lane subgroup semantics.
#pragma once

#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(GGML_USE_HIP) || defined(ARGUS_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#ifndef ARGUS_GPU_HIP
#define ARGUS_GPU_HIP 1
#endif

// Runtime types & constants missing from upstream ggml-cuda/vendors/hip.h
using argus_gpu_error_t                = hipError_t;
using argus_gpu_stream_t               = hipStream_t;
using argus_gpu_event_t                = hipEvent_t;
using argus_gpu_capture_status_t       = hipStreamCaptureStatus;
using argus_gpu_pointer_attributes_t   = hipPointerAttribute_t;

constexpr argus_gpu_error_t          argus_gpu_success               = hipSuccess;
constexpr unsigned int               argus_gpu_stream_non_blocking   = hipStreamNonBlocking;
constexpr unsigned int               argus_gpu_event_disable_timing  = hipEventDisableTiming;
constexpr unsigned int               argus_gpu_host_alloc_default    = hipHostMallocDefault;
constexpr hipMemcpyKind              argus_gpu_memcpy_h2d            = hipMemcpyHostToDevice;
constexpr argus_gpu_capture_status_t argus_gpu_capture_none          = hipStreamCaptureStatusNone;

inline const char * argus_gpu_get_error_string(argus_gpu_error_t err) { return hipGetErrorString(err); }
inline argus_gpu_error_t argus_gpu_get_last_error() { return hipGetLastError(); }
inline argus_gpu_error_t argus_gpu_get_device(int * dev) { return hipGetDevice(dev); }
inline argus_gpu_error_t argus_gpu_set_device(int dev) { return hipSetDevice(dev); }
inline argus_gpu_error_t argus_gpu_device_sync() { return hipDeviceSynchronize(); }
inline argus_gpu_error_t argus_gpu_device_stream_priority_range(int * least, int * greatest) {
    return hipDeviceGetStreamPriorityRange(least, greatest);
}
inline argus_gpu_error_t argus_gpu_stream_create_priority(argus_gpu_stream_t * s, unsigned int flags, int prio) {
    return hipStreamCreateWithPriority(s, flags, prio);
}
inline argus_gpu_error_t argus_gpu_stream_create_flags(argus_gpu_stream_t * s, unsigned int flags) {
    return hipStreamCreateWithFlags(s, flags);
}
inline argus_gpu_error_t argus_gpu_stream_destroy(argus_gpu_stream_t s) { return hipStreamDestroy(s); }
inline argus_gpu_error_t argus_gpu_stream_sync(argus_gpu_stream_t s) { return hipStreamSynchronize(s); }
inline argus_gpu_error_t argus_gpu_stream_wait_event(argus_gpu_stream_t s, argus_gpu_event_t ev, unsigned int flags) {
    return hipStreamWaitEvent(s, ev, flags);
}
inline argus_gpu_error_t argus_gpu_stream_is_capturing(argus_gpu_stream_t s, argus_gpu_capture_status_t * st) {
    return hipStreamIsCapturing(s, st);
}
inline argus_gpu_error_t argus_gpu_event_create(argus_gpu_event_t * ev) { return hipEventCreate(ev); }
inline argus_gpu_error_t argus_gpu_event_create_flags(argus_gpu_event_t * ev, unsigned int flags) {
    return hipEventCreateWithFlags(ev, flags);
}
inline argus_gpu_error_t argus_gpu_event_destroy(argus_gpu_event_t ev) { return hipEventDestroy(ev); }
inline argus_gpu_error_t argus_gpu_event_record(argus_gpu_event_t ev, argus_gpu_stream_t s) {
    return hipEventRecord(ev, s);
}
inline argus_gpu_error_t argus_gpu_event_sync(argus_gpu_event_t ev) { return hipEventSynchronize(ev); }
inline argus_gpu_error_t argus_gpu_event_elapsed_ms(float * ms, argus_gpu_event_t a, argus_gpu_event_t b) {
    return hipEventElapsedTime(ms, a, b);
}
inline argus_gpu_error_t argus_gpu_host_alloc(void ** ptr, size_t size, unsigned int flags) {
    return hipHostMalloc(ptr, size, flags);
}
inline argus_gpu_error_t argus_gpu_free_host(void * ptr) { return hipHostFree(ptr); }
inline argus_gpu_error_t argus_gpu_memcpy_async_h2d(void * dst, const void * src, size_t n, argus_gpu_stream_t s) {
    return hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, s);
}
inline argus_gpu_error_t argus_gpu_pointer_get_attributes(argus_gpu_pointer_attributes_t * attr, const void * ptr) {
    return hipPointerGetAttributes(attr, ptr);
}

#if defined(__HIPCC__)
__device__ __forceinline__ float argus_shfl_xor_32(float val, int offset) {
    return __shfl_xor(val, offset, 32);
}
__device__ __forceinline__ float argus_shfl_down_32(float val, int delta) {
    return __shfl_down(val, delta, 32);
}
__device__ __forceinline__ uint32_t argus_ballot_32(bool pred) {
    const uint64_t m = static_cast<uint64_t>(__ballot(pred));
    if (warpSize == 64) {
        return static_cast<uint32_t>((threadIdx.x & 32) ? (m >> 32) : (m & 0xffffffffu));
    }
    return static_cast<uint32_t>(m & 0xffffffffu);
}
__device__ __forceinline__ int argus_ffs_u32(uint32_t mask) {
    return __ffs(static_cast<int>(mask));
}
#endif

#else // NVIDIA CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

using argus_gpu_error_t                = cudaError_t;
using argus_gpu_stream_t               = cudaStream_t;
using argus_gpu_event_t                = cudaEvent_t;
using argus_gpu_capture_status_t       = cudaStreamCaptureStatus;
using argus_gpu_pointer_attributes_t   = cudaPointerAttributes;

constexpr argus_gpu_error_t          argus_gpu_success               = cudaSuccess;
constexpr unsigned int               argus_gpu_stream_non_blocking   = cudaStreamNonBlocking;
constexpr unsigned int               argus_gpu_event_disable_timing  = cudaEventDisableTiming;
constexpr unsigned int               argus_gpu_host_alloc_default    = cudaHostAllocDefault;
constexpr cudaMemcpyKind             argus_gpu_memcpy_h2d            = cudaMemcpyHostToDevice;
constexpr argus_gpu_capture_status_t argus_gpu_capture_none          = cudaStreamCaptureStatusNone;

inline const char * argus_gpu_get_error_string(argus_gpu_error_t err) { return cudaGetErrorString(err); }
inline argus_gpu_error_t argus_gpu_get_last_error() { return cudaGetLastError(); }
inline argus_gpu_error_t argus_gpu_get_device(int * dev) { return cudaGetDevice(dev); }
inline argus_gpu_error_t argus_gpu_set_device(int dev) { return cudaSetDevice(dev); }
inline argus_gpu_error_t argus_gpu_device_sync() { return cudaDeviceSynchronize(); }
inline argus_gpu_error_t argus_gpu_device_stream_priority_range(int * least, int * greatest) {
    return cudaDeviceGetStreamPriorityRange(least, greatest);
}
inline argus_gpu_error_t argus_gpu_stream_create_priority(argus_gpu_stream_t * s, unsigned int flags, int prio) {
    return cudaStreamCreateWithPriority(s, flags, prio);
}
inline argus_gpu_error_t argus_gpu_stream_create_flags(argus_gpu_stream_t * s, unsigned int flags) {
    return cudaStreamCreateWithFlags(s, flags);
}
inline argus_gpu_error_t argus_gpu_stream_destroy(argus_gpu_stream_t s) { return cudaStreamDestroy(s); }
inline argus_gpu_error_t argus_gpu_stream_sync(argus_gpu_stream_t s) { return cudaStreamSynchronize(s); }
inline argus_gpu_error_t argus_gpu_stream_wait_event(argus_gpu_stream_t s, argus_gpu_event_t ev, unsigned int flags) {
    return cudaStreamWaitEvent(s, ev, flags);
}
inline argus_gpu_error_t argus_gpu_stream_is_capturing(argus_gpu_stream_t s, argus_gpu_capture_status_t * st) {
    return cudaStreamIsCapturing(s, st);
}
inline argus_gpu_error_t argus_gpu_event_create(argus_gpu_event_t * ev) { return cudaEventCreate(ev); }
inline argus_gpu_error_t argus_gpu_event_create_flags(argus_gpu_event_t * ev, unsigned int flags) {
    return cudaEventCreateWithFlags(ev, flags);
}
inline argus_gpu_error_t argus_gpu_event_destroy(argus_gpu_event_t ev) { return cudaEventDestroy(ev); }
inline argus_gpu_error_t argus_gpu_event_record(argus_gpu_event_t ev, argus_gpu_stream_t s) {
    return cudaEventRecord(ev, s);
}
inline argus_gpu_error_t argus_gpu_event_sync(argus_gpu_event_t ev) { return cudaEventSynchronize(ev); }
inline argus_gpu_error_t argus_gpu_event_elapsed_ms(float * ms, argus_gpu_event_t a, argus_gpu_event_t b) {
    return cudaEventElapsedTime(ms, a, b);
}
inline argus_gpu_error_t argus_gpu_host_alloc(void ** ptr, size_t size, unsigned int flags) {
    return cudaHostAlloc(ptr, size, flags);
}
inline argus_gpu_error_t argus_gpu_free_host(void * ptr) { return cudaFreeHost(ptr); }
inline argus_gpu_error_t argus_gpu_memcpy_async_h2d(void * dst, const void * src, size_t n, argus_gpu_stream_t s) {
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
}
inline argus_gpu_error_t argus_gpu_pointer_get_attributes(argus_gpu_pointer_attributes_t * attr, const void * ptr) {
    return cudaPointerGetAttributes(attr, ptr);
}

#if defined(__CUDACC__)
__device__ __forceinline__ float argus_shfl_xor_32(float val, int offset) {
    return __shfl_xor_sync(0xffffffffu, val, offset);
}
__device__ __forceinline__ float argus_shfl_down_32(float val, int delta) {
    return __shfl_down_sync(0xffffffffu, val, delta);
}
__device__ __forceinline__ uint32_t argus_ballot_32(bool pred) {
    return __ballot_sync(0xffffffffu, pred);
}
__device__ __forceinline__ int argus_ffs_u32(uint32_t mask) {
    return __ffs(mask);
}
#endif

#endif
