// P3: layer-major prefill for models whose experts stay in host memory (--cpu-moe).
//
// llama.cpp prefills a prompt one batch at a time through every layer, and for each batch
// copies every expert the batch routes to across PCIe (15.6 GB per 2048 tokens for
// Qwen3.6). Layer-major prefill runs every batch of a llama_decode call through one layer
// before the next, so each layer's experts cross once per call: ARGUS keeps that layer's
// expert tensors in a device cache, and graphs use the cached copies in place of the host
// tensors. Activations between layers wait in host memory.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct ArgusConfig;
struct ArgusP3Context;

// Context-owned P3 staging state: isolates per-context slot buffers, active slot bindings,
// and config snapshot while sharing device-level pinned DMA pools across contexts on the same GPU.
std::shared_ptr<ArgusP3Context> argus_p3_context_create(const ArgusConfig * cfg = nullptr);

struct ArgusP3ContextScope {
    ArgusP3Context * prev;
    explicit ArgusP3ContextScope(ArgusP3Context * ctx);
    ~ArgusP3ContextScope();
    ArgusP3ContextScope(const ArgusP3ContextScope &) = delete;
    ArgusP3ContextScope & operator=(const ArgusP3ContextScope &) = delete;
};

// Diagnostics for testing shared device-level DMA pool reuse (non-duplicated pinned bounce rings).
size_t argus_p3_dma_pool_device_count();

using ArgusNamedTensors = std::vector<std::pair<std::string, ggml_tensor *>>;

struct ArgusMoeLayerResidency {
    size_t total_bytes = 0;
    size_t resident_bytes = 0;
    size_t total_pages = 0;
    size_t resident_pages = 0;
};

// ARGUS_PREFILL=layers.
bool argus_layer_prefill_requested();
bool argus_p3_coalesce_enabled();
bool argus_moe_uses_cpu_repack();

// Decide whether a prompt batch of `n_tokens_all` should engage P3 GPU layer-major prefill,
// performing live pre-execution VRAM/RAM/cgroup/PSI admission revalidation BEFORE state mutation.
bool argus_p3_should_engage(uint32_t n_tokens_all, uint32_t n_ubatch,
                            int32_t k_active = 0, int32_t k_default = 0,
                            size_t hidden_staging_bytes = 0, size_t ple_active_bytes = 0);

// Returns true if the most recent pre-execution admission check on this context rejected BOTH
// P3 and batch-major fallback (exhausted VRAM/RAM/cgroup budget); caller must abort before state mutation.
bool argus_p3_last_admission_rejected(std::string * reason_out = nullptr);
uint64_t argus_p3_engaged_calls();

// Record each layer's host-resident MoE expert tensors and apply the configured madvise policy
// (POSIX_MADV_RANDOM under ARGUS_MADV_RANDOM, otherwise ARGUS_MMAP_POLICY).
// For looped MoE models (e.g. inkling2_loop), pass loop bounds so hot loop-core layers pin first.
void argus_moe_init_host_experts(const ArgusNamedTensors & model_tensors, int n_layer,
                                 int loop_start = -1, int loop_end = -1, int loop_count = 1);

// Query OS page-cache residency (via mincore) of one layer's host MoE expert tensors.
ArgusMoeLayerResidency argus_moe_layer_residency(int il);

// Host-resident expert tensors ("blk.<layer>.*_exps*") of one layer; empty if none.
std::vector<ggml_tensor *> argus_layer_experts(const ArgusNamedTensors & model_tensors, int layer);

// Bytes the device cache needs: the largest layer's host-resident experts.
size_t argus_expert_cache_bytes(const ArgusNamedTensors & model_tensors, int n_layer, ggml_backend_dev_t dev);

// Sets up the cache once the KV mirrors are allocated: it borrows their arena when that is
// large enough (VRAM shared by phase: experts during prefill, mirrors during decode; the
// caller detaches the mirrors for a prefill), and allocates its own device memory otherwise.
// False when the model keeps no experts on the host or neither fits: prefill stays batch-major.
bool argus_expert_cache_reserve(const ArgusNamedTensors & model_tensors, int n_layer, ggml_backend_dev_t dev);
bool argus_expert_cache_ready();

// Elastic host-RAM controller: expands active MoE layers into unused RAM when MemAvailable grows,
// and immediately sheds upper MoE layers (MADV_DONTNEED + POSIX_FADV_DONTNEED) when desktop/IDE needs RAM.
void argus_dynamic_ram_rebalance(bool force = false);

struct ArgusDecodeScope {
    explicit ArgusDecodeScope(uint32_t n_tokens);
    ~ArgusDecodeScope();
    ArgusDecodeScope(const ArgusDecodeScope &) = delete;
    ArgusDecodeScope & operator=(const ArgusDecodeScope &) = delete;
};

// Prepare overflow headroom and prefetch the first cold MoE layers at the start of a P3 pass.
void argus_expert_cache_prepare_p3();

// Asynchronously prefetch `experts` into OS page cache ahead of GPU execution.
void argus_expert_cache_prefetch(const std::vector<ggml_tensor *> & experts);

// Copies `experts` into the cache; graphs built afterwards use the copies. Replaces the
// previous layer's. When `layer_idx` >= dynamic RAM window, releases clean overflow pages after copy.
void argus_expert_cache_load(const std::vector<ggml_tensor *> & experts, int layer_idx = -1);
// Double-buffered async P3 lifecycle: begin_p3 leases slot 1 on-demand when VRAM allows and
// returns 2 (double-buffered) or 1 (single-buffered fallback). unload() always frees slot 1.
int  argus_expert_cache_begin_p3(ggml_backend_t compute_backend);
void argus_expert_cache_prefetch_async(const std::vector<ggml_tensor *> & experts, int layer_idx, int slot);
void argus_expert_cache_activate_slot(int slot, ggml_backend_t compute_backend);
void argus_expert_cache_mark_slot_done(int slot, ggml_backend_t compute_backend);
// Cooperatively pause/resume background DMA submission during brief compute-side H2D input copies
// so single-copy-engine consumer GPUs do not starve ubatch input transfers behind 400+ MiB DMA.
void argus_expert_cache_dma_pause(bool pause);
// Graphs use the host tensors again.
void argus_expert_cache_unload();
// Explicit lifecycle teardown: free all P3 device buffers and DMA engine while CUDA is still alive.
void argus_expert_cache_shutdown();

// Bind/unbind lightweight dummy device-resident expert tensors during sched_reserve() so
// ggml_backend_sched reserves P3 1-layer prefill graphs without allocating 150 MiB of dead
// host-to-device MoE weight copies in the CUDA compute buffer.
void argus_expert_cache_bind_dummy(const ArgusNamedTensors & model_tensors, int n_layer, ggml_backend_dev_t dev);
void argus_expert_cache_unbind_dummy();

// Graph build: the cached copy of `tensor`, or `tensor` itself when it is not cached.
ggml_tensor * argus_expert_tensor(ggml_tensor * tensor);
