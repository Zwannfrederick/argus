#pragma once
// Private internal header shared exclusively by llama_ref_lifecycle.cpp and llama_ref_exec.cpp.
// Never installed or exposed to public consumers (include/zwaan_engine.h stays backend-free).

#include "zwaan_engine.h"

#include "argus_backend.h"
#include "argus_config.h"
#include "argus_telemetry.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

struct zwaan_engine {
    uint64_t             magic = 0x5A5741414E454E47ULL; // "ZWAANENG"
    bool                 quiet_logs = false;
    bool                 enable_timing = false;
    std::atomic<int32_t> active_models{0};
};

struct zwaan_model {
    uint64_t             magic = 0x5A5741414E4D4F44ULL; // "ZWAANMOD"
    zwaan_engine *       engine = nullptr;
    llama_model *        lmodel = nullptr;
    const llama_vocab *  vocab = nullptr;
    int32_t              vocab_size = 0;
    std::string          arch_name;
    std::string          pci_bus_id;
    std::atomic<int32_t> active_contexts{0};
};

struct zwaan_context {
    uint64_t                magic = 0x5A5741414E435458ULL; // "ZWAANCTX"
    zwaan_model *           model = nullptr;
    llama_context *         lctx = nullptr;
    llama_batch_ext *       reusable_batch = nullptr;
    ggml_backend_dev_t      primary_gpu = nullptr;
    bool                    enable_timing = false;
    bool                    invalidated_local = false;
    ArgusConfig             acfg{};
    std::string             pci_bus_id;

    // Cancellation & teardown-safe callback state
    std::atomic<bool>       cancel_flag{false};
    std::atomic<bool>       has_user_cb{false};
    std::mutex              abort_cb_mu;
    zwaan_abort_callback_fn abort_cb = nullptr;
    void *                  abort_ud = nullptr;

    // Borrowed logits generation counter + per-context counters
    uint64_t                generation = 0;
    uint64_t                eval_prefill_calls = 0;
    uint64_t                eval_decode_calls = 0;
    uint64_t                tokens_prefilled = 0;
    uint64_t                tokens_decoded = 0;
    uint64_t                last_eval_us = 0;
    uint64_t                last_logits_view_us = 0;
    uint64_t                last_cancel_us = 0;

    // Reusable scratch for stochastic/penalized sampling (unused on greedy argmax fast path)
    std::vector<std::pair<float, int32_t>> sample_scratch;
    std::mt19937            rng{42u};
    uint32_t                last_seed = 42u;
    bool                    rng_seeded = false;
};

namespace zwaan_ref {

constexpr uint64_t kMagicEngine  = 0x5A5741414E454E47ULL;
constexpr uint64_t kMagicModel   = 0x5A5741414E4D4F44ULL;
constexpr uint64_t kMagicContext = 0x5A5741414E435458ULL;

// Single thread-local error buffer shared across all private adapter translation units.
std::string & tls_error_storage();

// Thread-local mirror of the remote libllama PCI bus ID slot so nested scopes restore cleanly.
const char * & tls_remote_pci_storage();

struct RemoteConfigScope {
    const void * prev = nullptr;
    explicit RemoteConfigScope(const ArgusConfig * cfg) : prev(llama_argus_swap_thread_config(cfg)) {}
    ~RemoteConfigScope() { llama_argus_swap_thread_config(prev); }
    RemoteConfigScope(const RemoteConfigScope &) = delete;
    RemoteConfigScope & operator=(const RemoteConfigScope &) = delete;
};

struct RemoteDeviceScope {
    const char * prev = nullptr;
    explicit RemoteDeviceScope(const char * pci) : prev(tls_remote_pci_storage()) {
        const char * next = (pci && *pci) ? pci : nullptr;
        tls_remote_pci_storage() = next;
        llama_argus_set_thread_pci_bus_id(next);
    }
    ~RemoteDeviceScope() {
        tls_remote_pci_storage() = prev;
        llama_argus_set_thread_pci_bus_id(prev);
    }
    RemoteDeviceScope(const RemoteDeviceScope &) = delete;
    RemoteDeviceScope & operator=(const RemoteDeviceScope &) = delete;
};

// Zero-allocation RAII guard ensuring migrated contexts (`NativeContext: Send + !Sync`)
// always execute and tear down with their own ArgusConfig and PCI identity on ANY thread.
struct ContextThreadScope {
    ArgusConfigScope  local_cfg;
    RemoteConfigScope remote_cfg;
    ArgusDeviceScope  local_dev;
    RemoteDeviceScope remote_dev;
    explicit ContextThreadScope(const zwaan_context * ctx)
        : local_cfg(ctx ? &ctx->acfg : nullptr),
          remote_cfg(ctx ? &ctx->acfg : nullptr),
          local_dev((ctx && !ctx->pci_bus_id.empty()) ? ctx->pci_bus_id.c_str() : nullptr),
          remote_dev((ctx && !ctx->pci_bus_id.empty()) ? ctx->pci_bus_id.c_str() : nullptr) {}
    ContextThreadScope(const ContextThreadScope &) = delete;
    ContextThreadScope & operator=(const ContextThreadScope &) = delete;
};

inline void clear_err() {
    tls_error_storage().clear();
}

inline zwaan_status_t fail(zwaan_status_t st, const std::string & msg) {
    tls_error_storage() = msg;
    return st;
}

template <typename T>
inline bool check_abi_struct(const T * p, size_t min_size, const char * name) {
    if (!p) {
        tls_error_storage() = std::string(name) + " is NULL";
        return false;
    }
    if (p->abi_version != ZWAAN_ENGINE_ABI_VERSION) {
        tls_error_storage() = std::string(name) + " abi_version mismatch (got " +
            std::to_string(p->abi_version) + ", expected " + std::to_string(ZWAAN_ENGINE_ABI_VERSION) + ")";
        return false;
    }
    if (p->struct_size < min_size) {
        tls_error_storage() = std::string(name) + " struct_size too small (got " +
            std::to_string(p->struct_size) + ", min " + std::to_string(min_size) + ")";
        return false;
    }
    return true;
}

inline void copy_cstr(char * dst, size_t dst_cap, const char * src) {
    if (!dst || dst_cap == 0) { return; }
    if (!src) { dst[0] = '\0'; return; }
    const size_t n = std::min(dst_cap - 1, std::strlen(src));
    std::memcpy(dst, src, n);
    dst[n] = '\0';
}

inline uint64_t now_us() {
    using clock = std::chrono::steady_clock;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch()).count());
}

inline bool valid_engine(const zwaan_engine_t * e) {
    return e && e->magic == kMagicEngine;
}

inline bool valid_model(const zwaan_model_t * m) {
    return m && m->magic == kMagicModel;
}

inline bool valid_context(const zwaan_context_t * c) {
    return c && c->magic == kMagicContext;
}

inline bool is_ctx_invalid(const zwaan_context * ctx) {
    if (!valid_context(ctx) || !ctx->lctx) { return true; }
    return ctx->invalidated_local || llama_argus_context_is_invalid(ctx->lctx);
}

} // namespace zwaan_ref
