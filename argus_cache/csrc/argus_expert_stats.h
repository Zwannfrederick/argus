// Lock-free opt-in MoE expert routing telemetry & non-blocking binary trace recorder for libargus.
// Default OFF (ARGUS_EXPERT_STATS=0, ARGUS_EXPERT_TRACE unset) with zero hot-path allocation or I/O.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

constexpr uint32_t ARGUS_EXPERT_MAX_LAYERS           = 128u;
constexpr uint32_t ARGUS_EXPERT_MAX_EXPERTS          = 512u;
constexpr uint32_t ARGUS_EXPERT_TRACE_MAX_K          = 32u;
constexpr uint32_t ARGUS_EXPERT_TRACE_VERSION        = 1u;
constexpr uint32_t ARGUS_EXPERT_TRACE_ENDIAN_MAGIC   = 0x01020304u;
constexpr size_t   ARGUS_EXPERT_TRACE_RING_CAP       = 65536u; // power of 2
constexpr size_t   ARGUS_EXPERT_GPU_STAGE_MAX_SLOTS  = 128u;
constexpr size_t   ARGUS_EXPERT_GPU_STAGE_POOL_BYTES = size_t(4) << 20; // 4 MiB bounded host staging

enum ArgusExpertBackendKind : uint8_t {
    ARGUS_EXPERT_BACKEND_CPU = 0,
    ARGUS_EXPERT_BACKEND_GPU = 1,
};

#pragma pack(push, 1)
struct ArgusExpertTraceHeader {
    char     magic[8];             // "ARGETRC\0"
    uint32_t version;              // ARGUS_EXPERT_TRACE_VERSION (1)
    uint32_t endian_magic;         // 0x01020304u
    uint32_t header_bytes;         // 128
    uint32_t record_bytes;         // 140
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t max_k;                // 32
    uint32_t flags;                // bit 0: unsupported_config
    uint64_t created_unix_s;
    char     model_fingerprint[64];
    uint8_t  reserved[16];
};

struct ArgusExpertTraceRec {
    uint32_t step;
    uint16_t layer;
    uint8_t  k;
    uint8_t  phase;                // 0=unknown, 1=prefill, 2=decode, 3=mixed
    uint16_t n_tokens_batch;
    uint8_t  backend_kind;         // 0=cpu, 1=gpu
    uint8_t  flags;                // bit 0: k_truncated
    int32_t  ids[ARGUS_EXPERT_TRACE_MAX_K];
};
#pragma pack(pop)

static_assert(sizeof(ArgusExpertTraceHeader) == 128, "ArgusExpertTraceHeader must be 128 bytes");
static_assert(sizeof(ArgusExpertTraceRec) == 140, "ArgusExpertTraceRec must be 140 bytes");

struct ArgusExpertGpuStageSlot {
    uint32_t step             = 0;
    uint8_t  phase            = 0;
    uint16_t n_tokens_batch   = 0;
    int32_t  layer            = -1;
    int64_t  k                = 0;
    int64_t  n_tokens         = 0;
    size_t   row_stride_bytes = 0;
    size_t   offset           = 0;
};

struct ArgusExpertStatsState {
    // Immutable/init config (protected by cfg_mtx when updated at init)
    std::mutex cfg_mtx;
    uint32_t   n_layers  = 0;
    uint32_t   n_experts = 0;
    uint32_t   default_k = 0;
    bool       unsupported_config = false;
    std::string unsupported_reason;
    char       model_fingerprint[64]{};

    // Per-step execution context (single scheduler thread)
    uint32_t cur_step           = 0;
    uint8_t  cur_phase          = 0;
    uint16_t cur_n_tokens_batch = 0;
    uint64_t seen_layers_lo     = 0;
    uint64_t seen_layers_hi     = 0;
    bool     seen_oob_layer     = false;

    // Step & token accounting
    std::atomic<uint64_t> total_steps{0};
    std::atomic<uint64_t> decode_steps{0};
    std::atomic<uint64_t> prefill_steps{0};
    std::atomic<uint64_t> mixed_steps{0};
    std::atomic<uint64_t> unknown_steps{0};
    std::atomic<uint64_t> decode_tokens_recorded{0};
    std::atomic<uint64_t> other_tokens_recorded{0};

    // Coverage bitmasks (0..127)
    std::atomic<uint64_t> cpu_layers_lo{0};
    std::atomic<uint64_t> cpu_layers_hi{0};
    std::atomic<uint64_t> gpu_layers_lo{0};
    std::atomic<uint64_t> gpu_layers_hi{0};

    // Bounds / overflow / drop diagnostics (never silent)
    std::atomic<uint64_t> oob_layer_events{0};
    std::atomic<uint64_t> oob_expert_events{0};
    std::atomic<uint64_t> truncated_k_events{0};
    std::atomic<uint64_t> trace_written_records{0};
    std::atomic<uint64_t> trace_dropped_records{0};
    std::atomic<uint64_t> trace_ring_overflows{0};
    std::atomic<uint64_t> gpu_stage_overflows{0};

    // Lazily allocated histograms (only allocated when stats or trace enabled)
    std::unique_ptr<std::atomic<uint64_t>[]> decode_counts;       // [128 * 512]
    std::unique_ptr<std::atomic<uint64_t>[]> other_counts;        // [128 * 512]
    std::atomic<uint64_t> decode_layer_tokens[ARGUS_EXPERT_MAX_LAYERS]{};
    std::atomic<uint64_t> other_layer_tokens[ARGUS_EXPERT_MAX_LAYERS]{};

    // Bounded host staging pool for async D2H of GPU-resident MoE layers
    std::unique_ptr<uint8_t[]> gpu_stage_pool;
    size_t                     gpu_stage_pool_used = 0;
    ArgusExpertGpuStageSlot    gpu_stage_slots[ARGUS_EXPERT_GPU_STAGE_MAX_SLOTS]{};
    size_t                     gpu_stage_count     = 0;

    // Non-blocking SPSC trace ring + background writer thread
    std::string                             trace_path;
    std::unique_ptr<ArgusExpertTraceRec[]>  trace_ring;
    alignas(64) std::atomic<uint64_t>       ring_head{0};
    alignas(64) std::atomic<uint64_t>       ring_tail{0};
    std::atomic<bool>                       writer_sleeping{false};
    std::atomic<bool>                       writer_active{false};
    std::mutex                              writer_mtx;
    std::condition_variable                 writer_cv;
    std::condition_variable                 flush_cv;
    bool                                    writer_stop = false;
    bool                                    flush_req   = false;
    bool                                    truncate_req = false;
    FILE *                                  trace_fp    = nullptr;
    std::thread                             writer_thread;

    ~ArgusExpertStatsState() {
        stop_writer();
    }

    void ensure_histograms_locked() {
        if (!decode_counts) {
            const size_t total = size_t(ARGUS_EXPERT_MAX_LAYERS) * size_t(ARGUS_EXPERT_MAX_EXPERTS);
            decode_counts.reset(new std::atomic<uint64_t>[total]);
            other_counts.reset(new std::atomic<uint64_t>[total]);
            for (size_t i = 0; i < total; ++i) {
                decode_counts[i].store(0, std::memory_order_relaxed);
                other_counts[i].store(0, std::memory_order_relaxed);
            }
        }
        if (!gpu_stage_pool) {
            gpu_stage_pool.reset(new uint8_t[ARGUS_EXPERT_GPU_STAGE_POOL_BYTES]);
        }
    }

    void write_header_locked(FILE * fp) {
        if (!fp) { return; }
        ArgusExpertTraceHeader hdr{};
        std::memcpy(hdr.magic, "ARGETRC\0", 8);
        hdr.version        = ARGUS_EXPERT_TRACE_VERSION;
        hdr.endian_magic   = ARGUS_EXPERT_TRACE_ENDIAN_MAGIC;
        hdr.header_bytes   = static_cast<uint32_t>(sizeof(ArgusExpertTraceHeader));
        hdr.record_bytes   = static_cast<uint32_t>(sizeof(ArgusExpertTraceRec));
        hdr.n_layers       = n_layers;
        hdr.n_experts      = n_experts;
        hdr.max_k          = ARGUS_EXPERT_TRACE_MAX_K;
        hdr.flags          = unsupported_config ? 1u : 0u;
        hdr.created_unix_s = static_cast<uint64_t>(std::time(nullptr));
        std::memcpy(hdr.model_fingerprint, model_fingerprint, sizeof(hdr.model_fingerprint));
        std::fwrite(&hdr, sizeof(hdr), 1, fp);
        std::fflush(fp);
    }

    void writer_loop() {
        std::vector<ArgusExpertTraceRec> batch;
        batch.reserve(1024);
        constexpr uint64_t kMask = ARGUS_EXPERT_TRACE_RING_CAP - 1;

        while (true) {
            batch.clear();
            uint64_t tail = ring_tail.load(std::memory_order_relaxed);
            const uint64_t head = ring_head.load(std::memory_order_acquire);
            while (tail != head && batch.size() < 1024) {
                batch.push_back(trace_ring[tail & kMask]);
                ++tail;
            }
            if (!batch.empty()) {
                ring_tail.store(tail, std::memory_order_release);
                if (trace_fp) {
                    const size_t n = std::fwrite(batch.data(), sizeof(ArgusExpertTraceRec), batch.size(), trace_fp);
                    trace_written_records.fetch_add(n, std::memory_order_relaxed);
                    if (n < batch.size()) {
                        trace_dropped_records.fetch_add(batch.size() - n, std::memory_order_relaxed);
                    }
                }
                continue;
            }

            std::unique_lock<std::mutex> lk(writer_mtx);
            if (flush_req || truncate_req) {
                // Re-check ring once under lock before signaling flush complete
                if (ring_tail.load(std::memory_order_relaxed) != ring_head.load(std::memory_order_acquire)) {
                    continue;
                }
                if (trace_fp) {
                    std::fflush(trace_fp);
                }
                if (truncate_req && !trace_path.empty()) {
                    if (trace_fp) {
                        std::fclose(trace_fp);
                        trace_fp = nullptr;
                    }
                    trace_fp = std::fopen(trace_path.c_str(), "wb");
                    if (trace_fp) {
                        std::lock_guard<std::mutex> clk(cfg_mtx);
                        write_header_locked(trace_fp);
                    }
                    trace_written_records.store(0, std::memory_order_relaxed);
                }
                flush_req    = false;
                truncate_req = false;
                flush_cv.notify_all();
                continue;
            }
            if (writer_stop) {
                if (ring_tail.load(std::memory_order_relaxed) != ring_head.load(std::memory_order_acquire)) {
                    continue;
                }
                break;
            }
            writer_sleeping.store(true, std::memory_order_release);
            writer_cv.wait_for(lk, std::chrono::milliseconds(5), [&] {
                return writer_stop || flush_req || truncate_req ||
                       ring_tail.load(std::memory_order_relaxed) != ring_head.load(std::memory_order_acquire);
            });
            writer_sleeping.store(false, std::memory_order_relaxed);
        }

        if (trace_fp) {
            std::fflush(trace_fp);
            std::fclose(trace_fp);
            trace_fp = nullptr;
        }
        writer_active.store(false, std::memory_order_release);
    }

    void start_writer_locked(const std::string & path) {
        if (path.empty()) { return; }
        if (writer_thread.joinable()) {
            if (trace_path == path) {
                return;
            }
            stop_writer();
        }
        trace_path = path;
        if (!trace_ring) {
            trace_ring.reset(new ArgusExpertTraceRec[ARGUS_EXPERT_TRACE_RING_CAP]);
        }
        ring_head.store(0, std::memory_order_relaxed);
        ring_tail.store(0, std::memory_order_relaxed);
        trace_written_records.store(0, std::memory_order_relaxed);
        trace_fp = std::fopen(trace_path.c_str(), "wb");
        if (!trace_fp) {
            std::fprintf(stderr, "ARGUS EXPERT TRACE WARNING: failed to open '%s' for writing\n", trace_path.c_str());
            return;
        }
        {
            std::lock_guard<std::mutex> clk(cfg_mtx);
            write_header_locked(trace_fp);
        }
        {
            std::lock_guard<std::mutex> wlk(writer_mtx);
            writer_stop  = false;
            flush_req    = false;
            truncate_req = false;
        }
        writer_active.store(true, std::memory_order_release);
        writer_thread = std::thread(&ArgusExpertStatsState::writer_loop, this);
    }

    void flush_writer(bool truncate) {
        if (!writer_thread.joinable()) { return; }
        std::unique_lock<std::mutex> lk(writer_mtx);
        flush_req = true;
        if (truncate) {
            truncate_req = true;
        }
        writer_cv.notify_one();
        flush_cv.wait(lk, [&] { return !flush_req && !truncate_req; });
    }

    void stop_writer() {
        if (!writer_thread.joinable()) { return; }
        {
            std::lock_guard<std::mutex> lk(writer_mtx);
            writer_stop = true;
        }
        writer_cv.notify_one();
        writer_thread.join();
    }

    bool push_trace_nonblocking(const ArgusExpertTraceRec & rec) {
        if (!writer_active.load(std::memory_order_acquire) || !trace_ring) {
            return false;
        }
        constexpr uint64_t kMask = ARGUS_EXPERT_TRACE_RING_CAP - 1;
        const uint64_t head = ring_head.load(std::memory_order_relaxed);
        const uint64_t tail = ring_tail.load(std::memory_order_acquire);
        if ((head - tail) >= ARGUS_EXPERT_TRACE_RING_CAP) {
            trace_dropped_records.fetch_add(1, std::memory_order_relaxed);
            trace_ring_overflows.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        trace_ring[head & kMask] = rec;
        ring_head.store(head + 1, std::memory_order_release);
        if (writer_sleeping.load(std::memory_order_acquire) || ((head - tail) & 255u) == 0u) {
            writer_cv.notify_one();
        }
        return true;
    }
};

inline bool argus_expert_stats_flag() {
    static const bool enabled = []() -> bool {
        const char * v = std::getenv("ARGUS_EXPERT_STATS");
        return v && v[0] && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "false") != 0;
    }();
    return enabled;
}

inline const char * argus_expert_trace_env_path() {
    static const std::string path = []() -> std::string {
        const char * v = std::getenv("ARGUS_EXPERT_TRACE");
        return (v && v[0]) ? std::string(v) : std::string();
    }();
    return path.empty() ? nullptr : path.c_str();
}

inline bool argus_expert_stats_enabled() {
    return argus_expert_stats_flag() || argus_expert_trace_env_path() != nullptr;
}

inline ArgusExpertStatsState & argus_expert_stats_state() {
    static ArgusExpertStatsState st{};
    return st;
}

inline void argus_expert_stats_init(
        uint32_t n_layers,
        uint32_t n_experts,
        uint32_t default_k,
        const char * model_fingerprint,
        const char * trace_path_override = nullptr) {
    auto & s = argus_expert_stats_state();
    {
        std::lock_guard<std::mutex> lk(s.cfg_mtx);
        s.n_layers  = n_layers;
        s.n_experts = n_experts;
        s.default_k = default_k;
        s.unsupported_config = false;
        s.unsupported_reason.clear();
        if (n_layers > ARGUS_EXPERT_MAX_LAYERS) {
            s.unsupported_config = true;
            s.unsupported_reason += "n_layers(" + std::to_string(n_layers) + ")>max(" + std::to_string(ARGUS_EXPERT_MAX_LAYERS) + ");";
        }
        if (n_experts > ARGUS_EXPERT_MAX_EXPERTS) {
            s.unsupported_config = true;
            s.unsupported_reason += "n_experts(" + std::to_string(n_experts) + ")>max(" + std::to_string(ARGUS_EXPERT_MAX_EXPERTS) + ");";
        }
        if (default_k > ARGUS_EXPERT_TRACE_MAX_K) {
            s.unsupported_config = true;
            s.unsupported_reason += "default_k(" + std::to_string(default_k) + ")>max(" + std::to_string(ARGUS_EXPERT_TRACE_MAX_K) + ");";
        }
        std::memset(s.model_fingerprint, 0, sizeof(s.model_fingerprint));
        if (model_fingerprint && model_fingerprint[0]) {
            std::strncpy(s.model_fingerprint, model_fingerprint, sizeof(s.model_fingerprint) - 1);
        }
        s.ensure_histograms_locked();
        if (s.unsupported_config) {
            std::fprintf(stderr, "ARGUS EXPERT STATS WARNING: unsupported config: %s\n", s.unsupported_reason.c_str());
        }
    }
    const char * tpath = trace_path_override ? trace_path_override : argus_expert_trace_env_path();
    if (tpath && tpath[0]) {
        s.start_writer_locked(tpath);
    }
}

inline void argus_expert_stats_begin_step(uint8_t phase, uint32_t n_tokens_batch) {
    auto & s = argus_expert_stats_state();
    s.cur_step += 1;
    s.cur_phase = phase;
    s.cur_n_tokens_batch = static_cast<uint16_t>(std::min<uint32_t>(n_tokens_batch, 65535u));
    s.seen_layers_lo = 0;
    s.seen_layers_hi = 0;
    s.seen_oob_layer = false;
    s.total_steps.fetch_add(1, std::memory_order_relaxed);
    if (phase == 1)      { s.prefill_steps.fetch_add(1, std::memory_order_relaxed); }
    else if (phase == 2) { s.decode_steps.fetch_add(1, std::memory_order_relaxed); }
    else if (phase == 3) { s.mixed_steps.fetch_add(1, std::memory_order_relaxed); }
    else                 { s.unknown_steps.fetch_add(1, std::memory_order_relaxed); }
}

inline bool argus_expert_layer_mark_seen(ArgusExpertStatsState & s, int32_t layer) {
    if (layer < 0 || static_cast<uint32_t>(layer) >= ARGUS_EXPERT_MAX_LAYERS) {
        return false; // OOB layers are counted in record_layer without setting a bit
    }
    if (layer < 64) {
        const uint64_t bit = uint64_t(1) << layer;
        if (s.seen_layers_lo & bit) { return true; }
        s.seen_layers_lo |= bit;
        return false;
    }
    const uint64_t bit = uint64_t(1) << (layer - 64);
    if (s.seen_layers_hi & bit) { return true; }
    s.seen_layers_hi |= bit;
    return false;
}

inline bool argus_expert_layer_is_seen(const ArgusExpertStatsState & s, int32_t layer) {
    if (layer < 0 || static_cast<uint32_t>(layer) >= ARGUS_EXPERT_MAX_LAYERS) {
        return false;
    }
    if (layer < 64) {
        return (s.seen_layers_lo & (uint64_t(1) << layer)) != 0;
    }
    return (s.seen_layers_hi & (uint64_t(1) << (layer - 64))) != 0;
}

inline void argus_expert_stats_record_layer_ex(
        uint32_t step,
        uint8_t phase,
        uint16_t n_tokens_batch,
        int32_t layer,
        const int32_t * ids,
        int64_t k,
        int64_t n_tokens,
        size_t row_stride_bytes,
        uint8_t backend_kind,
        bool check_step_dedup) {
    auto & s = argus_expert_stats_state();
    if (!ids || k <= 0 || n_tokens <= 0) {
        return;
    }
    if (layer < 0 || static_cast<uint32_t>(layer) >= ARGUS_EXPERT_MAX_LAYERS) {
        s.oob_layer_events.fetch_add(static_cast<uint64_t>(n_tokens), std::memory_order_relaxed);
        return;
    }
    if (check_step_dedup && argus_expert_layer_mark_seen(s, layer)) {
        return; // Deduplicated: already recorded this layer in the current step
    }

    // Track backend coverage bitmask
    if (backend_kind == ARGUS_EXPERT_BACKEND_CPU) {
        if (layer < 64) { s.cpu_layers_lo.fetch_or(uint64_t(1) << layer, std::memory_order_relaxed); }
        else            { s.cpu_layers_hi.fetch_or(uint64_t(1) << (layer - 64), std::memory_order_relaxed); }
    } else {
        if (layer < 64) { s.gpu_layers_lo.fetch_or(uint64_t(1) << layer, std::memory_order_relaxed); }
        else            { s.gpu_layers_hi.fetch_or(uint64_t(1) << (layer - 64), std::memory_order_relaxed); }
    }

    const bool is_decode = (phase == 2);
    const size_t min_stride = static_cast<size_t>(k) * sizeof(int32_t);
    const size_t stride = row_stride_bytes >= min_stride ? row_stride_bytes : min_stride;
    const uint8_t * base = reinterpret_cast<const uint8_t *>(ids);

    auto * hist = is_decode ? s.decode_counts.get() : s.other_counts.get();
    const size_t layer_off = static_cast<size_t>(layer) * size_t(ARGUS_EXPERT_MAX_EXPERTS);

    if (is_decode) {
        s.decode_layer_tokens[layer].fetch_add(static_cast<uint64_t>(n_tokens), std::memory_order_relaxed);
        s.decode_tokens_recorded.fetch_add(static_cast<uint64_t>(n_tokens), std::memory_order_relaxed);
    } else {
        s.other_layer_tokens[layer].fetch_add(static_cast<uint64_t>(n_tokens), std::memory_order_relaxed);
        s.other_tokens_recorded.fetch_add(static_cast<uint64_t>(n_tokens), std::memory_order_relaxed);
    }

    const bool k_trunc = (k > static_cast<int64_t>(ARGUS_EXPERT_TRACE_MAX_K));
    const int64_t k_rec = k_trunc ? static_cast<int64_t>(ARGUS_EXPERT_TRACE_MAX_K) : k;
    if (k_trunc) {
        s.truncated_k_events.fetch_add(static_cast<uint64_t>(n_tokens), std::memory_order_relaxed);
    }

    const bool trace_on = s.writer_active.load(std::memory_order_acquire);

    for (int64_t t = 0; t < n_tokens; ++t) {
        const int32_t * row = reinterpret_cast<const int32_t *>(base + static_cast<size_t>(t) * stride);
        if (hist) {
            for (int64_t j = 0; j < k; ++j) {
                const int32_t eid = row[j];
                if (eid < 0 || static_cast<uint32_t>(eid) >= ARGUS_EXPERT_MAX_EXPERTS) {
                    s.oob_expert_events.fetch_add(1, std::memory_order_relaxed);
                } else {
                    hist[layer_off + static_cast<size_t>(eid)].fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        if (trace_on) {
            ArgusExpertTraceRec rec{};
            rec.step           = step;
            rec.layer          = static_cast<uint16_t>(layer);
            rec.k              = static_cast<uint8_t>(k_rec);
            rec.phase          = phase;
            rec.n_tokens_batch = n_tokens_batch;
            rec.backend_kind   = backend_kind;
            rec.flags          = k_trunc ? 1u : 0u;
            for (int64_t j = 0; j < k_rec; ++j) {
                rec.ids[j] = row[j];
            }
            s.push_trace_nonblocking(rec);
        }
    }
}

inline void argus_expert_stats_record_layer(
        int32_t layer,
        const int32_t * ids,
        int64_t k,
        int64_t n_tokens,
        size_t row_stride_bytes,
        uint8_t backend_kind) {
    auto & s = argus_expert_stats_state();
    argus_expert_stats_record_layer_ex(
        s.cur_step, s.cur_phase, s.cur_n_tokens_batch,
        layer, ids, k, n_tokens, row_stride_bytes, backend_kind, true);
}

inline void * argus_expert_stats_stage_gpu(
        void * /*ctx*/,
        int32_t layer,
        int64_t k,
        int64_t n_tokens,
        size_t row_stride_bytes,
        size_t copy_bytes) {
    auto & s = argus_expert_stats_state();
    if (layer < 0 || static_cast<uint32_t>(layer) >= ARGUS_EXPERT_MAX_LAYERS) {
        s.oob_layer_events.fetch_add(static_cast<uint64_t>(std::max<int64_t>(1, n_tokens)), std::memory_order_relaxed);
        return nullptr;
    }
    if (argus_expert_layer_is_seen(s, layer)) {
        return nullptr;
    }
    // Check if already staged for this (step, layer)
    for (size_t i = 0; i < s.gpu_stage_count; ++i) {
        if (s.gpu_stage_slots[i].step == s.cur_step && s.gpu_stage_slots[i].layer == layer) {
            return nullptr;
        }
    }
    const size_t aligned = (copy_bytes + 15u) & ~size_t(15u);
    if (!s.gpu_stage_pool ||
        s.gpu_stage_count >= ARGUS_EXPERT_GPU_STAGE_MAX_SLOTS ||
        s.gpu_stage_pool_used + aligned > ARGUS_EXPERT_GPU_STAGE_POOL_BYTES) {
        s.gpu_stage_overflows.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    // Mark seen for current step so a subsequent split in the same step cannot double-stage or double-count
    argus_expert_layer_mark_seen(s, layer);
    const size_t off = s.gpu_stage_pool_used;
    s.gpu_stage_pool_used += aligned;
    auto & slot = s.gpu_stage_slots[s.gpu_stage_count++];
    slot.step             = s.cur_step;
    slot.phase            = s.cur_phase;
    slot.n_tokens_batch   = s.cur_n_tokens_batch;
    slot.layer            = layer;
    slot.k                = k;
    slot.n_tokens         = n_tokens;
    slot.row_stride_bytes = row_stride_bytes;
    slot.offset           = off;
    return s.gpu_stage_pool.get() + off;
}

inline void argus_expert_stats_on_host(
        void * /*ctx*/,
        int32_t layer,
        const int32_t * ids,
        int64_t k,
        int64_t n_tokens,
        size_t row_stride_bytes) {
    argus_expert_stats_record_layer(layer, ids, k, n_tokens, row_stride_bytes, ARGUS_EXPERT_BACKEND_CPU);
}

inline void argus_expert_stats_commit_gpu_staged() {
    auto & s = argus_expert_stats_state();
    if (s.gpu_stage_count == 0 || !s.gpu_stage_pool) {
        return;
    }
    for (size_t i = 0; i < s.gpu_stage_count; ++i) {
        const auto & sl = s.gpu_stage_slots[i];
        const auto * ids = reinterpret_cast<const int32_t *>(s.gpu_stage_pool.get() + sl.offset);
        argus_expert_stats_record_layer_ex(
            sl.step, sl.phase, sl.n_tokens_batch,
            sl.layer, ids, sl.k, sl.n_tokens, sl.row_stride_bytes,
            ARGUS_EXPERT_BACKEND_GPU, /*check_step_dedup=*/false);
    }
    s.gpu_stage_count = 0;
    s.gpu_stage_pool_used = 0;
}

inline void argus_expert_stats_flush() {
    argus_expert_stats_state().flush_writer(false);
}

inline void argus_expert_stats_reset(bool flush_trace, bool truncate_trace) {
    auto & s = argus_expert_stats_state();
    if (flush_trace || truncate_trace) {
        s.flush_writer(truncate_trace);
    }
    if (truncate_trace) {
        s.cur_step = 0;
    }
    s.total_steps.store(0, std::memory_order_relaxed);
    s.decode_steps.store(0, std::memory_order_relaxed);
    s.prefill_steps.store(0, std::memory_order_relaxed);
    s.mixed_steps.store(0, std::memory_order_relaxed);
    s.unknown_steps.store(0, std::memory_order_relaxed);
    s.decode_tokens_recorded.store(0, std::memory_order_relaxed);
    s.other_tokens_recorded.store(0, std::memory_order_relaxed);
    s.cpu_layers_lo.store(0, std::memory_order_relaxed);
    s.cpu_layers_hi.store(0, std::memory_order_relaxed);
    s.gpu_layers_lo.store(0, std::memory_order_relaxed);
    s.gpu_layers_hi.store(0, std::memory_order_relaxed);
    s.oob_layer_events.store(0, std::memory_order_relaxed);
    s.oob_expert_events.store(0, std::memory_order_relaxed);
    s.truncated_k_events.store(0, std::memory_order_relaxed);
    s.trace_dropped_records.store(0, std::memory_order_relaxed);
    s.trace_ring_overflows.store(0, std::memory_order_relaxed);
    s.gpu_stage_overflows.store(0, std::memory_order_relaxed);
    for (uint32_t l = 0; l < ARGUS_EXPERT_MAX_LAYERS; ++l) {
        s.decode_layer_tokens[l].store(0, std::memory_order_relaxed);
        s.other_layer_tokens[l].store(0, std::memory_order_relaxed);
    }
    if (s.decode_counts && s.other_counts) {
        const size_t total = size_t(ARGUS_EXPERT_MAX_LAYERS) * size_t(ARGUS_EXPERT_MAX_EXPERTS);
        for (size_t i = 0; i < total; ++i) {
            s.decode_counts[i].store(0, std::memory_order_relaxed);
            s.other_counts[i].store(0, std::memory_order_relaxed);
        }
    }
}

inline std::string argus_expert_json_escape(const char * text) {
    std::string out;
    if (!text) { return out; }
    for (const char * p = text; *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(c)); }
        else if (c == '\n') { out += "\\n"; }
        else if (c == '\r') { out += "\\r"; }
        else if (c == '\t') { out += "\\t"; }
        else if (c >= 0x20) { out.push_back(static_cast<char>(c)); }
    }
    return out;
}

inline std::string argus_expert_stats_to_json() {
    auto & s = argus_expert_stats_state();
    uint32_t n_layers = 0, n_experts = 0, default_k = 0;
    bool unsupported = false;
    std::string reason, fp_esc;
    {
        std::lock_guard<std::mutex> lk(s.cfg_mtx);
        n_layers    = s.n_layers;
        n_experts   = s.n_experts;
        default_k   = s.default_k;
        unsupported = s.unsupported_config;
        reason      = argus_expert_json_escape(s.unsupported_reason.c_str());
        fp_esc      = argus_expert_json_escape(s.model_fingerprint);
    }

    const uint64_t cpu_lo = s.cpu_layers_lo.load(std::memory_order_relaxed);
    const uint64_t cpu_hi = s.cpu_layers_hi.load(std::memory_order_relaxed);
    const uint64_t gpu_lo = s.gpu_layers_lo.load(std::memory_order_relaxed);
    const uint64_t gpu_hi = s.gpu_layers_hi.load(std::memory_order_relaxed);

    auto append_mask_list = [](std::string & out, uint64_t lo, uint64_t hi) {
        out.push_back('[');
        bool first = true;
        for (uint32_t l = 0; l < ARGUS_EXPERT_MAX_LAYERS; ++l) {
            const bool set = (l < 64) ? ((lo & (uint64_t(1) << l)) != 0) : ((hi & (uint64_t(1) << (l - 64))) != 0);
            if (set) {
                if (!first) { out.push_back(','); }
                first = false;
                out += std::to_string(l);
            }
        }
        out.push_back(']');
    };

    std::string out;
    out.reserve(4096);
    out += "{\"enabled\":";
    out += argus_expert_stats_enabled() ? "true" : "false";
    out += ",\"stats_flag\":";
    out += argus_expert_stats_flag() ? "true" : "false";
    out += ",\"trace_active\":";
    out += s.writer_active.load(std::memory_order_acquire) ? "true" : "false";
    out += ",\"model_fingerprint\":\"" + fp_esc + "\"";
    out += ",\"n_layers\":" + std::to_string(n_layers);
    out += ",\"n_experts\":" + std::to_string(n_experts);
    out += ",\"default_k\":" + std::to_string(default_k);
    out += ",\"max_layers\":" + std::to_string(ARGUS_EXPERT_MAX_LAYERS);
    out += ",\"max_experts\":" + std::to_string(ARGUS_EXPERT_MAX_EXPERTS);
    out += ",\"max_k\":" + std::to_string(ARGUS_EXPERT_TRACE_MAX_K);
    out += ",\"unsupported_config\":";
    out += unsupported ? "true" : "false";
    out += ",\"unsupported_reason\":\"" + reason + "\"";
    out += ",\"total_steps\":" + std::to_string(s.total_steps.load(std::memory_order_relaxed));
    out += ",\"decode_steps\":" + std::to_string(s.decode_steps.load(std::memory_order_relaxed));
    out += ",\"prefill_steps\":" + std::to_string(s.prefill_steps.load(std::memory_order_relaxed));
    out += ",\"mixed_steps\":" + std::to_string(s.mixed_steps.load(std::memory_order_relaxed));
    out += ",\"unknown_steps\":" + std::to_string(s.unknown_steps.load(std::memory_order_relaxed));
    out += ",\"decode_tokens_recorded\":" + std::to_string(s.decode_tokens_recorded.load(std::memory_order_relaxed));
    out += ",\"other_tokens_recorded\":" + std::to_string(s.other_tokens_recorded.load(std::memory_order_relaxed));
    out += ",\"cpu_layers_observed\":";
    append_mask_list(out, cpu_lo, cpu_hi);
    out += ",\"gpu_layers_observed\":";
    append_mask_list(out, gpu_lo, gpu_hi);
    out += ",\"oob_layer_events\":" + std::to_string(s.oob_layer_events.load(std::memory_order_relaxed));
    out += ",\"oob_expert_events\":" + std::to_string(s.oob_expert_events.load(std::memory_order_relaxed));
    out += ",\"truncated_k_events\":" + std::to_string(s.truncated_k_events.load(std::memory_order_relaxed));
    out += ",\"trace_written_records\":" + std::to_string(s.trace_written_records.load(std::memory_order_relaxed));
    out += ",\"trace_dropped_records\":" + std::to_string(s.trace_dropped_records.load(std::memory_order_relaxed));
    out += ",\"trace_ring_overflows\":" + std::to_string(s.trace_ring_overflows.load(std::memory_order_relaxed));
    out += ",\"gpu_stage_overflows\":" + std::to_string(s.gpu_stage_overflows.load(std::memory_order_relaxed));
    out += ",\"layers\":[";

    const uint32_t lim_l = std::min(n_layers > 0 ? n_layers : ARGUS_EXPERT_MAX_LAYERS, ARGUS_EXPERT_MAX_LAYERS);
    const uint32_t lim_e = std::min(n_experts > 0 ? n_experts : ARGUS_EXPERT_MAX_EXPERTS, ARGUS_EXPERT_MAX_EXPERTS);
    bool first_layer = true;
    for (uint32_t l = 0; l < lim_l; ++l) {
        const uint64_t dtok = s.decode_layer_tokens[l].load(std::memory_order_relaxed);
        const uint64_t otok = s.other_layer_tokens[l].load(std::memory_order_relaxed);
        const bool saw_cpu = (l < 64) ? ((cpu_lo & (uint64_t(1) << l)) != 0) : ((cpu_hi & (uint64_t(1) << (l - 64))) != 0);
        const bool saw_gpu = (l < 64) ? ((gpu_lo & (uint64_t(1) << l)) != 0) : ((gpu_hi & (uint64_t(1) << (l - 64))) != 0);
        if (dtok == 0 && otok == 0 && !saw_cpu && !saw_gpu) {
            continue;
        }
        if (!first_layer) { out.push_back(','); }
        first_layer = false;

        std::vector<std::pair<uint32_t, uint64_t>> nz;
        if (s.decode_counts && dtok > 0) {
            const size_t loff = size_t(l) * size_t(ARGUS_EXPERT_MAX_EXPERTS);
            for (uint32_t e = 0; e < lim_e; ++e) {
                const uint64_t c = s.decode_counts[loff + e].load(std::memory_order_relaxed);
                if (c > 0) {
                    nz.emplace_back(e, c);
                }
            }
            std::sort(nz.begin(), nz.end(), [](const auto & a, const auto & b) {
                return a.second != b.second ? a.second > b.second : a.first < b.first;
            });
        }

        const char * bstr = (saw_cpu && saw_gpu) ? "mixed" : (saw_gpu ? "gpu" : "cpu");
        out += "{\"layer\":" + std::to_string(l);
        out += ",\"backend\":\"" + std::string(bstr) + "\"";
        out += ",\"decode_tokens\":" + std::to_string(dtok);
        out += ",\"other_tokens\":" + std::to_string(otok);
        out += ",\"unique_decode_experts\":" + std::to_string(nz.size());
        out += ",\"decode_counts\":[";
        for (size_t i = 0; i < nz.size(); ++i) {
            if (i > 0) { out.push_back(','); }
            out += "[" + std::to_string(nz[i].first) + "," + std::to_string(nz[i].second) + "]";
        }
        out += "]}";
    }
    out += "]}";
    return out;
}
