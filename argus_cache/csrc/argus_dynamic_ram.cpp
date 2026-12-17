// Elastic host-RAM controller for mmap'd MoE experts:
// - Reclaims OS page-cache pages of GPU-offloaded / unused GGUF weights on load
// - Priority-pins host MoE layers (loop-core 3x layers first on looped MoE like inkling2_loop)
// - Dynamically yields/expands host MoE layers with a 512 MiB hysteresis band so IDE/browser stay smooth.
#include "argus_dynamic_ram.h"
#include "argus_admission.h"
#include "argus_config.h"
#include "argus_telemetry.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#ifndef MADV_COLD
#define MADV_COLD 20
#endif
#endif

namespace {
constexpr int max_moe_layers = 128;

struct MoeLayerState {
    int phys_layer = -1;
    int exec_weight = 1;
    size_t total_bytes = 0;
    std::vector<ggml_tensor *> tensors;
    int n_experts = 0;
};

std::mutex moe_lock;
std::array<MoeLayerState, max_moe_layers> moe_layers;
std::vector<int> moe_pin_order;                   // indices into moe_layers sorted by (exec_weight DESC, phys_layer ASC)
std::unordered_map<int, int> phys_to_pin_rank;    // physical layer index -> rank in moe_pin_order
int moe_total_layers = 0;                         // count of physical layers with host MoE tensors
bool moe_was_random_advised = false;
bool moe_is_file_mapped = false;
uintptr_t moe_vma_start = 0;
uintptr_t moe_vma_end = 0;
off_t moe_vma_off = 0;
std::string moe_vma_path;

std::atomic<int> moe_pinned_layers{-1};
std::atomic<int64_t> last_rebalance_ms{0};
std::atomic<int> active_decodes{0};
std::atomic<bool> cached_dynamic_ram{true};
std::atomic<size_t> cached_ram_reserve_bytes{size_t(3456) << 20};

bool find_regular_file_vma(const void * ptr, uintptr_t & out_s, uintptr_t & out_e, off_t & out_off, std::string & out_path) {
#ifdef __linux__
    if (!ptr) { return false; }
    const uintptr_t target = reinterpret_cast<uintptr_t>(ptr);
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        unsigned long long s = 0, e = 0, off = 0, inode = 0;
        char perms[8]{}, dev[16]{};
        int pos = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx %7s %llx %15s %llu %n", &s, &e, perms, &off, dev, &inode, &pos) >= 6 &&
            target >= static_cast<uintptr_t>(s) && target < static_cast<uintptr_t>(e)) {
            if (inode == 0 || pos <= 0) { return false; }
            while (pos < int(line.size()) && (line[pos] == ' ' || line[pos] == '\t')) { ++pos; }
            if (pos >= int(line.size()) || line[pos] != '/') { return false; }
            const std::string path = line.substr(pos);
            if (path.compare(0, 5, "/dev/") == 0 || path.compare(0, 6, "/proc/") == 0 || path.compare(0, 5, "/sys/") == 0) {
                return false;
            }
            out_s = static_cast<uintptr_t>(s);
            out_e = static_cast<uintptr_t>(e);
            out_off = static_cast<off_t>(off);
            out_path = path;
            return true;
        }
    }
#else
    (void) ptr; (void) out_s; (void) out_e; (void) out_off; (void) out_path;
#endif
    return false;
}

bool is_regular_file_vma(const void * ptr) {
    uintptr_t s = 0, e = 0;
    off_t off = 0;
    std::string path;
    return find_regular_file_vma(ptr, s, e, off, path);
}

size_t query_mem_available_bytes() {
    return argus_probe_host_memory().effective_available_bytes();
}

void reclaim_non_host_gguf_pages(const ArgusNamedTensors & model_tensors, int n_layer, const void * sample_host_ptr) {
#ifdef __linux__
    if (!sample_host_ptr) { return; }
    static std::unordered_set<uintptr_t> reclaimed_vmas;
    static const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));

    struct VmaBucket {
        uintptr_t start = 0;
        uintptr_t end = 0;
        off_t off = 0;
        std::string path;
        std::vector<std::pair<uintptr_t, uintptr_t>> host_ranges;
    };
    std::unordered_map<uintptr_t, VmaBucket> vmas;
    auto ensure_vma = [&](const void * ptr) -> VmaBucket * {
        uintptr_t s = 0, e = 0;
        off_t off = 0;
        std::string path;
        if (!find_regular_file_vma(ptr, s, e, off, path) || e <= s) { return nullptr; }
        auto it = vmas.find(s);
        if (it == vmas.end()) {
            VmaBucket b{};
            b.start = s;
            b.end = e;
            b.off = off;
            b.path = std::move(path);
            it = vmas.emplace(s, std::move(b)).first;
        }
        return &it->second;
    };

    if (VmaBucket * primary = ensure_vma(sample_host_ptr)) {
        moe_vma_start = primary->start;
        moe_vma_end   = primary->end;
        moe_vma_off   = primary->off;
        moe_vma_path  = primary->path;
    }

    for (const auto & [name, t] : model_tensors) {
        if (!t || !t->data || (t->buffer && !ggml_backend_buffer_is_host(t->buffer))) { continue; }
        // Lazy-mmap PLE/N-gram tables (e.g. Qwen4 per_layer_token_embd.weight) are accessed via
        // random hash lookups: disable 128 KiB sequential readahead so Layer 1 never floods RAM.
        if (name.find("per_layer_token_embd") != std::string::npos) {
            argus_moe_advise_range(t->data, ggml_nbytes(t), false, false, true, false, false);
            continue;
        }
        if (name.compare(0, 4, "blk.") == 0) {
            const int il = std::atoi(name.c_str() + 4);
            if (il >= n_layer) { continue; }
        }
        const uintptr_t raw = reinterpret_cast<uintptr_t>(t->data);
        const size_t len = ggml_nbytes(t);
        VmaBucket * bucket = nullptr;
        for (auto & kv : vmas) {
            if (raw >= kv.second.start && raw + len <= kv.second.end) {
                bucket = &kv.second;
                break;
            }
        }
        if (!bucket) {
            bucket = ensure_vma(t->data);
        }
        if (bucket && raw >= bucket->start && raw + len <= bucket->end) {
            const uintptr_t beg = raw & ~(page_sz - 1);
            const uintptr_t end = (raw + len + page_sz - 1) & ~(page_sz - 1);
            bucket->host_ranges.emplace_back(beg, end);
        }
    }

    size_t reclaimed_bytes = 0;
    for (auto & kv : vmas) {
        VmaBucket & b = kv.second;
        if (!reclaimed_vmas.insert(b.start).second) { continue; }
        std::sort(b.host_ranges.begin(), b.host_ranges.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> merged;
        for (const auto & r : b.host_ranges) {
            if (merged.empty() || r.first > merged.back().second) {
                merged.push_back(r);
            } else {
                merged.back().second = std::max(merged.back().second, r.second);
            }
        }
        const int fd = !b.path.empty() ? open(b.path.c_str(), O_RDONLY) : -1;
        uintptr_t cur = b.start;
        for (const auto & r : merged) {
            if (r.first > cur && r.first - cur >= page_sz) {
                const size_t gap = r.first - cur;
                (void) madvise(reinterpret_cast<void *>(cur), gap, MADV_DONTNEED);
                if (fd >= 0) {
                    (void) posix_fadvise(fd, b.off + static_cast<off_t>(cur - b.start), static_cast<off_t>(gap), POSIX_FADV_DONTNEED);
                }
                reclaimed_bytes += gap;
            }
            cur = std::max(cur, r.second);
        }
        if (b.end > cur && b.end - cur >= page_sz) {
            const size_t gap = b.end - cur;
            (void) madvise(reinterpret_cast<void *>(cur), gap, MADV_DONTNEED);
            if (fd >= 0) {
                (void) posix_fadvise(fd, b.off + static_cast<off_t>(cur - b.start), static_cast<off_t>(gap), POSIX_FADV_DONTNEED);
            }
            reclaimed_bytes += gap;
        }
        if (fd >= 0) { close(fd); }
    }
    argus_telemetry_state().ram_reclaimed_bytes.store(reclaimed_bytes, std::memory_order_relaxed);
    if (reclaimed_bytes > 0) {
        std::fprintf(stderr, "ARGUS Hetero Mem: reclaimed %.1f MiB of non-active GGUF pages across %zu shard(s)\n",
                     reclaimed_bytes / 1048576.0, vmas.size());
    }
#else
    (void) model_tensors; (void) n_layer; (void) sample_host_ptr;
#endif
}

void warm_layer_active_pages(int slot_idx) {
#ifdef __linux__
    static const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    volatile unsigned char sink = 0;
    for (ggml_tensor * t : moe_layers[slot_idx].tensors) {
        if (!t || !t->data) { continue; }
        const size_t nbytes = ggml_nbytes(t);
        argus_moe_advise_range(t->data, nbytes, true, false, false, true, false);
        const unsigned char * p = static_cast<const unsigned char *>(t->data);
        for (size_t off = 0; off < nbytes; off += page_sz) {
            sink ^= p[off];
        }
        if (moe_was_random_advised) {
            argus_moe_advise_range(t->data, nbytes, false, false, true, false, false);
        }
    }
    (void) sink;
#else
    (void) slot_idx;
#endif
}

void rebalance_ram_locked(bool force) {
#ifdef __linux__
    if (!moe_is_file_mapped || moe_pin_order.empty()) { return; }
    if (!cached_dynamic_ram.load(std::memory_order_relaxed)) { return; }
    const size_t avail = query_mem_available_bytes();
    const size_t reserve = cached_ram_reserve_bytes.load(std::memory_order_relaxed);
    const size_t usable = (avail > reserve) ? (avail - reserve) : 0;

    const int n_ordered = static_cast<int>(moe_pin_order.size());
    const int prev_k = moe_pinned_layers.load(std::memory_order_relaxed);
    size_t cum_bytes = 0, total_model_bytes = 0, pinned_bytes = 0, prev_pinned_bytes = 0, prev_plus_one_bytes = 0;
    int target_k = 0;
    for (int rank = 0; rank < n_ordered; ++rank) {
        const size_t lbytes = moe_layers[moe_pin_order[rank]].total_bytes;
        total_model_bytes += lbytes;
        if (prev_k >= 0 && rank < prev_k) { prev_pinned_bytes += lbytes; }
        if (prev_k >= 0 && rank <= prev_k) { prev_plus_one_bytes += lbytes; }
        if (lbytes > 0 && cum_bytes + lbytes <= usable) {
            cum_bytes += lbytes;
            target_k = rank + 1;
            pinned_bytes = cum_bytes;
        }
    }

    auto & tel = argus_telemetry_state();
    tel.ram_total_layers.store(n_ordered, std::memory_order_relaxed);
    tel.ram_total_bytes.store(total_model_bytes, std::memory_order_relaxed);

    if (prev_k < 0) {
        const int fd = argus_moe_open_gguf_fd();
        for (int rank = target_k; rank < n_ordered; ++rank) {
            for (ggml_tensor * t : moe_layers[moe_pin_order[rank]].tensors) { argus_moe_drop_tensor_pages(t, fd); }
        }
        if (fd >= 0) { close(fd); }
        for (int rank = 0; rank < target_k; ++rank) { warm_layer_active_pages(moe_pin_order[rank]); }
        moe_pinned_layers.store(target_k, std::memory_order_relaxed);
        tel.ram_pinned_layers.store(target_k, std::memory_order_relaxed);
        tel.ram_pinned_bytes.store(pinned_bytes, std::memory_order_relaxed);
        std::fprintf(stderr,
                     "ARGUS Dynamic RAM: %d/%d MoE layers active in RAM (%.1f / %.1f MiB%s), MemAvailable=%.1f MiB (reserve=%.1f MiB)\n",
                     target_k, n_ordered, pinned_bytes / 1048576.0, total_model_bytes / 1048576.0,
                     tel.ram_loop_prioritized.load(std::memory_order_relaxed) ? ", loop-core prioritized" : "",
                     avail / 1048576.0, reserve / 1048576.0);
        return;
    }

    constexpr size_t hysteresis_bytes = 512ULL << 20;
    if (target_k < prev_k) {
        const bool real_pressure = force || avail < reserve || (prev_k - target_k >= 3) ||
                                   (usable + hysteresis_bytes < prev_pinned_bytes);
        if (real_pressure) {
            const int fd = argus_moe_open_gguf_fd();
            for (int rank = target_k; rank < prev_k; ++rank) {
                for (ggml_tensor * t : moe_layers[moe_pin_order[rank]].tensors) { argus_moe_drop_tensor_pages(t, fd); }
            }
            if (fd >= 0) { close(fd); }
            moe_pinned_layers.store(target_k, std::memory_order_relaxed);
            tel.ram_pinned_layers.store(target_k, std::memory_order_relaxed);
            tel.ram_pinned_bytes.store(pinned_bytes, std::memory_order_relaxed);
            std::fprintf(stderr,
                         "ARGUS Dynamic RAM: yielded %d layers -> %d/%d in RAM (%.1f MiB, MemAvailable=%.1f MiB)\n",
                         prev_k - target_k, target_k, n_ordered, pinned_bytes / 1048576.0, avail / 1048576.0);
        }
    } else if (target_k > prev_k) {
        const bool has_deadband = force || (target_k - prev_k >= 2) ||
                                  (usable >= prev_plus_one_bytes + hysteresis_bytes);
        if (has_deadband) {
            for (int rank = prev_k; rank < target_k; ++rank) { warm_layer_active_pages(moe_pin_order[rank]); }
            moe_pinned_layers.store(target_k, std::memory_order_relaxed);
            tel.ram_pinned_layers.store(target_k, std::memory_order_relaxed);
            tel.ram_pinned_bytes.store(pinned_bytes, std::memory_order_relaxed);
            std::fprintf(stderr,
                         "ARGUS Dynamic RAM: expanded +%d layers -> %d/%d in RAM (%.1f MiB, MemAvailable=%.1f MiB)\n",
                         target_k - prev_k, target_k, n_ordered, pinned_bytes / 1048576.0, avail / 1048576.0);
        }
    }
#else
    (void) force;
#endif
}

struct DynamicRamWatchdog {
    std::mutex m;
    std::condition_variable cv;
    std::thread worker;
    bool running = false;
    bool stop = false;

    void start() {
#ifdef __linux__
        std::lock_guard<std::mutex> lk(m);
        if (running) { return; }
        running = true;
        worker = std::thread([this]() {
            std::unique_lock<std::mutex> wlk(m);
            while (!cv.wait_for(wlk, std::chrono::milliseconds(1500), [this]() { return stop; })) {
                wlk.unlock();
                if (moe_is_file_mapped && moe_pinned_layers.load(std::memory_order_relaxed) >= 0) {
                    const bool busy = active_decodes.load(std::memory_order_relaxed) > 0;
                    if (!busy || query_mem_available_bytes() < (cached_ram_reserve_bytes.load(std::memory_order_relaxed) * 3) / 4) {
                        std::unique_lock<std::mutex> mlk(moe_lock, std::try_to_lock);
                        if (mlk.owns_lock()) { rebalance_ram_locked(false); }
                    }
                }
                wlk.lock();
            }
        });
#endif
    }

    ~DynamicRamWatchdog() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) { worker.join(); }
    }
} ram_watchdog;
} // namespace

void argus_moe_advise_range(void * ptr, size_t len, bool willneed, bool cold,
                            bool random_access, bool normal_access, bool seq_access) {
#ifdef __linux__
    if (!ptr || len == 0) { return; }
    static const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    if (random_access || normal_access || seq_access || willneed) {
        const uintptr_t beg = raw & ~(page_sz - 1);
        const uintptr_t end = (raw + len + page_sz - 1) & ~(page_sz - 1);
        if (end > beg) {
            void * aligned_ptr = reinterpret_cast<void *>(beg);
            const size_t aligned_len = end - beg;
            if (normal_access) { (void) posix_madvise(aligned_ptr, aligned_len, POSIX_MADV_NORMAL); }
            if (seq_access)    { (void) posix_madvise(aligned_ptr, aligned_len, POSIX_MADV_SEQUENTIAL); }
            if (random_access) { (void) posix_madvise(aligned_ptr, aligned_len, POSIX_MADV_RANDOM); }
            if (willneed)      { (void) posix_madvise(aligned_ptr, aligned_len, POSIX_MADV_WILLNEED); }
        }
    }
    if (cold) {
        const uintptr_t beg_in = (raw + page_sz - 1) & ~(page_sz - 1);
        const uintptr_t end_in = (raw + len) & ~(page_sz - 1);
        if (end_in > beg_in) {
            (void) madvise(reinterpret_cast<void *>(beg_in), end_in - beg_in, MADV_COLD);
        }
    }
#else
    (void) ptr; (void) len; (void) willneed; (void) cold; (void) random_access; (void) normal_access; (void) seq_access;
#endif
}

void argus_moe_drop_tensor_pages(const ggml_tensor * t, int gguf_fd) {
#ifdef __linux__
    if (!t || !t->data) { return; }
    static const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t raw = reinterpret_cast<uintptr_t>(t->data);
    const size_t len = ggml_nbytes(t);
    const uintptr_t beg = (raw + page_sz - 1) & ~(page_sz - 1);
    const uintptr_t end = (raw + len) & ~(page_sz - 1);
    if (end <= beg) { return; }
    (void) madvise(reinterpret_cast<void *>(beg), end - beg, MADV_DONTNEED);
    if (gguf_fd >= 0 && beg >= moe_vma_start && end <= moe_vma_end) {
        const off_t f_off = moe_vma_off + static_cast<off_t>(beg - moe_vma_start);
        (void) posix_fadvise(gguf_fd, f_off, static_cast<off_t>(end - beg), POSIX_FADV_DONTNEED);
    }
#else
    (void) t; (void) gguf_fd;
#endif
}

void argus_moe_reclaim_tensor_pages(const ggml_tensor * t) {
#ifdef __linux__
    if (!t || !t->data) { return; }
    static const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t raw = reinterpret_cast<uintptr_t>(t->data);
    const size_t len = ggml_nbytes(t);
    const uintptr_t beg = (raw + page_sz - 1) & ~(page_sz - 1);
    const uintptr_t end = (raw + len) & ~(page_sz - 1);
    if (end <= beg) { return; }
    uintptr_t s = 0, e = 0;
    off_t off = 0;
    std::string path;
    // Strictly require a regular file-backed VMA (never MADV_DONTNEED anonymous RAM!).
    if (!find_regular_file_vma(t->data, s, e, off, path) || beg < s || end > e) { return; }
    (void) madvise(reinterpret_cast<void *>(beg), end - beg, MADV_DONTNEED);
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        const off_t f_off = off + static_cast<off_t>(beg - s);
        (void) posix_fadvise(fd, f_off, static_cast<off_t>(end - beg), POSIX_FADV_DONTNEED);
        close(fd);
    }
#else
    (void) t;
#endif
}

bool argus_moe_is_file_mapped() { return moe_is_file_mapped; }
bool argus_moe_was_random_advised() { return moe_was_random_advised; }
int argus_moe_active_layer_count() { return moe_total_layers; }
size_t argus_moe_total_host_bytes() {
    return argus_telemetry_state().ram_total_bytes.load(std::memory_order_relaxed);
}

bool argus_moe_is_layer_overflow(int physical_layer) {
    const int pinned_k = moe_pinned_layers.load(std::memory_order_relaxed);
    if (!moe_is_file_mapped || pinned_k < 0 || physical_layer < 0) { return false; }
    std::lock_guard<std::mutex> guard(moe_lock);
    const auto it = phys_to_pin_rank.find(physical_layer);
    return it != phys_to_pin_rank.end() ? (it->second >= pinned_k) : (physical_layer >= pinned_k);
}

int argus_moe_open_gguf_fd() {
#ifdef __linux__
    return !moe_vma_path.empty() ? open(moe_vma_path.c_str(), O_RDONLY) : -1;
#else
    return -1;
#endif
}

void argus_dynamic_ram_rebalance(bool force) {
    if (!moe_is_file_mapped) { return; }
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const int64_t prev_ms = last_rebalance_ms.load(std::memory_order_relaxed);
    if (!force && (now_ms - prev_ms) < 500) { return; }
    last_rebalance_ms.store(now_ms, std::memory_order_relaxed);
    std::lock_guard<std::mutex> guard(moe_lock);
    rebalance_ram_locked(force);
}

ArgusDecodeScope::ArgusDecodeScope(uint32_t n_tokens) {
    if (active_decodes.fetch_add(1, std::memory_order_acq_rel) == 0) {
        argus_dynamic_ram_rebalance(false);
    }
#ifdef __linux__
    const int k = moe_pinned_layers.load(std::memory_order_relaxed);
    if (n_tokens >= 32 && moe_is_file_mapped && k >= 0) {
        std::lock_guard<std::mutex> guard(moe_lock);
        const int n_ord = static_cast<int>(moe_pin_order.size());
        for (int rank = k; rank < std::min(n_ord, k + 2); ++rank) {
            argus_expert_cache_prefetch(moe_layers[moe_pin_order[rank]].tensors);
        }
    }
#else
    (void) n_tokens;
#endif
}

ArgusDecodeScope::~ArgusDecodeScope() {
    active_decodes.fetch_sub(1, std::memory_order_acq_rel);
}

void argus_expert_cache_prepare_p3() {
#ifdef __linux__
    const int k = moe_pinned_layers.load(std::memory_order_relaxed);
    if (!moe_is_file_mapped || k < 0) { return; }
    std::lock_guard<std::mutex> guard(moe_lock);
    const int n_ord = static_cast<int>(moe_pin_order.size());
    if (k >= n_ord) { return; }
    if (k + 2 < n_ord) {
        const int fd = argus_moe_open_gguf_fd();
        for (int rank = k + 2; rank < n_ord; ++rank) {
            for (ggml_tensor * t : moe_layers[moe_pin_order[rank]].tensors) { argus_moe_drop_tensor_pages(t, fd); }
        }
        if (fd >= 0) { close(fd); }
    }
    for (int rank = k; rank < std::min(n_ord, k + 2); ++rank) {
        argus_expert_cache_prefetch(moe_layers[moe_pin_order[rank]].tensors);
    }
#endif
}

void argus_moe_init_host_experts(const ArgusNamedTensors & model_tensors, int n_layer,
                                 int loop_start, int loop_end, int loop_count) {
    const ArgusConfig cfg = argus_active_config();
    cached_dynamic_ram.store(cfg.dynamic_ram, std::memory_order_relaxed);
    const size_t eff_ram_reserve = argus_probe_host_memory().dynamic_os_reserve_bytes(
        cfg.ram_reserve_explicit ? cfg.ram_reserve_bytes : 0);
    cached_ram_reserve_bytes.store(eff_ram_reserve, std::memory_order_relaxed);
    bool start_watchdog = false;
    {
        std::lock_guard<std::mutex> guard(moe_lock);
        const int max_il = std::min(n_layer, max_moe_layers);
        moe_pin_order.clear();
        phys_to_pin_rank.clear();
        moe_pinned_layers.store(-1, std::memory_order_relaxed);

        const bool has_loop = loop_count > 1 && loop_start >= 0 && loop_end > loop_start;
        argus_telemetry_state().ram_loop_prioritized.store(has_loop, std::memory_order_relaxed);

        const void * sample_host_ptr = nullptr;
        ggml_backend_buffer_t sample_buf = nullptr;
        int active_slots = 0;
        bool has_any_moe_exps = false;
        for (int il = 0; il < max_il; ++il) {
            if (!argus_layer_experts(model_tensors, il).empty()) {
                has_any_moe_exps = true;
                break;
            }
        }
        for (int il = 0; il < max_il; ++il) {
            MoeLayerState & st = moe_layers[il];
            st = MoeLayerState{};
            st.phys_layer = il;
            st.exec_weight = (has_loop && il >= loop_start && il < loop_end) ? loop_count : 1;
            if (has_any_moe_exps) {
                st.tensors = argus_layer_experts(model_tensors, il);
            } else {
                // Generalized host-weight tracking for Dense & Hybrid-Dense partial/CPU-offloaded layers.
                const std::string prefix = "blk." + std::to_string(il) + ".";
                for (const auto & [name, t] : model_tensors) {
                    if (!t || !t->data) { continue; }
                    if (name.find("per_layer_token_embd") != std::string::npos) { continue; }
                    if (name.compare(0, prefix.size(), prefix) != 0) { continue; }
                    const bool is_host_buf = !t->buffer || ggml_backend_buffer_is_host(t->buffer)
                        || std::strcmp(ggml_backend_buffer_name(t->buffer), "CPU_REPACK") == 0;
                    if (is_host_buf) {
                        st.tensors.push_back(t);
                    }
                }
            }
            for (ggml_tensor * t : st.tensors) {
                if (t && t->data) {
                    st.total_bytes += ggml_nbytes(t);
                    if (t->ne[2] > 1) {
                        st.n_experts = std::max(st.n_experts, static_cast<int>(t->ne[2]));
                    }
                    if (!sample_host_ptr && (!has_any_moe_exps || t->ne[2] > 1)) {
                        sample_host_ptr = t->data;
                        sample_buf = t->buffer;
                    }
                }
            }
            if (st.total_bytes > 0) {
                moe_pin_order.push_back(il);
                ++active_slots;
            }
        }
        moe_total_layers = active_slots;

        // Priority sort: hot loop-core layers (exec_weight > 1) first, then physical order.
        std::stable_sort(moe_pin_order.begin(), moe_pin_order.end(), [](int a, int b) {
            if (moe_layers[a].exec_weight != moe_layers[b].exec_weight) {
                return moe_layers[a].exec_weight > moe_layers[b].exec_weight;
            }
            return moe_layers[a].phys_layer < moe_layers[b].phys_layer;
        });
        for (size_t rank = 0; rank < moe_pin_order.size(); ++rank) {
            phys_to_pin_rank[moe_layers[moe_pin_order[rank]].phys_layer] = static_cast<int>(rank);
        }

        moe_is_file_mapped = sample_host_ptr ? is_regular_file_vma(sample_host_ptr) : false;
        if (!moe_is_file_mapped && sample_buf != nullptr) {
            size_t count = 0, repack_count = 0, total_bytes = 0;
            for (int il : moe_pin_order) {
                count += moe_layers[il].tensors.size();
                total_bytes += moe_layers[il].total_bytes;
                for (ggml_tensor * t : moe_layers[il].tensors) {
                    if (t && t->buffer && std::strcmp(ggml_backend_buffer_name(t->buffer), "CPU_REPACK") == 0) {
                        repack_count += 1;
                    }
                }
            }
            moe_was_random_advised = false;
            auto & tel = argus_telemetry_state();
            tel.ram_total_layers.store(active_slots, std::memory_order_relaxed);
            tel.ram_pinned_layers.store(active_slots, std::memory_order_relaxed);
            tel.ram_total_bytes.store(total_bytes, std::memory_order_relaxed);
            tel.ram_pinned_bytes.store(total_bytes, std::memory_order_relaxed);
            if (count > 0) {
                if (repack_count == count) {
                    std::fprintf(stderr, "ARGUS Hetero Mem: %zu host expert tensors resident in active RAM (%.1f MiB, buffer=CPU_REPACK, zero SSD faults)\n",
                                 count, total_bytes / 1048576.0);
                } else if (repack_count > 0) {
                    std::fprintf(stderr, "ARGUS Hetero Mem: %zu host expert tensors resident in active RAM (%.1f MiB, buffer=CPU_REPACK(%zu/%zu)+CPU, zero SSD faults)\n",
                                 count, total_bytes / 1048576.0, repack_count, count);
                } else {
                    std::fprintf(stderr, "ARGUS Hetero Mem: %zu host expert tensors resident in active RAM (%.1f MiB, buffer=%s, zero SSD faults)\n",
                                 count, total_bytes / 1048576.0, ggml_backend_buffer_name(sample_buf));
                }
            }
            return;
        }
        if (sample_host_ptr && moe_is_file_mapped) {
            reclaim_non_host_gguf_pages(model_tensors, max_il, sample_host_ptr);
        }
        if (!cfg.madv_random) {
            const bool use_seq = (cfg.mmap_policy == 2);
            size_t count = 0, total_bytes = 0;
            for (int il : moe_pin_order) {
                for (ggml_tensor * t : moe_layers[il].tensors) {
                    if (t && t->data) {
                        const size_t nbytes = ggml_nbytes(t);
                        argus_moe_advise_range(t->data, nbytes, false, false, false, !use_seq, use_seq);
                        ++count;
                        total_bytes += nbytes;
                    }
                }
            }
            moe_was_random_advised = false;
            if (count > 0) {
                std::fprintf(stderr, "ARGUS MoE: %s applied to %zu host expert tensors (%.1f MiB)\n",
                             use_seq ? "MADV_SEQUENTIAL" : "MADV_NORMAL", count, total_bytes / 1048576.0);
            }
            rebalance_ram_locked(true);
            start_watchdog = cfg.dynamic_ram && moe_is_file_mapped;
        } else {
            size_t count = 0, total_bytes = 0;
            for (int il : moe_pin_order) {
                for (ggml_tensor * t : moe_layers[il].tensors) {
                    if (!t || !t->data) { continue; }
                    const size_t nbytes = ggml_nbytes(t);
                    argus_moe_advise_range(t->data, nbytes, false, false, true, false);
                    ++count;
                    total_bytes += nbytes;
                }
            }
            if (count > 0) {
                moe_was_random_advised = true;
                std::fprintf(stderr, "ARGUS MoE: MADV_RANDOM applied to %zu host expert tensors (%.1f MiB)\n",
                             count, total_bytes / 1048576.0);
            }
            rebalance_ram_locked(true);
            start_watchdog = cfg.dynamic_ram && moe_is_file_mapped;
        }
    }
    if (start_watchdog) { ram_watchdog.start(); }
}

ArgusMoeLayerResidency argus_moe_layer_residency(int il) {
    ArgusMoeLayerResidency res{};
    if (il < 0 || il >= max_moe_layers) { return res; }
    std::lock_guard<std::mutex> guard(moe_lock);
#ifdef __linux__
    static const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    std::vector<unsigned char> vec;
    for (ggml_tensor * t : moe_layers[il].tensors) {
        if (!t || !t->data) { continue; }
        const size_t len = ggml_nbytes(t);
        res.total_bytes += len;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(t->data);
        const uintptr_t beg = raw & ~(page_sz - 1);
        const uintptr_t end = (raw + len + page_sz - 1) & ~(page_sz - 1);
        const size_t npages = (end - beg) / page_sz;
        if (npages == 0) { continue; }
        vec.assign(npages, 0);
        if (mincore(reinterpret_cast<void *>(beg), end - beg, vec.data()) == 0) {
            size_t in_ram = 0;
            for (unsigned char v : vec) { if (v & 1) { ++in_ram; } }
            res.total_pages += npages;
            res.resident_pages += in_ram;
            res.resident_bytes += in_ram * page_sz;
        }
    }
#endif
    return res;
}

ArgusMoeLayerResidency argus_moe_probe_avg_residency() {
    ArgusMoeLayerResidency agg{};
    std::vector<int> sample_layers;
    {
        std::lock_guard<std::mutex> guard(moe_lock);
        const int n = static_cast<int>(moe_pin_order.size());
        if (n <= 0) { return agg; }
        const int probes[4] = {0, n / 3, (2 * n) / 3, n - 1};
        int last = -1;
        for (int idx : probes) {
            if (idx <= last || idx >= n) { continue; }
            last = idx;
            sample_layers.push_back(moe_pin_order[idx]);
        }
    }
    for (int il : sample_layers) {
        const ArgusMoeLayerResidency r = argus_moe_layer_residency(il);
        agg.total_bytes += r.total_bytes;
        agg.resident_bytes += r.resident_bytes;
        agg.total_pages += r.total_pages;
        agg.resident_pages += r.resident_pages;
    }
    return agg;
}
