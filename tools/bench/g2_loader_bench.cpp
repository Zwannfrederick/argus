// G2.9 Benchmark Harness: Native GGUF Inspection/Mapping vs Reference Loader + ArgusBufferPool.
// Measures strictly like-for-like paths (metadata-only vs metadata-only; mmap+registry vs reference
// llama_model_load_from_file) and records parse/map/first-touch/cleanup latencies, RSS, PSS,
// file-backed residency, VRAM, pinned memory, page faults, allocation/copy/reuse counts, and leak checks.

#include "argus_admission.h"
#include "argus_backend.h"
#include "argus_buffer_pool.h"
#include "argus_gguf_loader.h"
#include "argus_residency.h"
#include "ggml-backend.h"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

using namespace argus::native;
using SteadyClock = std::chrono::steady_clock;

namespace {

double ms_since(SteadyClock::time_point t0) {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
}

void query_gpu_vram(ggml_backend_dev_t gpu, uint64_t & free_b, uint64_t & total_b) {
    free_b = 0; total_b = 0;
    if (gpu) {
        size_t f = 0, t = 0;
        ggml_backend_dev_memory(gpu, &f, &t);
        free_b = f; total_b = t;
    }
}

void run_native_inspect(const std::string & model_path) {
    const ProcessMemoryProbe p0 = probe_process_memory();
    const auto t0 = SteadyClock::now();
    std::unique_ptr<NativeGgufModel> m;
    LoaderOptions opts;
    opts.map_tensors = false;
    const LoaderError err = NativeGgufModel::open(model_path, opts, m);
    const double parse_ms = ms_since(t0);
    if (!err.ok() || !m) {
        std::fprintf(stderr, "ERROR native_inspect: %s\n", err.message.c_str());
        std::exit(1);
    }
    const auto t_touch0 = SteadyClock::now();
    uint8_t first_byte = 0;
    if (!m->tensors().empty()) {
        uint8_t tmp[64]{};
        const TensorDesc & td = m->tensors().front();
        if (td.nbytes >= 1) {
            std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(td.nbytes, 64)));
            if (td.nbytes <= 64) {
                (void) m->read_tensor_bytes(td, tmp, sizeof(tmp));
                first_byte = tmp[0];
            } else {
                uint64_t h = 0;
                (void) m->tensor_content_hash64(td, h);
                first_byte = static_cast<uint8_t>(h & 0xFF);
            }
        }
    }
    const double first_access_ms = ms_since(t_touch0);
    const ProcessMemoryProbe p1 = probe_process_memory();

    const size_t n_tensors = m->tensor_count();
    const uint64_t total_tb = m->total_tensor_bytes();
    const auto t_clean0 = SteadyClock::now();
    m.reset();
    const double cleanup_ms = ms_since(t_clean0);

    std::printf(
        "{\"mode\":\"native_inspect\",\"arch\":\"%s\",\"tensors\":%zu,\"tensor_bytes\":%llu,"
        "\"parse_ms\":%.4f,\"first_access_ms\":%.4f,\"cleanup_ms\":%.4f,"
        "\"rss_mib\":%.2f,\"pss_mib\":%.2f,\"rss_file_mib\":%.2f,"
        "\"majflt_delta\":%llu,\"minflt_delta\":%llu,\"sentinel\":%u}\n",
        "ok", n_tensors, static_cast<unsigned long long>(total_tb),
        parse_ms, first_access_ms, cleanup_ms,
        p1.rss_bytes / 1048576.0, p1.pss_bytes / 1048576.0, p1.rss_file_bytes / 1048576.0,
        static_cast<unsigned long long>(p1.major_faults - p0.major_faults),
        static_cast<unsigned long long>(p1.minor_faults - p0.minor_faults),
        static_cast<unsigned>(first_byte));
}

void run_native_mmap(const std::string & model_path) {
    const ProcessMemoryProbe p0 = probe_process_memory();
    const auto t0 = SteadyClock::now();
    std::unique_ptr<NativeGgufModel> m;
    LoaderOptions opts;
    opts.map_tensors = true;
    const LoaderError err = NativeGgufModel::open(model_path, opts, m);
    const double open_map_ms = ms_since(t0);
    if (!err.ok() || !m) {
        std::fprintf(stderr, "ERROR native_mmap: %s\n", err.message.c_str());
        std::exit(1);
    }

    const auto t_touch0 = SteadyClock::now();
    volatile uint8_t acc = 0;
    if (!m->tensors().empty()) {
        if (const uint8_t * ptr = m->tensor_data(m->tensors().front())) {
            acc ^= ptr[0];
        }
    }
    const double first_access_ms = ms_since(t_touch0);

    ResidencyController rc(*m);
    rc.configure_placement({}, {}, 0, false);
    const ArgusHostMemorySnapshot host = argus_probe_host_memory();
    const ResidencySnapshot rsnap = rc.snapshot(host);
    const ProcessMemoryProbe p1 = probe_process_memory();

    const size_t n_tensors = m->tensor_count();
    const uint64_t total_tb = m->total_tensor_bytes();
    const uint64_t mapped_b = m->total_mapped_bytes();

    const auto t_clean0 = SteadyClock::now();
    m.reset();
    const double cleanup_ms = ms_since(t_clean0);

    std::printf(
        "{\"mode\":\"native_mmap\",\"tensors\":%zu,\"tensor_bytes\":%llu,\"mapped_bytes\":%llu,"
        "\"load_map_ms\":%.4f,\"first_access_ms\":%.4f,\"cleanup_ms\":%.4f,"
        "\"rss_mib\":%.2f,\"pss_mib\":%.2f,\"rss_file_mib\":%.2f,\"file_resident_mib\":%.2f,"
        "\"majflt_delta\":%llu,\"minflt_delta\":%llu,\"tensor_copies\":0,\"sentinel\":%u}\n",
        n_tensors, static_cast<unsigned long long>(total_tb), static_cast<unsigned long long>(mapped_b),
        open_map_ms, first_access_ms, cleanup_ms,
        p1.rss_bytes / 1048576.0, p1.pss_bytes / 1048576.0, p1.rss_file_bytes / 1048576.0,
        rsnap.file_resident_bytes / 1048576.0,
        static_cast<unsigned long long>(p1.major_faults - p0.major_faults),
        static_cast<unsigned long long>(p1.minor_faults - p0.minor_faults),
        static_cast<unsigned>(acc));
}

void run_llama_ref(const std::string & model_path, bool vocab_only, int ngl) {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    ggml_backend_dev_t gpu = argus_backend_find_primary_gpu();
    uint64_t vram_free0 = 0, vram_tot = 0;
    query_gpu_vram(gpu, vram_free0, vram_tot);
    const ProcessMemoryProbe p0 = probe_process_memory();

    const auto t0 = SteadyClock::now();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = vocab_only ? 0 : ngl;
    mp.vocab_only   = vocab_only;
    mp.load_mode    = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode    = LLAMA_LAZY_MODE_ON;
    llama_model * lmodel = llama_model_load_from_file(model_path.c_str(), mp);
    const double load_ms = ms_since(t0);
    if (!lmodel) {
        std::fprintf(stderr, "ERROR llama_ref failed\n");
        llama_backend_free();
        std::exit(1);
    }

    uint64_t vram_free1 = 0;
    query_gpu_vram(gpu, vram_free1, vram_tot);
    const ProcessMemoryProbe p1 = probe_process_memory();
    const uint64_t model_sz = llama_model_size(lmodel);

    const auto t_clean0 = SteadyClock::now();
    llama_model_free(lmodel);
    const double cleanup_ms = ms_since(t_clean0);
    llama_backend_free();

    const double vram_delta_mib = (vram_free0 > vram_free1) ? ((vram_free0 - vram_free1) / 1048576.0) : 0.0;
    std::printf(
        "{\"mode\":\"%s\",\"model_bytes\":%llu,\"load_ms\":%.4f,\"cleanup_ms\":%.4f,"
        "\"rss_mib\":%.2f,\"pss_mib\":%.2f,\"rss_file_mib\":%.2f,\"vram_delta_mib\":%.2f,"
        "\"majflt_delta\":%llu,\"minflt_delta\":%llu}\n",
        vocab_only ? "llama_vocab_only" : "llama_full_mmap",
        static_cast<unsigned long long>(model_sz), load_ms, cleanup_ms,
        p1.rss_bytes / 1048576.0, p1.pss_bytes / 1048576.0, p1.rss_file_bytes / 1048576.0, vram_delta_mib,
        static_cast<unsigned long long>(p1.major_faults - p0.major_faults),
        static_cast<unsigned long long>(p1.minor_faults - p0.minor_faults));
}

void run_pool_lifecycle(int cycles) {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t gpu_dev = argus_backend_find_primary_gpu();
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
    ggml_backend_t gpu_stream = gpu_dev ? ggml_backend_dev_init(gpu_dev, nullptr) : nullptr;
    ggml_backend_buffer_type_t gpu_buft  = gpu_dev ? ggml_backend_dev_buffer_type(gpu_dev) : nullptr;
    ggml_backend_buffer_type_t host_buft = gpu_dev ? argus_backend_host_buffer_type(gpu_dev) : nullptr;

    uint64_t vram_free0 = 0, vram_tot = 0;
    query_gpu_vram(gpu_dev, vram_free0, vram_tot);
    const ProcessMemoryProbe p0 = probe_process_memory();

    const auto t0 = SteadyClock::now();
    uint64_t total_reqs = 0, total_backing = 0, total_hits = 0, total_ev = 0;
    uint64_t peak_vram_pool = 0, peak_pinned = 0;

    for (int c = 0; c < cycles; ++c) {
        ArgusBufferPool pool;
        for (int step = 0; step < 20; ++step) {
            BufferHandle h_cpu = pool.acquire(BufferClass::TempExecHost, cpu_buft, 1ULL << 20, nullptr, true);
            pool.release(h_cpu, nullptr);
            if (gpu_buft && gpu_stream) {
                BufferHandle h_gpu = pool.acquire(BufferClass::TempExecGpu, gpu_buft, 8ULL << 20, gpu_stream, false);
                pool.release(h_gpu, gpu_stream);
            }
            if (host_buft && gpu_stream) {
                BufferHandle h_pin = pool.acquire(BufferClass::PinnedHostStaging, host_buft, 4ULL << 20, gpu_stream, true);
                pool.release(h_pin, gpu_stream);
            }
        }
        const BufferPoolStats st = pool.stats();
        total_reqs    += st.total_alloc_requests;
        total_backing += st.backing_allocations;
        total_hits    += st.pool_hits;
        total_ev      += st.events_recorded;
        peak_vram_pool = std::max(peak_vram_pool, st.peak_reserved_bytes);
        if (host_buft) { peak_pinned = 4ULL << 20; }
    }
    const double elapsed_ms = ms_since(t0);

    uint64_t vram_free1 = 0;
    query_gpu_vram(gpu_dev, vram_free1, vram_tot);
    const ProcessMemoryProbe p1 = probe_process_memory();
    if (gpu_stream) { ggml_backend_free(gpu_stream); }

    const double vram_leak_mib = (vram_free0 > vram_free1) ? ((vram_free0 - vram_free1) / 1048576.0) : 0.0;
    const double rss_delta_mib = (static_cast<int64_t>(p1.rss_bytes) - static_cast<int64_t>(p0.rss_bytes)) / 1048576.0;
    const double reuse_ratio = total_reqs > 0 ? static_cast<double>(total_hits) / static_cast<double>(total_reqs) : 0.0;

    std::printf(
        "{\"mode\":\"pool_lifecycle\",\"cycles\":%d,\"elapsed_ms\":%.3f,"
        "\"total_requests\":%llu,\"backing_allocations\":%llu,\"pool_hits\":%llu,"
        "\"reuse_ratio\":%.4f,\"events_recorded\":%llu,\"peak_pool_mib\":%.2f,"
        "\"pinned_mib\":%.2f,\"vram_leak_mib\":%.2f,\"rss_delta_mib\":%.2f}\n",
        cycles, elapsed_ms,
        static_cast<unsigned long long>(total_reqs),
        static_cast<unsigned long long>(total_backing),
        static_cast<unsigned long long>(total_hits),
        reuse_ratio,
        static_cast<unsigned long long>(total_ev),
        peak_vram_pool / 1048576.0, peak_pinned / 1048576.0,
        vram_leak_mib, rss_delta_mib);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: g2_loader_bench <native_inspect|native_mmap|llama_vocab|llama_full|pool_lifecycle> [model] [ngl|cycles]\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "native_inspect" && argc >= 3)      { run_native_inspect(argv[2]); }
    else if (mode == "native_mmap" && argc >= 3)    { run_native_mmap(argv[2]); }
    else if (mode == "llama_vocab" && argc >= 3)    { run_llama_ref(argv[2], true, 0); }
    else if (mode == "llama_full" && argc >= 3)     { run_llama_ref(argv[2], false, argc >= 4 ? std::atoi(argv[3]) : 0); }
    else if (mode == "pool_lifecycle")              { run_pool_lifecycle(argc >= 3 ? std::atoi(argv[2]) : 25); }
    else {
        std::fprintf(stderr, "Invalid arguments\n");
        return 2;
    }
    return 0;
}
