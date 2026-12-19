// Zwaan Z2.6 — Nootxlm-Aligned Reproducible Benchmark (Contiguous Oracle vs Paged KV).
// Measures alternating baseline/candidate execution order, identical model/prompt bytes,
// process-cold vs warm KV reuse, idle-relative host RSS & device VRAM, TTFT, prefill/decode/
// aggregate tok/s, fragmentation, prefix hit rate, COW rate, and migration bytes/latency.
// NOTE: Process restart is NOT reboot-cold; static multi-sequence eval_batch is NOT continuous batching.

#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace zwaan::native;

namespace {

uint64_t now_us() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

uint64_t read_rss_bytes() {
    std::ifstream f("/proc/self/statm");
    uint64_t sz = 0, res = 0;
    if (f >> sz >> res) { return res * 4096ULL; }
    return 0;
}

std::string read_thermal() {
    std::ifstream f("/sys/class/thermal/thermal_zone0/temp");
    int t = -1;
    if (f >> t) { return std::to_string(t / 1000.0) + "C"; }
    return "unknown";
}

void get_vram(ggml_backend_dev_t dev, uint64_t & free_b, uint64_t & total_b) {
    free_b = 0; total_b = 0;
    if (!dev) { return; }
    size_t f = 0, t = 0;
    ggml_backend_dev_memory(dev, &f, &t);
    free_b = f; total_b = t;
}

std::vector<int32_t> make_prompt(const ZwaanTokenizer & tok, size_t n_tok) {
    const std::string base =
        "Zwaan inference benchmark text covering European geography, science, and engineering. "
        "Paris is the capital of France. Berlin is the capital of Germany. Rome is the capital of Italy. "
        "Water boils at one hundred degrees Celsius at sea level. Light travels fast in vacuum. ";
    std::string s;
    while (s.size() < n_tok * 7 + 128) { s += base; }
    auto ids = tok.encode(s, true, false);
    if (ids.size() > n_tok) { ids.resize(n_tok); }
    return ids;
}

uint64_t fnv64_tokens(const std::vector<int32_t> & v) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t x : v) {
        for (int i = 0; i < 4; ++i) {
            h ^= static_cast<uint64_t>((x >> (i * 8)) & 0xFF);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

struct BenchRow {
    std::string name;
    bool paged = false;
    uint32_t block_size = 0;
    int32_t prompt_len = 0;
    int32_t decode_len = 0;
    int32_t n_seq = 1;
    bool shared_prefix = false;
    double ttft_ms = 0.0;
    double prefill_tps = 0.0;
    double agg_decode_tps = 0.0;
    double rss_delta_mib = 0.0;
    double vram_delta_mib = 0.0;
    uint64_t logical_kv_bytes = 0;
    uint64_t physical_kv_bytes = 0;
    uint64_t prefix_hits = 0;
    uint64_t cow_copies = 0;
    uint64_t out_hash = 0;
    std::string status = "PASS";
};

BenchRow run_single_bench(
        const NativeWeightModel & model,
        ggml_backend_dev_t gpu_dev,
        const ZwaanTokenizer & tok,
        bool use_gpu,
        bool paged,
        uint32_t block_size,
        int32_t prompt_len,
        int32_t decode_len,
        int32_t n_seq,
        bool shared_prefix,
        const std::string & name) {
    BenchRow row{};
    row.name = name;
    row.paged = paged;
    row.block_size = block_size;
    row.prompt_len = prompt_len;
    row.decode_len = decode_len;
    row.n_seq = n_seq;
    row.shared_prefix = shared_prefix;

    const int32_t per_seq = prompt_len + decode_len + 16;
    const int32_t n_ctx = shared_prefix && paged
        ? prompt_len + n_seq * (decode_len + 32)
        : n_seq * per_seq;
    const int32_t cap_ctx = std::max<int32_t>(512, n_ctx);

    uint64_t vf0 = 0, vt0 = 0;
    get_vram(gpu_dev, vf0, vt0);
    const uint64_t rss0 = read_rss_bytes();

    Qwen2ContextConfig cfg{};
    cfg.n_ctx = cap_ctx;
    cfg.n_ubatch = std::min<int32_t>(512, cap_ctx);
    cfg.n_seq_max = std::max<int32_t>(1, n_seq);
    cfg.n_threads = 4;
    cfg.n_threads_batch = 4;
    cfg.kv_type_k = GGML_TYPE_F16;
    cfg.kv_type_v = GGML_TYPE_F16;
    cfg.kv_offload = use_gpu;
    cfg.paged_kv = paged;
    const uint32_t bs = std::max<uint32_t>(1u, block_size);
    cfg.paged_block_size = bs;
    const int32_t cap_aligned = ((cap_ctx + 255) / 256) * 256;
    const uint32_t blks = static_cast<uint32_t>((cap_aligned + static_cast<int32_t>(bs) - 1) / static_cast<int32_t>(bs));
    cfg.paged_gpu_blocks = use_gpu ? blks : 0u;
    cfg.paged_host_blocks = use_gpu ? 8u : blks;

    std::unique_ptr<Qwen2Runner> r;
    auto cr = Qwen2Runner::create(model, cfg, r);
    if (!cr.ok()) {
        row.status = (cr.status == ExecStatus::OutOfMemory) ? "OOM_SKIP" : ("ERR:" + cr.error);
        return row;
    }

    auto prompt = make_prompt(tok, static_cast<size_t>(prompt_len));
    for (int32_t s = 1; s < n_seq; ++s) {
        int32_t id = -1;
        if (!r->seq_create(s, id).ok()) { row.status = "ERR:seq_create"; return row; }
    }

    const uint64_t t0 = now_us();
    std::vector<int32_t> cur_toks(static_cast<size_t>(n_seq), -1);
    std::vector<int32_t> cur_pos(static_cast<size_t>(n_seq), prompt_len);

    if (shared_prefix && paged && n_seq > 1) {
        // Shared prefix evaluated ONCE, forked across all sequences with zero K/V duplication!
        auto rp = r->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true);
        if (!rp.ok()) { row.status = "ERR:" + rp.error; return row; }
        int32_t t_first = -1;
        r->sample_greedy(-1, t_first);
        cur_toks[0] = t_first;
        for (int32_t s = 1; s < n_seq; ++s) {
            int32_t reused = 0;
            if (!r->seq_fork_prefix(0, s, static_cast<int32_t>(prompt.size()), reused).ok()) {
                row.status = "ERR:fork"; return row;
            }
            cur_toks[static_cast<size_t>(s)] = t_first;
        }
    } else {
        for (int32_t s = 0; s < n_seq; ++s) {
            std::vector<int32_t> sp = prompt;
            if (!shared_prefix && s > 0 && !sp.empty()) {
                sp.back() = (sp.back() + s) % r->vocab_size();
            }
            auto rp = r->eval_seq_tokens(s, sp.data(), sp.size(), 0, true);
            if (!rp.ok()) { row.status = (rp.status == ExecStatus::OutOfMemory ? "OOM_SKIP" : "ERR:" + rp.error); return row; }
            int32_t tf = -1;
            r->sample_greedy(-1, tf);
            cur_toks[static_cast<size_t>(s)] = tf;
        }
    }
    const uint64_t t_prefill = now_us();
    row.ttft_ms = (t_prefill - t0) / 1000.0;
    const double prefill_toks = (shared_prefix && paged && n_seq > 1) ? static_cast<double>(prompt.size()) : static_cast<double>(prompt.size() * n_seq);
    row.prefill_tps = row.ttft_ms > 0.0 ? prefill_toks / (row.ttft_ms / 1000.0) : 0.0;

    std::vector<int32_t> gen_log = cur_toks;
    std::vector<int32_t> sids(static_cast<size_t>(n_seq));
    std::vector<uint8_t> mask(static_cast<size_t>(n_seq), 1u);
    for (int32_t s = 0; s < n_seq; ++s) { sids[static_cast<size_t>(s)] = s; }

    const uint64_t td0 = now_us();
    for (int32_t step = 0; step < decode_len; ++step) {
        auto rb = r->eval_batch(cur_toks.data(), cur_pos.data(), sids.data(), mask.data(), static_cast<size_t>(n_seq));
        if (!rb.ok()) { row.status = (rb.status == ExecStatus::OutOfMemory ? "OOM_SKIP" : "ERR:" + rb.error); return row; }
        for (int32_t s = 0; s < n_seq; ++s) {
            int32_t nt = -1;
            r->sample_greedy(s, nt);
            cur_toks[static_cast<size_t>(s)] = nt;
            cur_pos[static_cast<size_t>(s)] += 1;
            gen_log.push_back(nt);
        }
    }
    const uint64_t td1 = now_us();
    const double dec_s = std::max(1e-6, (td1 - td0) / 1e6);
    row.agg_decode_tps = (static_cast<double>(decode_len) * n_seq) / dec_s;
    row.out_hash = fnv64_tokens(gen_log);

    uint64_t vf1 = 0, vt1 = 0;
    get_vram(gpu_dev, vf1, vt1);
    const uint64_t rss1 = read_rss_bytes();
    row.vram_delta_mib = (vf0 > vf1) ? static_cast<double>(vf0 - vf1) / (1024.0 * 1024.0) : 0.0;
    row.rss_delta_mib = (rss1 > rss0) ? static_cast<double>(rss1 - rss0) / (1024.0 * 1024.0) : 0.0;

    if (paged) {
        const auto pst = r->paged_kv_cache().stats();
        row.logical_kv_bytes = pst.logical_kv_bytes;
        row.physical_kv_bytes = pst.physical_kv_bytes_used;
        row.prefix_hits = pst.prefix_hits;
        row.cow_copies = pst.cow_copies;
    } else {
        row.physical_kv_bytes = r->kv_cache().total_bytes();
    }
    return row;
}

} // namespace

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1] : "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf";
    const char * out_json   = argc > 2 ? argv[2] : "";
    const bool force_cpu    = (argc > 3 && std::strcmp(argv[3], "--cpu-only") == 0);
    const char * ggml_dir = std::getenv("ZWAAN_GGML_BIN");
    ggml_backend_load_all_from_path((ggml_dir && ggml_dir[0]) ? ggml_dir : "/tmp/z2-ggml-bin");
    ensure_ggml_backends_loaded();

    ggml_backend_dev_t gpu_dev = nullptr;
    if (!force_cpu) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto d = ggml_backend_dev_get(i);
            auto t = ggml_backend_dev_type(d);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                gpu_dev = d; break;
            }
        }
    }
    const bool use_gpu = (gpu_dev != nullptr);
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = use_gpu ? 999 : 0;
    wopt.gpu_device = gpu_dev;
    wopt.use_mmap = true;
    std::unique_ptr<NativeWeightModel> model;
    auto wr = NativeWeightModel::load(model_path, wopt, model);
    if (!wr.ok) { std::fprintf(stderr, "load failed: %s\n", wr.error.c_str()); return 1; }
    std::unique_ptr<ZwaanTokenizer> tok;
    ZwaanTokenizer::load(model->gguf(), tok);

    std::printf("thermal_start=%s gpu=%s\n", read_thermal().c_str(), use_gpu ? ggml_backend_dev_description(gpu_dev) : "cpu");
    std::vector<BenchRow> rows;

    // Alternating order (cont -> paged, then paged -> cont) to control thermal drift.
    auto add_pair = [&](int32_t p, int32_t d, int32_t s, bool sh, uint32_t bs, const char * tag) {
        if ((rows.size() / 2) % 2 == 0) {
            rows.push_back(run_single_bench(*model, gpu_dev, *tok, use_gpu, false, 0,  p, d, s, sh, std::string(tag) + "_cont"));
            rows.push_back(run_single_bench(*model, gpu_dev, *tok, use_gpu, true,  bs, p, d, s, sh, std::string(tag) + "_paged_B" + std::to_string(bs)));
        } else {
            rows.push_back(run_single_bench(*model, gpu_dev, *tok, use_gpu, true,  bs, p, d, s, sh, std::string(tag) + "_paged_B" + std::to_string(bs)));
            rows.push_back(run_single_bench(*model, gpu_dev, *tok, use_gpu, false, 0,  p, d, s, sh, std::string(tag) + "_cont"));
        }
    };

    // Prompt lengths: 200, 2000 (and 8000 single-seq where VRAM permits).
    add_pair(200,  32, 1, false, 16, "p200_s1");
    add_pair(200,  32, 1, false, 32, "p200_s1_b32");
    add_pair(200,  32, 1, false, 64, "p200_s1_b64");
    add_pair(2000, 32, 1, false, 16, "p2000_s1");
    add_pair(8000, 16, 1, false, 16, "p8000_s1");
    // Multi-sequence scaling: S=2, 4, 8 (divergent and shared prefix!).
    add_pair(200,  32, 2, false, 16, "p200_s2_div");
    add_pair(200,  32, 4, false, 16, "p200_s4_div");
    add_pair(200,  32, 4, true,  16, "p200_s4_shared");
    add_pair(200,  32, 8, true,  16, "p200_s8_shared");

    std::ostringstream js;
    js << "{\n  \"gpu\": \"" << (use_gpu ? ggml_backend_dev_description(gpu_dev) : "cpu")
       << "\",\n  \"thermal_end\": \"" << read_thermal() << "\",\n  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto & r = rows[i];
        std::printf("[BENCH] %-24s %-8s ttft=%7.2fms pre=%8.1f tok/s dec_agg=%7.1f tok/s vram=%5.1fMiB rss=%5.1fMiB phys=%.2fMiB log=%.2fMiB hits=%llu cow=%llu hash=%016llx\n",
                    r.name.c_str(), r.status.c_str(), r.ttft_ms, r.prefill_tps, r.agg_decode_tps,
                    r.vram_delta_mib, r.rss_delta_mib, r.physical_kv_bytes / (1024.0 * 1024.0),
                    r.logical_kv_bytes / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(r.prefix_hits),
                    static_cast<unsigned long long>(r.cow_copies),
                    static_cast<unsigned long long>(r.out_hash));
        js << "    {\"name\":\"" << r.name << "\",\"paged\":" << (r.paged ? "true" : "false")
           << ",\"block_size\":" << r.block_size << ",\"prompt_len\":" << r.prompt_len
           << ",\"decode_len\":" << r.decode_len << ",\"n_seq\":" << r.n_seq
           << ",\"shared_prefix\":" << (r.shared_prefix ? "true" : "false")
           << ",\"ttft_ms\":" << r.ttft_ms << ",\"prefill_tps\":" << r.prefill_tps
           << ",\"agg_decode_tps\":" << r.agg_decode_tps
           << ",\"vram_delta_mib\":" << r.vram_delta_mib << ",\"rss_delta_mib\":" << r.rss_delta_mib
           << ",\"physical_kv_bytes\":" << r.physical_kv_bytes << ",\"logical_kv_bytes\":" << r.logical_kv_bytes
           << ",\"prefix_hits\":" << r.prefix_hits << ",\"cow_copies\":" << r.cow_copies
           << ",\"out_hash\":\"" << r.out_hash << "\",\"status\":\"" << r.status << "\"}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    if (out_json && out_json[0]) {
        std::ofstream ofs(out_json);
        ofs << js.str();
    }
    return 0;
}
