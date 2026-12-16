// K1 check: grouped decode attention vs a double-precision reference, stock GGML flash
// attention, and itself at other thread counts (the result must not change by one bit).
// Usage: test_ggml_decode_attention
#include "ggml_decode_attention.h"
#include "argus_config.h"
#include "argus_voc.h"
#include "ggml_cuda_external.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Case { ggml_type type; int64_t d, n_head, n_head_kv, n_kv, n_tokens, used; };

struct Result { std::vector<float> k1, stock, reference; float value_scale; };

void fill(ggml_tensor * t, std::mt19937 & rng, float sigma) {
    std::normal_distribution<float> normal(0.0f, sigma);
    std::vector<float> values(ggml_nelements(t));
    for (auto & x : values) { x = normal(rng); }
    std::vector<char> bytes(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F32) { std::memcpy(bytes.data(), values.data(), bytes.size()); }
    else if (t->type == GGML_TYPE_F16) { ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t *>(bytes.data()), values.size()); }
    else { ggml_quantize_chunk(t->type, values.data(), bytes.data(), 0, ggml_nrows(t), t->ne[0], nullptr); }
    ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
}

std::vector<float> dequantized(const ggml_tensor * t) {
    std::vector<char> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    std::vector<float> values(ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) { std::memcpy(values.data(), bytes.data(), bytes.size()); }
    else { ggml_get_type_traits(t->type)->to_float(bytes.data(), values.data(), values.size()); }
    return values;
}

std::vector<float> read(const ggml_tensor * t) {
    std::vector<float> values(ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
    return values;
}

// Token t of n_tokens sees cells [0, used - n_tokens + 1 + t); cells past `used` are padding.
float mask_value(const Case & c, int64_t token, int64_t cell) {
    return cell < c.used - c.n_tokens + 1 + token ? 0.0f : -std::numeric_limits<float>::infinity();
}

Result run(const Case & c, int threads, float scale) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, threads);
    ggml_init_params params{ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 2, nullptr, true};
    ggml_context * ctx = ggml_init(params);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.d, c.n_head, c.n_tokens);
    auto * k = ggml_new_tensor_3d(ctx, c.type, c.d, c.n_head_kv, c.n_kv);
    auto * v = ggml_new_tensor_3d(ctx, c.type, c.d, c.n_head_kv, c.n_kv);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.n_kv, c.n_tokens);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::mt19937 rng(1234);
    fill(q, rng, 2.0f);
    fill(k, rng, 1.0f);
    fill(v, rng, 1.0f);
    std::vector<ggml_fp16_t> mask_data(c.n_kv * c.n_tokens);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t cell = 0; cell < c.n_kv; ++cell) { mask_data[t * c.n_kv + cell] = ggml_fp32_to_fp16(mask_value(c, t, cell)); }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));

    ggml_context * graph_ctx = ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 2, nullptr, true});
    ggml_tensor * k1 = argus_ggml_decode_attention(graph_ctx, q, k, v, mask, false, scale);
    if (!k1) { throw std::runtime_error("K1 declined a supported problem"); }
    ggml_tensor * stock = ggml_flash_attn_ext(graph_ctx, ggml_permute(graph_ctx, q, 0, 2, 1, 3), ggml_permute(graph_ctx, k, 0, 2, 1, 3),
                                              ggml_permute(graph_ctx, v, 0, 2, 1, 3), mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(stock, GGML_PREC_F32);
    ggml_cgraph * graph = ggml_new_graph(graph_ctx);
    ggml_build_forward_expand(graph, k1);
    ggml_build_forward_expand(graph, stock);
    ggml_gallocr_t allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(allocator, graph)) { throw std::runtime_error("graph allocation"); }
    ggml_backend_graph_compute(backend, graph);

    Result result{read(k1), read(stock), {}, 0.0f};
    const auto qv = read(q), kv = dequantized(k), vv = dequantized(v);
    for (float x : vv) { result.value_scale = std::max(result.value_scale, std::fabs(x)); }
    const int64_t group = c.n_head / c.n_head_kv;
    result.reference.assign(c.d * c.n_head * c.n_tokens, 0.0f);
    std::vector<double> scores(c.n_kv), mixed(c.d);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t h = 0; h < c.n_head; ++h) {
            const int64_t hk = h / group;
            double best = -INFINITY;
            for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                const float bias = mask_value(c, t, cell);
                double dot = 0.0;
                for (int64_t i = 0; i < c.d; ++i) { dot += double(qv[(t * c.n_head + h) * c.d + i]) * kv[(cell * c.n_head_kv + hk) * c.d + i]; }
                scores[cell] = std::isinf(bias) ? -INFINITY : dot * scale + bias;
                best = std::max(best, scores[cell]);
            }
            if (best == -INFINITY) { continue; }
            double total = 0.0;
            std::fill(mixed.begin(), mixed.end(), 0.0);
            for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                const double w = std::exp(scores[cell] - best);
                if (w == 0.0) { continue; }
                total += w;
                for (int64_t i = 0; i < c.d; ++i) { mixed[i] += w * vv[(cell * c.n_head_kv + hk) * c.d + i]; }
            }
            for (int64_t i = 0; i < c.d; ++i) { result.reference[(t * c.n_head + h) * c.d + i] = float(mixed[i] / total); }
        }
    }
    ggml_gallocr_free(allocator);
    ggml_free(graph_ctx);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return result;
}

double max_error(const std::vector<float> & a, const std::vector<float> & b) {
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) { return INFINITY; }
        worst = std::max(worst, std::fabs(double(a[i]) - b[i]));
    }
    return worst;
}

void require(bool condition, const std::string & what) {
    if (!condition) { throw std::runtime_error(what); }
}

void test_sinks() {
    // Inkling 2 Mini geometry (d=128, 24 Q heads / 8 KV heads) with learned per-head attention sinks.
    const Case c{GGML_TYPE_F16, 128, 24, 8, 1024, 2, 700};
    const float scale = 1.0f / std::sqrt(float(c.d));
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 4);
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 2, nullptr, true});
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.d, c.n_head, c.n_tokens);
    auto * k = ggml_new_tensor_3d(ctx, c.type, c.d, c.n_head_kv, c.n_kv);
    auto * v = ggml_new_tensor_3d(ctx, c.type, c.d, c.n_head_kv, c.n_kv);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.n_kv, c.n_tokens);
    auto * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.n_head);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::mt19937 rng(2026);
    fill(q, rng, 2.0f);
    fill(k, rng, 1.0f);
    fill(v, rng, 1.0f);
    fill(sinks, rng, 3.0f);
    std::vector<ggml_fp16_t> mask_data(c.n_kv * c.n_tokens);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t cell = 0; cell < c.n_kv; ++cell) {
            mask_data[t * c.n_kv + cell] = ggml_fp32_to_fp16(mask_value(c, t, cell));
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));

    ggml_context * graph_ctx = ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 2, nullptr, true});
    ggml_tensor * k1 = argus_ggml_decode_attention(graph_ctx, q, k, v, mask, false, scale, sinks);
    require(k1 != nullptr, "K1 declined supported attention sinks problem");
    ggml_tensor * stock = ggml_flash_attn_ext(graph_ctx, ggml_permute(graph_ctx, q, 0, 2, 1, 3),
                                              ggml_permute(graph_ctx, k, 0, 2, 1, 3),
                                              ggml_permute(graph_ctx, v, 0, 2, 1, 3), mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sinks(stock, sinks);
    ggml_prec_set_acc(stock, GGML_PREC_F32);
    ggml_cgraph * graph = ggml_new_graph(graph_ctx);
    ggml_build_forward_expand(graph, k1);
    ggml_build_forward_expand(graph, stock);
    ggml_gallocr_t allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(ggml_gallocr_alloc_graph(allocator, graph), "sinks graph allocation");
    ggml_backend_graph_compute(backend, graph);

    const auto k1_out = read(k1), stock_out = read(stock);
    const auto qv = read(q), kv = dequantized(k), vv = dequantized(v), sv = read(sinks);
    float value_scale = 0.0f;
    for (float x : vv) { value_scale = std::max(value_scale, std::fabs(x)); }
    const int64_t group = c.n_head / c.n_head_kv;
    std::vector<float> ref(c.d * c.n_head * c.n_tokens, 0.0f);
    std::vector<double> scores(c.n_kv), mixed(c.d);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t h = 0; h < c.n_head; ++h) {
            const int64_t hk = h / group;
            double best = double(sv[h]);
            for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                const float bias = mask_value(c, t, cell);
                double dot = 0.0;
                for (int64_t i = 0; i < c.d; ++i) {
                    dot += double(qv[(t * c.n_head + h) * c.d + i]) * kv[(cell * c.n_head_kv + hk) * c.d + i];
                }
                scores[cell] = std::isinf(bias) ? -INFINITY : dot * scale + bias;
                best = std::max(best, scores[cell]);
            }
            double total = std::exp(double(sv[h]) - best);
            std::fill(mixed.begin(), mixed.end(), 0.0);
            for (int64_t cell = 0; cell < c.n_kv; ++cell) {
                const double w = std::exp(scores[cell] - best);
                if (w == 0.0) { continue; }
                total += w;
                for (int64_t i = 0; i < c.d; ++i) { mixed[i] += w * vv[(cell * c.n_head_kv + hk) * c.d + i]; }
            }
            for (int64_t i = 0; i < c.d; ++i) { ref[(t * c.n_head + h) * c.d + i] = float(mixed[i] / total); }
        }
    }
    const double k1_err = max_error(k1_out, ref) / value_scale;
    const double stock_err = max_error(stock_out, ref) / value_scale;
    std::printf("sinks_k1_err=%.3g sinks_stock_err=%.3g\n", k1_err, stock_err);
    require(k1_err < 2e-6, "K1 with attention sinks is not within fp32 rounding of float64 reference");
    require(stock_err < 5e-3, "stock with attention sinks disagrees with float64 reference");

    ggml_gallocr_free(allocator);
    ggml_free(graph_ctx);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

void test_config() {
    // 1. P3 128K VRAM budget planner: 642 MiB free VRAM with 498 MiB MoE expert cache fits via adaptive 64 MiB floor.
    const size_t planned = argus_plan_vram_budget(642ULL << 20, 498ULL << 20, ArgusConfig{});
    require(planned == (498ULL << 20), "128K P3 VRAM budget plan failed");

    // 2. Unified autonomous config (ARGUS_AUTO=1) and programmatic override.
    setenv("ARGUS_AUTO", "1", 1);
    argus_reset_config();
    const ArgusConfig auto_cfg = argus_get_config();
    require(auto_cfg.auto_mode && auto_cfg.k1_enabled && auto_cfg.vram_auto &&
            auto_cfg.prefill_on_gpu && auto_cfg.layer_prefill &&
            !auto_cfg.madv_random && auto_cfg.hetero_sched && auto_cfg.hetero_overlap,
            "ARGUS_AUTO=1 did not enable calibrated autonomous levers");
    setenv("ARGUS_MADV_RANDOM", "1", 1);
    argus_reset_config();
    require(argus_get_config().madv_random, "explicit ARGUS_MADV_RANDOM=1 did not enable madv_random");
    unsetenv("ARGUS_MADV_RANDOM");
    const ArgusHardwareProfile hw = argus_probe_hardware(1750ULL << 20, 3824ULL << 20);
    require(hw.cpu_logical_cores >= 1 && hw.ram_total_bytes > 0 && hw.has_gpu,
            "Hardware probe returned invalid host/GPU metrics");
    require(argus_hetero_select_ubatch(2048, 32768, 1750ULL << 20, 3824ULL << 20, false) == 512,
            "Adaptive ubatch did not cap 32K P3 ubatch at 512");
    unsetenv("ARGUS_AUTO");
    argus_reset_config();

    // 3. Variables of features removed in 1.0 stop the process instead of being ignored.
    for (const char * gone : {"ARGUS_E1", "ARGUS_KV_SKIP_EPS", "ARGUS_TOP_R", "ARGUS_MOE_CACHE"}) {
        setenv(gone, "1", 1);
        argus_reset_config();
        bool refused = false;
        try { (void) argus_get_config(); } catch (const std::runtime_error &) { refused = true; }
        unsetenv(gone);
        require(refused, std::string(gone) + " was accepted although the feature is gone");
    }
    // P3 double-buffer configuration parsing: auto -> 0, 1 -> 1, 2 -> 2, invalid rejected.
    unsetenv("ARGUS_P3_BUFFERS");
    argus_reset_config();
    require(argus_get_config().p3_buffers == 0, "default ARGUS_P3_BUFFERS must be 0 (auto)");
    setenv("ARGUS_P3_BUFFERS", "1", 1);
    argus_reset_config();
    require(argus_get_config().p3_buffers == 1, "ARGUS_P3_BUFFERS=1 failed");
    setenv("ARGUS_P3_BUFFERS", "2", 1);
    argus_reset_config();
    require(argus_get_config().p3_buffers == 2, "ARGUS_P3_BUFFERS=2 failed");
    setenv("ARGUS_P3_BUFFERS", "auto", 1);
    argus_reset_config();
    require(argus_get_config().p3_buffers == 0, "ARGUS_P3_BUFFERS=auto failed");
    for (const char * bad : {"0", "3", "yes"}) {
        setenv("ARGUS_P3_BUFFERS", bad, 1);
        argus_reset_config();
        bool refused = false;
        try { (void) argus_get_config(); } catch (const std::runtime_error &) { refused = true; }
        require(refused, std::string("ARGUS_P3_BUFFERS=") + bad + " was accepted");
    }
    unsetenv("ARGUS_P3_BUFFERS");
    argus_reset_config();
}

void test_unrepack_q4_0x8() {
    // Verify bit-exact roundtrip against both a reference Q4_0_8x8 packer and
    // libggml-cpu's real CPU_REPACK buffer (when AVX2/SVE is available).
    constexpr int64_t ne0 = 128;      // 4 Q4_0 blocks per row
    constexpr int64_t ne1 = 16;       // 2 strips of 8 rows per expert
    constexpr int64_t ne2 = 3;        // 3 experts (3D MoE shape)
    constexpr int64_t nblocks = ne0 / 32;
    constexpr int64_t nrows = ne1 * ne2;
    constexpr int64_t nstrips = nrows / 8;
    constexpr size_t total_bytes = static_cast<size_t>(nrows * nblocks) * 18u;

    std::mt19937 rng(0x41524755u);
    std::vector<uint8_t> orig(total_bytes);
    for (auto & b : orig) { b = static_cast<uint8_t>(rng() & 0xffu); }

    // Reference Q4_0_8x8 layout matching ggml-cpu/repack.cpp::make_block_q4_0x8(in, 8).
    std::vector<uint8_t> packed(total_bytes, 0);
    constexpr uint64_t xor_mask = 0x8888888888888888ULL;
    const size_t strip_bytes = static_cast<size_t>(nblocks) * 144u;
    for (int64_t s = 0; s < nstrips; ++s) {
        const uint8_t * s_in = orig.data() + static_cast<size_t>(s) * strip_bytes;
        uint8_t * s_out = packed.data() + static_cast<size_t>(s) * strip_bytes;
        for (int64_t x = 0; x < nblocks; ++x) {
            uint8_t * bx = s_out + static_cast<size_t>(x) * 144u;
            for (int i = 0; i < 8; ++i) {
                const uint8_t * blk = s_in + (static_cast<size_t>(i) * static_cast<size_t>(nblocks) + static_cast<size_t>(x)) * 18u;
                std::memcpy(bx + static_cast<size_t>(i) * 2u, blk, 2u);
                uint64_t lo, hi;
                std::memcpy(&lo, blk + 2u, 8u);
                std::memcpy(&hi, blk + 10u, 8u);
                lo ^= xor_mask;
                hi ^= xor_mask;
                std::memcpy(bx + 16u + static_cast<size_t>(i) * 8u, &lo, 8u);
                std::memcpy(bx + 16u + static_cast<size_t>(i + 8) * 8u, &hi, 8u);
            }
        }
    }

    std::vector<uint8_t> roundtrip(total_bytes, 0);
    argus_unrepack_q4_0x8_strips(roundtrip.data(), packed.data(), nblocks, nstrips);
    require(std::memcmp(roundtrip.data(), orig.data(), total_bytes) == 0,
            "argus_unrepack_q4_0x8_strips failed reference roundtrip");

    // Also verify against ggml's live CPU_REPACK buffer implementation when active on this host.
    ggml_backend_buffer_type_t rbuft = nullptr;
    if (ggml_backend_reg_t reg = ggml_backend_cpu_reg()) {
        using get_extra_fn = ggml_backend_buffer_type_t * (*)(ggml_backend_dev_t);
        auto fn = reinterpret_cast<get_extra_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
        if (fn && ggml_backend_reg_dev_count(reg) > 0) {
            if (ggml_backend_buffer_type_t * bufts = fn(ggml_backend_reg_dev_get(reg, 0))) {
                for (size_t i = 0; bufts[i] != nullptr; ++i) {
                    if (std::strcmp(ggml_backend_buft_name(bufts[i]), "CPU_REPACK") == 0) {
                        rbuft = bufts[i];
                        break;
                    }
                }
            }
        }
    }
    if (rbuft) {
        ggml_context * rctx = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
        ggml_tensor * t = ggml_new_tensor_3d(rctx, GGML_TYPE_Q4_0, ne0, ne1, ne2);
        ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors_from_buft(rctx, rbuft);
        if (rbuf && ggml_cpu_repack_is_q4_0_8x8(t)) {
            ggml_backend_tensor_set(t, orig.data(), 0, total_bytes);
            std::vector<uint8_t> live_rt(total_bytes, 0);
            argus_unrepack_q4_0x8_strips(live_rt.data(), t->data, nblocks, nstrips);
            require(std::memcmp(live_rt.data(), orig.data(), total_bytes) == 0,
                    "argus_unrepack_q4_0x8_strips disagreed with live ggml CPU_REPACK Q4_0_8x8");
            std::printf("unrepack_q4_0x8: live CPU_REPACK roundtrip bit-exact (%zu bytes)\n", total_bytes);
        }
        if (rbuf) { ggml_backend_buffer_free(rbuf); }
        ggml_free(rctx);
    }
}

void test_unrepack_q4_kx8() {
    // Verify bit-exact roundtrip for Q4_K_8x8 (AVX2 / NEON i8mm) and Q4_K_8x4 (NEON dotprod)
    // against both a reference packer and libggml-cpu's live CPU_REPACK buffer.
    constexpr int64_t ne0 = 512;      // 2 Q4_K blocks per row (QK_K = 256)
    constexpr int64_t ne1 = 16;       // 2 strips of 8 rows per expert
    constexpr int64_t ne2 = 3;        // 3 experts (3D MoE shape)
    constexpr int64_t nblocks = ne0 / 256;
    constexpr int64_t nrows = ne1 * ne2;
    constexpr int64_t nstrips = nrows / 8;
    constexpr size_t total_bytes = static_cast<size_t>(nrows * nblocks) * 144u;

    std::mt19937 rng(0x51344B38u);
    std::vector<uint8_t> orig(total_bytes);
    for (auto & b : orig) { b = static_cast<uint8_t>(rng() & 0xffu); }

    const size_t strip_bytes = static_cast<size_t>(nblocks) * 1152u;
    for (int ib : {8, 4}) {
        std::vector<uint8_t> packed(total_bytes, 0);
        for (int64_t s = 0; s < nstrips; ++s) {
            const uint8_t * s_in = orig.data() + static_cast<size_t>(s) * strip_bytes;
            uint8_t * s_out = packed.data() + static_cast<size_t>(s) * strip_bytes;
            for (int64_t x = 0; x < nblocks; ++x) {
                uint8_t * bx = s_out + static_cast<size_t>(x) * 1152u;
                const uint8_t * in_blks[8];
                for (int j = 0; j < 8; ++j) {
                    in_blks[j] = s_in + (static_cast<size_t>(j) * static_cast<size_t>(nblocks) + static_cast<size_t>(x)) * 144u;
                    std::memcpy(bx + static_cast<size_t>(j) * 2u, in_blks[j], 2u);
                    std::memcpy(bx + 16u + static_cast<size_t>(j) * 2u, in_blks[j] + 2u, 2u);
                }
                const int end = 1024 / ib;
                for (int k = 0; k < end; ++k) {
                    const int src_id = k % 8;
                    const int src_off = (k / 8) * ib;
                    std::memcpy(bx + 128u + static_cast<size_t>(k * ib), in_blks[src_id] + 16u + static_cast<size_t>(src_off), static_cast<size_t>(ib));
                }
                uint8_t sv[8], mv[8];
                uint8_t * sc_out = bx + 32u;
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 8; ++j) {
                        sv[j] = in_blks[j][4 + i] & 63u;
                        mv[j] = in_blks[j][4 + i + 4] & 63u;
                    }
                    uint8_t * g0 = sc_out + static_cast<size_t>(i) * 12u;
                    for (int r = 0; r < 4; ++r) {
                        g0[r]     = static_cast<uint8_t>((sv[r] & 63u) + ((sv[r + 4] & 48u) << 2));
                        g0[r + 4] = static_cast<uint8_t>((mv[r] & 63u) + ((mv[r + 4] & 48u) << 2));
                        g0[r + 8] = static_cast<uint8_t>((sv[r + 4] & 15u) + ((mv[r + 4] & 15u) << 4));
                    }
                }
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 8; ++j) {
                        sv[j] = static_cast<uint8_t>(((in_blks[j][4 + i] & 192u) >> 2) | (in_blks[j][4 + i + 8] & 15u));
                        mv[j] = static_cast<uint8_t>(((in_blks[j][4 + i + 4] & 192u) >> 2) | ((in_blks[j][4 + i + 8] & 240u) >> 4));
                    }
                    uint8_t * g1 = sc_out + 48u + static_cast<size_t>(i) * 12u;
                    for (int r = 0; r < 4; ++r) {
                        g1[r]     = static_cast<uint8_t>((sv[r] & 63u) + ((sv[r + 4] & 48u) << 2));
                        g1[r + 4] = static_cast<uint8_t>((mv[r] & 63u) + ((mv[r + 4] & 48u) << 2));
                        g1[r + 8] = static_cast<uint8_t>((sv[r + 4] & 15u) + ((mv[r + 4] & 15u) << 4));
                    }
                }
            }
        }
        std::vector<uint8_t> rt(total_bytes, 0);
        argus_unrepack_q4_kx8_strips(rt.data(), packed.data(), nblocks, nstrips, ib);
        require(std::memcmp(rt.data(), orig.data(), total_bytes) == 0,
                "argus_unrepack_q4_kx8_strips failed reference roundtrip");
    }

    ggml_backend_buffer_type_t rbuft = nullptr;
    if (ggml_backend_reg_t reg = ggml_backend_cpu_reg()) {
        using get_extra_fn = ggml_backend_buffer_type_t * (*)(ggml_backend_dev_t);
        auto fn = reinterpret_cast<get_extra_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
        if (fn && ggml_backend_reg_dev_count(reg) > 0) {
            if (ggml_backend_buffer_type_t * bufts = fn(ggml_backend_reg_dev_get(reg, 0))) {
                for (size_t i = 0; bufts[i] != nullptr; ++i) {
                    if (std::strcmp(ggml_backend_buft_name(bufts[i]), "CPU_REPACK") == 0) {
                        rbuft = bufts[i];
                        break;
                    }
                }
            }
        }
    }
    if (rbuft) {
        ggml_context * rctx = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
        ggml_tensor * t = ggml_new_tensor_3d(rctx, GGML_TYPE_Q4_K, ne0, ne1, ne2);
        ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors_from_buft(rctx, rbuft);
        const int live_ib = rbuf ? ggml_cpu_repack_q4_k_interleave(t) : 0;
        if (rbuf && live_ib > 0) {
            ggml_backend_tensor_set(t, orig.data(), 0, total_bytes);
            std::vector<uint8_t> live_rt(total_bytes, 0);
            argus_unrepack_q4_kx8_strips(live_rt.data(), t->data, nblocks, nstrips, live_ib);
            require(std::memcmp(live_rt.data(), orig.data(), total_bytes) == 0,
                    "argus_unrepack_q4_kx8_strips disagreed with live ggml CPU_REPACK Q4_K");
            std::printf("unrepack_q4_kx8(ib=%d): live CPU_REPACK roundtrip bit-exact (%zu bytes)\n", live_ib, total_bytes);
        }
        if (rbuf) { ggml_backend_buffer_free(rbuf); }
        ggml_free(rctx);
    }
}

static std::vector<uint8_t> make_test_npy_f32(const std::vector<size_t> & shape, const std::vector<float> & vals) {
    std::string shape_str = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) { shape_str += ","; }
    }
    shape_str += ")";
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + shape_str + ", }";
    while ((10u + hdr.size() + 1u) % 64u != 0u) { hdr.push_back(' '); }
    hdr.push_back('\n');
    std::vector<uint8_t> out(10u + hdr.size() + vals.size() * 4u, 0);
    std::memcpy(out.data(), "\x93NUMPY", 6u);
    out[6] = 1; out[7] = 0;
    const uint16_t hl = static_cast<uint16_t>(hdr.size());
    out[8] = static_cast<uint8_t>(hl & 0xffu);
    out[9] = static_cast<uint8_t>(hl >> 8);
    std::memcpy(out.data() + 10u, hdr.data(), hdr.size());
    std::memcpy(out.data() + 10u + hdr.size(), vals.data(), vals.size() * 4u);
    return out;
}

static void write_test_npz(const std::filesystem::path & path,
                           const std::vector<std::pair<std::string, std::vector<uint8_t>>> & entries) {
    auto put16 = [](std::vector<uint8_t> & b, uint16_t v) {
        b.push_back(static_cast<uint8_t>(v & 0xffu));
        b.push_back(static_cast<uint8_t>(v >> 8));
    };
    auto put32 = [](std::vector<uint8_t> & b, uint32_t v) {
        b.push_back(static_cast<uint8_t>(v & 0xffu));
        b.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
        b.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
        b.push_back(static_cast<uint8_t>(v >> 24));
    };
    std::vector<uint8_t> zip;
    std::vector<uint8_t> cd;
    for (const auto & [name, payload] : entries) {
        const uint32_t lfh_off = static_cast<uint32_t>(zip.size());
        const uint32_t sz = static_cast<uint32_t>(payload.size());
        const uint16_t nl = static_cast<uint16_t>(name.size());
        put32(zip, 0x04034b50u); put16(zip, 20); put16(zip, 0); put16(zip, 0);
        put16(zip, 0); put16(zip, 0); put32(zip, 0); put32(zip, sz); put32(zip, sz);
        put16(zip, nl); put16(zip, 0);
        zip.insert(zip.end(), name.begin(), name.end());
        zip.insert(zip.end(), payload.begin(), payload.end());

        put32(cd, 0x02014b50u); put16(cd, 20); put16(cd, 20); put16(cd, 0); put16(cd, 0);
        put16(cd, 0); put16(cd, 0); put32(cd, 0); put32(cd, sz); put32(cd, sz);
        put16(cd, nl); put16(cd, 0); put16(cd, 0); put16(cd, 0); put16(cd, 0);
        put32(cd, 0); put32(cd, lfh_off);
        cd.insert(cd.end(), name.begin(), name.end());
    }
    const uint32_t cd_off = static_cast<uint32_t>(zip.size());
    const uint32_t cd_sz = static_cast<uint32_t>(cd.size());
    zip.insert(zip.end(), cd.begin(), cd.end());
    put32(zip, 0x06054b50u); put16(zip, 0); put16(zip, 0);
    put16(zip, static_cast<uint16_t>(entries.size()));
    put16(zip, static_cast<uint16_t>(entries.size()));
    put32(zip, cd_sz); put32(zip, cd_off); put16(zip, 0);
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(zip.data()), static_cast<std::streamsize>(zip.size()));
}

void test_native_voc_gate() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "argus_test_voc_cpp";
    fs::remove_all(dir);
    fs::create_directories(dir);

    // 1. Linear gate parity + dim mismatch guard
    const std::vector<float> lw = {0.5f, -0.25f, 0.75f, 0.1f};
    const std::vector<float> lb = {0.2f};
    write_test_npz(dir / "voc_gate_q40.npz", {
        {"linear_w.npy", make_test_npy_f32({4}, lw)},
        {"linear_b.npy", make_test_npy_f32({1}, lb)},
    });
    {
        std::ofstream cf(dir / "voc_calibration_q40.json");
        cf << "{\"tau_k4\": 0.45, \"tau_k8\": 0.72, \"use_logit\": false}\n";
    }
    const ArgusVocGate g = argus_voc_load_dir(dir.string(), 4);
    require(g.valid && g.is_linear && g.hidden_dim == 4, "valid linear VoC gate failed to load");
    const float h[4] = {1.0f, -2.0f, 3.0f, 0.5f};
    const double rms = std::sqrt((1.0 + 4.0 + 9.0 + 0.25) / 4.0 + 1e-6);
    const double exp_logit = (1.0 * 0.5 + (-2.0) * (-0.25) + 3.0 * 0.75 + 0.5 * 0.1) / rms + 0.2;
    const double exp_prob = 1.0 / (1.0 + std::exp(-exp_logit));
    const double got = g.predict(h, 4);
    require(std::abs(got - exp_prob) < 1e-6, "linear VoC prediction mismatch");
    const ArgusVocDecision d = g.route(got, 8);
    require(d.moe_top_k == 8 && d.enable_thinking, "linear VoC route mismatch");
    const ArgusVocGate bad_dim = argus_voc_load_dir(dir.string(), 8);
    require(!bad_dim.valid, "mismatched hidden_dim must be rejected");

    // 2. Path traversal entry in .npz must be rejected
    fs::remove(dir / "voc_gate_q40.npz");
    fs::remove(dir / "voc_calibration_q40.json");
    write_test_npz(dir / "voc_gate.npz", {
        {"../evil.npy", make_test_npy_f32({4}, lw)},
    });
    {
        std::ofstream cf(dir / "voc_calibration.json");
        cf << "{\"tau_k4\": 0.4, \"tau_k8\": 0.7}\n";
    }
    const ArgusVocGate trav = argus_voc_load_dir(dir.string(), 4);
    require(!trav.valid, "path traversal in .npz must be rejected");
    fs::remove_all(dir);
    std::printf("native_voc_gate: linear parity, dim guard & traversal rejection ok\n");
}
} // namespace

int main() try {
    setenv("ARGUS_KV_CPU_ATTENTION", "k1", 1);
    const Case cases[] = {
        {GGML_TYPE_F16, 256, 16, 2, 20224, 1, 20001},   // Qwen3.6 full-attention layer, padded view
        {GGML_TYPE_Q8_0, 256, 16, 2, 5120, 1, 5000},
        {GGML_TYPE_Q4_0, 256, 16, 2, 5120, 1, 5000},
        {GGML_TYPE_F16, 512, 16, 2, 4352, 1, 4200},     // Gemma 4 global layer
        {GGML_TYPE_F16, 256, 16, 4, 3072, 3, 3000},     // UI-Mate, three draft tokens
        {GGML_TYPE_F32, 64, 8, 8, 700, 2, 650},         // no grouping
        {GGML_TYPE_F16, 40, 4, 1, 300, 1, 257},         // head dim off the SIMD width
        {GGML_TYPE_F16, 256, 16, 2, 33, 1, 33},         // one cell past a block
        {GGML_TYPE_F16, 256, 16, 2, 1, 1, 1},
        {GGML_TYPE_F16, 128, 32, 8, 12, 12, 11},        // first token sees nothing
    };
    for (const auto & c : cases) {
        const float scale = 1.0f / std::sqrt(float(c.d));
        const Result one = run(c, 1, scale);
        const double k1_error = max_error(one.k1, one.reference) / one.value_scale;
        const double stock_error = max_error(one.stock, one.reference) / one.value_scale;
        std::printf("type=%s d=%lld heads=%lld/%lld n_kv=%lld tokens=%lld k1_error=%.3g stock_error=%.3g\n",
                    ggml_type_name(c.type), (long long) c.d, (long long) c.n_head, (long long) c.n_head_kv,
                    (long long) c.n_kv, (long long) c.n_tokens, k1_error, stock_error);
        // F32 accumulation over at most ~20K cells: a few float ulps of the value scale.
        require(k1_error < 2e-6, "K1 is not within fp32 rounding of the float64 reference");
        require(stock_error < 5e-3, "stock and reference disagree: the reference itself is suspect");
        for (int threads : {2, 3, 4, 8}) {
            const Result other = run(c, threads, scale);
            require(std::memcmp(other.k1.data(), one.k1.data(), one.k1.size() * sizeof(float)) == 0,
                    "K1 result depends on the thread count");
        }
    }
    test_sinks();
    test_config();
    test_unrepack_q4_0x8();
    test_unrepack_q4_kx8();
    test_native_voc_gate();
    // Declines: disabled, too many tokens for decode, unsupported features.
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 32);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 2, 64);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 32);
    require(!argus_ggml_decode_attention(ctx, q, k, k, mask, false, 1.0f), "K1 accepted a prefill batch");
    require(!argus_ggml_decode_attention(ctx, q, k, k, mask, true, 1.0f), "K1 accepted unsupported features");
    setenv("ARGUS_KV_CPU_ATTENTION", "stock", 1);
    auto * q1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 1);
    require(!argus_ggml_decode_attention(ctx, q1, k, k, mask, false, 1.0f), "K1 ran while disabled");
    ggml_free(ctx);
    std::printf("ok\n");
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
