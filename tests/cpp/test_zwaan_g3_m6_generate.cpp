// Zwaan G3 M6 End-to-End Completely libllama-Free Native Text Generation!
// Loads GGUF -> applies ChatML template -> tokenizes with ZwaanTokenizer -> runs Qwen2Runner
// -> greedy samples with EOS/stop-string/max-tokens/context-limit/cancellation -> streams UTF-8 text.
// Compiled, linked, and executed with ZERO libllama.so!

#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"
#include "ggml-backend.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace zwaan::native;

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(c, msg) do { if (c) { ++g_pass; } else { ++g_fail; std::cerr << "[FAIL] " << (msg) << "\n"; } } while (0)

static bool check_no_libllama_loaded() {
    std::ifstream f("/proc/self/maps");
    std::string line;
    while (std::getline(f, line)) {
        if (line.find("libllama") != std::string::npos) { return false; }
    }
    return true;
}

static bool is_valid_utf8(const std::string & s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        size_t need = 0;
        if (b0 < 0x80u) { need = 1; }
        else if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u) { need = 2; }
        else if ((b0 & 0xF0u) == 0xE0u) { need = 3; }
        else if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u) { need = 4; }
        else { return false; }
        if (i + need > n) { return false; }
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<uint8_t>(s[i + k]) & 0xC0u) != 0x80u) { return false; }
        }
        i += need;
    }
    return true;
}

struct GenOutcome {
    bool        ok           = false;
    std::string text;
    std::string stop_reason;
    size_t      prompt_toks  = 0;
    size_t      gen_toks     = 0;
    double      ttft_ms      = 0.0;
    double      decode_tok_s = 0.0;
};

static GenOutcome generate_greedy(
        Qwen2Runner &                    runner,
        const ZwaanTokenizer &           tok,
        const std::vector<ChatMessage> & messages,
        size_t                           max_tokens,
        const std::vector<std::string> & stop_strings,
        int                              cancel_after_step = -1) {
    GenOutcome out{};
    runner.reset();
    runner.reset_cancel();

    std::string prompt;
    auto tr = tok.apply_chat_template(messages, true, "", prompt);
    if (!tr.ok) { out.stop_reason = "template_error: " + tr.error; return out; }

    const auto ids = tok.encode(prompt, /*add_special=*/true, /*parse_special=*/true);
    out.prompt_toks = ids.size();

    const auto t0 = std::chrono::steady_clock::now();
    auto er = runner.eval_tokens(ids.data(), ids.size(), 0, true);
    const auto t1 = std::chrono::steady_clock::now();
    out.ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!er.ok()) {
        out.stop_reason = "prefill_error: " + er.error;
        return out;
    }

    StreamingUtf8Decoder sdec;
    int32_t pos = static_cast<int32_t>(ids.size());
    const auto td0 = std::chrono::steady_clock::now();
    out.stop_reason = "max_tokens";

    for (size_t step = 0; step < max_tokens; ++step) {
        int32_t next_id = -1;
        auto sr = runner.sample_greedy(-1, next_id);
        if (!sr.ok()) { out.stop_reason = "sample_error"; return out; }

        if (tok.is_eog(next_id)) {
            out.stop_reason = "eos";
            break;
        }
        const std::string piece = sdec.push(tok.token_to_piece(next_id, false));
        out.text += piece;
        out.gen_toks++;

        bool hit_stop = false;
        for (const auto & st : stop_strings) {
            if (!st.empty() && out.text.size() >= st.size() &&
                out.text.compare(out.text.size() - st.size(), st.size(), st) == 0) {
                out.text.resize(out.text.size() - st.size());
                out.stop_reason = "stop_string";
                hit_stop = true;
                break;
            }
        }
        if (hit_stop) { break; }

        if (cancel_after_step >= 0 && static_cast<int>(step) == cancel_after_step) {
            runner.cancel();
        }

        if (step + 1 < max_tokens) {
            auto dr = runner.eval_tokens(&next_id, 1, pos, true);
            if (dr.status == ExecStatus::Cancelled) {
                out.stop_reason = "cancelled";
                break;
            }
            if (dr.status == ExecStatus::ContextOverflow) {
                out.stop_reason = "context_limit";
                break;
            }
            if (!dr.ok()) {
                out.stop_reason = "decode_error: " + dr.error;
                return out;
            }
            ++pos;
        }
    }
    out.text += sdec.flush();
    const auto td1 = std::chrono::steady_clock::now();
    const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    out.decode_tok_s = (out.gen_toks > 1 && dec_ms > 0.0) ? ((out.gen_toks - 1) * 1000.0 / dec_ms) : 0.0;
    out.ok = true;
    return out;
}

int main(int argc, char ** argv) {
    const std::string model_path = (argc > 1)
        ? argv[1]
        : "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf";

    ggml_backend_load_all();
    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            gpu_dev = d;
            break;
        }
    }

    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = 99;
    wopt.gpu_device   = gpu_dev;
    std::unique_ptr<NativeWeightModel> model;
    auto wr = NativeWeightModel::load(model_path, wopt, model);
    CHECK(wr.ok && model != nullptr, "load model: " + wr.error);
    if (!wr.ok) { return 1; }

    std::unique_ptr<ZwaanTokenizer> tok;
    auto tr = ZwaanTokenizer::load(model->gguf(), tok);
    CHECK(tr.ok && tok != nullptr, "load tokenizer: " + tr.error);
    if (!tr.ok) { return 1; }

    Qwen2ContextConfig ccfg{};
    ccfg.n_ctx = 512;
    ccfg.n_ubatch = 256;
    ccfg.kv_type_k = GGML_TYPE_F16;
    ccfg.kv_type_v = GGML_TYPE_F16;
    ccfg.kv_offload = (gpu_dev != nullptr);
    std::unique_ptr<Qwen2Runner> runner;
    auto cr = Qwen2Runner::create(*model, ccfg, runner);
    CHECK(cr.ok() && runner != nullptr, "create runner: " + cr.error);
    if (!cr.ok()) { return 1; }

    // 1. English ChatML full generation until EOS
    auto en = generate_greedy(*runner, *tok,
        {{"user", "Explain in one clear sentence why memory bandwidth limits LLM token generation."}},
        96, {});
    CHECK(en.ok && en.gen_toks > 5 && is_valid_utf8(en.text), "English E2E generation failed");
    CHECK(en.stop_reason == "eos" || en.stop_reason == "max_tokens", "Unexpected stop reason: " + en.stop_reason);
    std::cout << "\n[M6 EN] stop=" << en.stop_reason << " prompt=" << en.prompt_toks
              << " gen=" << en.gen_toks << " ttft=" << std::fixed << std::setprecision(1)
              << en.ttft_ms << "ms decode=" << en.decode_tok_s << " tok/s\n  > " << en.text << "\n";

    // 2. Turkish ChatML full generation (tests streaming multi-byte UTF-8 Turkish chars!)
    auto tr_out = generate_greedy(*runner, *tok,
        {{"user", "Bellek bant genişliği yapay zeka hızını neden sınırlar? Kısa ve net açıkla."}},
        96, {});
    CHECK(tr_out.ok && tr_out.gen_toks > 5 && is_valid_utf8(tr_out.text), "Turkish E2E UTF-8 generation failed");
    std::cout << "\n[M6 TR] stop=" << tr_out.stop_reason << " prompt=" << tr_out.prompt_toks
              << " gen=" << tr_out.gen_toks << " ttft=" << tr_out.ttft_ms
              << "ms decode=" << tr_out.decode_tok_s << " tok/s\n  > " << tr_out.text << "\n";

    // 3. Stop-string termination
    auto stopped = generate_greedy(*runner, *tok,
        {{"user", "Count from 1 to 10 separated by commas."}},
        64, {", 5"});
    CHECK(stopped.ok && stopped.stop_reason == "stop_string", "Stop-string termination failed: " + stopped.stop_reason);
    std::cout << "\n[M6 STOP] stop=" << stopped.stop_reason << " gen=" << stopped.gen_toks
              << "\n  > " << stopped.text << "\n";

    // 4. Mid-decode cancellation + recovery
    auto cancelled = generate_greedy(*runner, *tok,
        {{"user", "Write a short paragraph about compilers."}},
        64, {}, /*cancel_after_step=*/5);
    CHECK(cancelled.ok && cancelled.stop_reason == "cancelled" && cancelled.gen_toks == 6,
          "Cancel failed: reason=" + cancelled.stop_reason + " toks=" + std::to_string(cancelled.gen_toks));
    CHECK(!runner->is_invalid(), "Append-only cancel must NOT invalidate context");
    // Reuse context cleanly after cancel!
    auto recovered = generate_greedy(*runner, *tok,
        {{"user", "Say OK."}}, 16, {});
    CHECK(recovered.ok && recovered.gen_toks >= 1, "Recovery after cancel failed");

    // 5. Context limit tests: prefill overflow (n_ctx=30) + mid-decode context_limit (n_ctx=50)
    {
        Qwen2ContextConfig tiny_cfg = ccfg;
        tiny_cfg.n_ctx = 30;
        tiny_cfg.n_ubatch = 30;
        std::unique_ptr<Qwen2Runner> tiny_runner;
        CHECK(Qwen2Runner::create(*model, tiny_cfg, tiny_runner).ok(), "tiny n_ctx=30 create failed");
        auto pf_lim = generate_greedy(*tiny_runner, *tok, {{"user", "Count from 1 to 100 separated by commas."}}, 64, {});
        CHECK(!pf_lim.ok && pf_lim.stop_reason.find("context overflow") != std::string::npos,
              "Expected prefill context overflow, got " + pf_lim.stop_reason);

        tiny_cfg.n_ctx = 50;
        tiny_cfg.n_ubatch = 50;
        std::unique_ptr<Qwen2Runner> dec_runner;
        CHECK(Qwen2Runner::create(*model, tiny_cfg, dec_runner).ok(), "tiny n_ctx=50 create failed");
        auto dec_lim = generate_greedy(*dec_runner, *tok, {{"user", "Count from 1 to 100 separated by commas."}}, 64, {});
        CHECK(dec_lim.ok && dec_lim.stop_reason == "context_limit",
              "Expected mid-decode context_limit stop, got " + dec_lim.stop_reason);
    }

    // 6. Runtime zero-libllama proof
    CHECK(check_no_libllama_loaded(), "libllama MUST NOT be loaded in process memory!");

    std::cout << "\nM6 SUMMARY: " << g_pass << " passed, " << g_fail << " failed (runtime libllama: ABSENT)\n";
    return g_fail == 0 ? 0 : 1;
}
