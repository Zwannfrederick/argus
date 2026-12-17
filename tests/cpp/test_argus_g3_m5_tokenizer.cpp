// ARGUS G3 M5 Independent Native Tokenizer Test (ZERO libllama.so!).
// Reads test cases (or runs built-in corpus) and dumps JSON token IDs, detok text,
// streaming UTF-8 assembly, EOG flags, and chat template output for 100% parity verification.

#include "argus_gguf_loader.h"
#include "argus_tokenizer.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace argus::native;

static std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o.push_back(static_cast<char>(c));
                }
        }
    }
    return o;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::cerr << "Usage: test_argus_g3_m5_tokenizer <model.gguf> <corpus_file> <out_json>\n";
        return 2;
    }
    const std::string model_path  = argv[1];
    const std::string corpus_path = argv[2];
    const std::string out_json    = argv[3];

    const auto t0 = std::chrono::steady_clock::now();
    LoaderOptions lopt{};
    lopt.map_tensors = false; // metadata only — zero weight mmap needed for tokenizer!
    std::unique_ptr<NativeGgufModel> gguf;
    auto lerr = NativeGgufModel::open(model_path, lopt, gguf);
    if (!lerr) { std::cerr << "FAIL open: " << lerr.message << "\n"; return 1; }

    std::unique_ptr<ArgusTokenizer> tok;
    auto terr = ArgusTokenizer::load(*gguf, tok);
    if (!terr) { std::cerr << "FAIL tok load: " << terr.error << "\n"; return 1; }
    const auto t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Parse corpus file: lines of "<name>\t<parse_special:0|1>\t<hex_utf8_payload>"
    struct Case { std::string name; bool parse_special; std::string text; };
    std::vector<Case> cases;
    {
        std::ifstream cf(corpus_path);
        std::string line;
        while (std::getline(cf, line)) {
            if (line.empty()) { continue; }
            const auto t1p = line.find('\t');
            const auto t2p = line.find('\t', t1p + 1);
            if (t1p == std::string::npos || t2p == std::string::npos) { continue; }
            Case c{};
            c.name = line.substr(0, t1p);
            c.parse_special = (line.substr(t1p + 1, t2p - t1p - 1) == "1");
            const std::string hex = line.substr(t2p + 1);
            c.text.reserve(hex.size() / 2);
            for (size_t i = 0; i + 1 < hex.size(); i += 2) {
                const uint8_t b = static_cast<uint8_t>(std::stoi(hex.substr(i, 2), nullptr, 16));
                c.text.push_back(static_cast<char>(b));
            }
            cases.push_back(std::move(c));
        }
    }

    std::ofstream jf(out_json);
    jf << std::fixed << std::setprecision(4);
    jf << "{\n"
       << "  \"engine\": \"argus_native\",\n"
       << "  \"vocab_size\": " << tok->vocab_size() << ",\n"
       << "  \"bos_token\": " << tok->bos_token() << ",\n"
       << "  \"eos_token\": " << tok->eos_token() << ",\n"
       << "  \"load_ms\": " << load_ms << ",\n"
       << "  \"eog_151643_to_151665\": [";
    for (int32_t id = 151643; id <= 151665; ++id) {
        jf << (id > 151643 ? "," : "") << (tok->is_eog(id) ? "true" : "false");
    }
    jf << "],\n  \"cases\": [\n";

    double total_enc_us = 0.0;
    size_t total_toks = 0;
    bool stream_ok = true;

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & c = cases[i];
        const auto te0 = std::chrono::steady_clock::now();
        const auto ids = tok->encode(c.text, /*add_special=*/true, c.parse_special);
        const auto te1 = std::chrono::steady_clock::now();
        const double enc_us = std::chrono::duration<double, std::micro>(te1 - te0).count();
        total_enc_us += enc_us;
        total_toks += ids.size();

        const std::string dec_full = tok->decode(ids.data(), ids.size(), false, c.parse_special);

        // Verify incremental StreamingUtf8Decoder matches batch decode byte-for-byte!
        StreamingUtf8Decoder sdec;
        std::string streamed;
        for (int32_t id : ids) {
            streamed += sdec.push(tok->token_to_piece(id, c.parse_special));
        }
        streamed += sdec.flush();
        if (streamed != dec_full) {
            stream_ok = false;
            std::cerr << "[FAIL] Streaming UTF-8 mismatch on case " << c.name << "\n";
        }

        jf << "    {\"name\": \"" << json_escape(c.name) << "\", \"parse_special\": "
           << (c.parse_special ? "true" : "false") << ", \"enc_us\": " << enc_us << ", \"ids\": [";
        for (size_t k = 0; k < ids.size(); ++k) { jf << (k ? "," : "") << ids[k]; }
        jf << "], \"roundtrip_exact\": " << (dec_full == c.text ? "true" : "false")
           << ", \"streaming_exact\": " << (streamed == dec_full ? "true" : "false") << "}"
           << (i + 1 < cases.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";

    // Chat template checks
    std::string chat_u, chat_su, chat_mt;
    tok->apply_chat_template({{"user", "Merhaba dünya!"}}, true, "", chat_u);
    tok->apply_chat_template({{"system", "Be concise."}, {"user", "2+2?"}}, true, "", chat_su);
    tok->apply_chat_template({{"user", "Hi"}, {"assistant", "Hello!"}, {"user", "Summarize."}}, true, "", chat_mt);

    std::string bad_out;
    const bool rejected_custom = !tok->apply_chat_template({{"user", "hi"}}, true, "{{ unsupported_jinja }}", bad_out).ok;

    jf << "  \"chat_templates\": {\n"
       << "    \"user_only\": \"" << json_escape(chat_u) << "\",\n"
       << "    \"sys_user\": \"" << json_escape(chat_su) << "\",\n"
       << "    \"multi_turn\": \"" << json_escape(chat_mt) << "\",\n"
       << "    \"rejected_unsupported_override\": " << (rejected_custom ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"total_encode_us\": " << total_enc_us << ",\n"
       << "  \"total_tokens\": " << total_toks << ",\n"
       << "  \"streaming_utf8_all_ok\": " << (stream_ok ? "true" : "false") << "\n"
       << "}\n";

    std::cout << "NATIVE_TOK ok: " << cases.size() << " cases, " << total_toks << " tokens in "
              << total_enc_us << " us (load=" << load_ms << " ms, stream_ok=" << stream_ok << ")\n";
    return (stream_ok && rejected_custom) ? 0 : 1;
}
