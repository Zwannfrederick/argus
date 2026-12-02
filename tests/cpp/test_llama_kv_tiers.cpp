// One fixed token schedule through the patched llama.cpp library, logits of every step to a
// file. The caller runs it once per configuration (stock, K1, full mirror, split mirror) in
// separate processes, since ARGUS reads its environment while graphs are built, and compares.
// Usage: test_llama_kv_tiers MODEL.gguf KV_TYPE(f16|q8_0|q4_0) OUT.bin TEXT_FILE
// The text (at least ~700 tokens) is fed teacher-forced: random tokens make a small model
// chaotic enough that stock GPU and stock CPU attention already disagree on greedy tokens.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char * message) {
    if (!condition) { throw std::runtime_error(message); }
}

ggml_type parse_type(const std::string & text) {
    if (text == "f16") { return GGML_TYPE_F16; }
    if (text == "q8_0") { return GGML_TYPE_Q8_0; }
    if (text == "q4_0") { return GGML_TYPE_Q4_0; }
    throw std::runtime_error("KV type must be f16, q8_0 or q4_0");
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc == 5, "usage: MODEL KV_TYPE OUT.bin TEXT_FILE");
    const ggml_type kv_type = parse_type(argv[2]);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;  // layers on the GPU, KV on the host: what the tiers mirror
    if (const char * layers = std::getenv("ARGUS_TEST_GPU_LAYERS")) { model_params.n_gpu_layers = std::atoi(layers); }
    auto * model = llama_model_load_from_file(argv[1], model_params);
    require(model, "model load");
    const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model));

    auto params = llama_context_default_params();
    params.n_ctx = 1024;
    params.n_batch = 1024;
    params.n_ubatch = 256;
    params.n_seq_max = 1;
    params.n_threads = 4;
    params.n_threads_batch = 4;
    params.offload_kqv = false;  // host KV (-nkvo): the configuration the tiers manage
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.type_k = kv_type;
    params.type_v = kv_type;
    auto * ctx = llama_init_from_model(model, params);
    require(ctx, "context");

    std::FILE * out = std::fopen(argv[3], "wb");
    require(out, "open output");
    int steps = 0;
    auto * batch = llama_batch_ext_init(ctx);
    require(batch, "batch_ext_init");
    auto decode = [&](std::vector<llama_token> tokens) {
        llama_batch_ext_clear(batch);
        llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
        int32_t last_idx = -1;
        for (llama_token tok : tokens) {
            last_idx = llama_batch_ext_add_token(batch, 0, tok);
            require(last_idx >= 0, "batch_ext_add_token");
            require(llama_batch_ext_set_pos(batch, last_idx, &pos), "batch_ext_set_pos");
            ++pos;
        }
        require(last_idx >= 0 && llama_batch_ext_set_output_logits(batch, last_idx, true), "set_output_logits");
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode");
        const float * logits = llama_get_logits_ith(ctx, -1);
        require(std::fwrite(logits, sizeof(float), vocabulary, out) == static_cast<size_t>(vocabulary), "write");
        ++steps;
    };
    std::ifstream text_file(argv[4]);
    std::stringstream text_stream;
    text_stream << text_file.rdbuf();
    const std::string text = text_stream.str();
    std::vector<llama_token> text_tokens(text.size() + 16);
    const int n_text = llama_tokenize(llama_model_get_vocab(model), text.c_str(), static_cast<int32_t>(text.size()),
                                      text_tokens.data(), static_cast<int32_t>(text_tokens.size()), false, false);
    require(n_text >= 640, "text file must hold at least 640 tokens");
    int cursor = 600;
    auto token = [&](int) { return text_tokens[cursor++ % n_text]; };

    // 600-token prompt in 256-token ubatches (prefill), then single-token decode steps.
    std::vector<llama_token> prompt(text_tokens.begin(), text_tokens.begin() + 600);
    decode(prompt);
    for (int step = 0; step < 8; ++step) { decode({token(step)}); }

    // Crop the last positions and continue: the mirror must forget the removed cells.
    const llama_pos crop = static_cast<llama_pos>(prompt.size() * 5 / 6);
    require(llama_memory_seq_rm(llama_get_memory(ctx), 0, crop, -1), "crop");
    cursor = 500;  // the text right after the crop point
    decode({token(0), token(1), token(2), token(3)});
    for (int step = 0; step < 4; ++step) { decode({token(step)}); }

    // A prompt cache switching conversations: save, run another 300 tokens in their place,
    // restore the first. KV the restore does not bring back (here the other text's rows) must
    // not survive anywhere attention reads, the device mirror included.
    std::vector<uint8_t> saved(llama_state_get_size(ctx));
    const size_t written = llama_state_get_data(ctx, saved.data(), saved.size());
    require(written > 0, "state save");
    llama_memory_clear(llama_get_memory(ctx), true);
    decode(std::vector<llama_token>(text_tokens.begin() + 100, text_tokens.begin() + 400));
    llama_memory_clear(llama_get_memory(ctx), true);
    require(llama_state_set_data(ctx, saved.data(), written) == written, "state restore");
    for (int step = 0; step < 4; ++step) { decode({token(step)}); }

    // File-backed slot restore (POST /slots/0?action=save|restore path via llama_io_read_file):
    // dirty the GPU mirror with unrelated tokens, drop only sequence metadata (seq_rm), and
    // restore from file without zeroing tensor data — ~llama_io_read_file must refresh the mirror.
    const std::string slot_path = std::string(argv[3]) + ".slot";
    require(llama_state_seq_save_file(ctx, slot_path.c_str(), 0, nullptr, 0) > 0, "seq save file");
    require(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1), "seq_rm dirty");
    decode(std::vector<llama_token>(text_tokens.begin() + 200, text_tokens.begin() + 550));
    require(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1), "seq_rm restore");
    llama_token dummy_tok = 0;
    size_t n_tok_out = 0;
    require(llama_state_seq_load_file(ctx, slot_path.c_str(), 0, &dummy_tok, 1, &n_tok_out) > 0, "seq load file");
    std::remove(slot_path.c_str());
    for (int step = 0; step < 2; ++step) { decode({token(step)}); }

    std::fclose(out);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::printf("{\"kv_type\":\"%s\",\"steps\":%d,\"vocabulary\":%d}\n", argv[2], steps, vocabulary);
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "FAILED: %s\n", error.what());
    return 1;
}
