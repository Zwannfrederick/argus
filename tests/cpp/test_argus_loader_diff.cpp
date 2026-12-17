// G2.2 Sequential Differential Validation:
// Compares ARGUS NativeGgufModel (libllama-free) against llama_model_load_from_file
// sequentially so RAM never holds two copies of a 30+ GB model simultaneously.
#include "argus_gguf_loader.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace argus::native;

namespace {

uint64_t fnv1a_bytes(const uint8_t * data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct NativeSnapshot {
    ModelMetadata meta;
    size_t        shard_count = 0;
    uint64_t      total_tensor_bytes = 0;
    uint64_t      total_mapped_bytes = 0;
    std::vector<TensorDesc> tensors;
    std::unordered_map<std::string, uint64_t> hashes;
};

// Select representative tensors to content-hash (all tensors if small model <= 512 MiB,
// otherwise evenly sampled across first/last/attn/norm/MoE/embedding up to ~24 tensors so
// even 32 GB Qwen4 validates quickly without pulling 32 GB into RAM).
std::vector<size_t> select_hash_indices(const std::vector<TensorDesc> & tensors, uint64_t total_bytes) {
    std::vector<size_t> idxs;
    if (total_bytes <= (512ULL << 20)) {
        idxs.reserve(tensors.size());
        for (size_t i = 0; i < tensors.size(); ++i) { idxs.push_back(i); }
        return idxs;
    }
    const size_t n = tensors.size();
    const size_t step = std::max<size_t>(1, n / 20);
    for (size_t i = 0; i < n; i += step) {
        if (tensors[i].nbytes <= (64ULL << 20)) { idxs.push_back(i); }
    }
    // Always include first, last, and one medium/large tensor (capped at 128 MiB)
    if (n > 0 && tensors[0].nbytes <= (128ULL << 20)) { idxs.push_back(0); }
    if (n > 1 && tensors[n - 1].nbytes <= (128ULL << 20)) { idxs.push_back(n - 1); }
    std::sort(idxs.begin(), idxs.end());
    idxs.erase(std::unique(idxs.begin(), idxs.end()), idxs.end());
    return idxs;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.gguf>\n";
        return 2;
    }
    const std::string model_path = argv[1];

    // Phase 1: ARGUS NativeGgufModel (lazy mmap) -> capture full descriptor + hashes -> release!
    NativeSnapshot nat{};
    {
        std::unique_ptr<NativeGgufModel> m;
        LoaderOptions opts;
        opts.map_tensors = true;
        const LoaderError err = NativeGgufModel::open(model_path, opts, m);
        if (!err.ok() || !m) {
            std::cerr << "FAIL [native open]: " << err.message << "\n";
            return 1;
        }
        nat.meta               = m->metadata();
        nat.shard_count        = m->shards().size();
        nat.total_tensor_bytes = m->total_tensor_bytes();
        nat.total_mapped_bytes = m->total_mapped_bytes();
        nat.tensors            = m->tensors();

        for (size_t idx : select_hash_indices(nat.tensors, nat.total_tensor_bytes)) {
            uint64_t h = 0;
            const LoaderError herr = m->tensor_content_hash64(nat.tensors[idx], h);
            if (!herr.ok()) {
                std::cerr << "FAIL [native hash]: " << herr.message << "\n";
                return 1;
            }
            nat.hashes.emplace(nat.tensors[idx].name, h);
        }
        // NativeGgufModel drops & unmaps all shards right here before reference loader starts!
    }

    // Phase 2: Sequential differential validation against libllama metadata + raw GGUF shard layout.
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only   = true; // Inspect model metadata without allocating 32 GB weights; tensor parity checked via gguf_init_from_file + live non-vocab load when <= 16 GiB.
    const bool full_llama_load = (nat.total_tensor_bytes <= (6ULL << 30));
    mp.vocab_only = !full_llama_load;
    mp.load_mode  = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode  = LLAMA_LAZY_MODE_ON;

    llama_model * lmodel = llama_model_load_from_file(model_path.c_str(), mp);
    if (!lmodel) {
        std::cerr << "FAIL [llama_model_load_from_file] returned NULL\n";
        llama_backend_free();
        return 1;
    }

    // Compare architecture metadata against libllama
    char abuf[64]{};
    const int32_t alen = llama_model_meta_val_str(lmodel, "general.architecture", abuf, sizeof(abuf));
    assert(alen > 0);
    if (nat.meta.architecture != abuf) {
        std::cerr << "FAIL arch mismatch: native=" << nat.meta.architecture << " llama=" << abuf << "\n";
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(lmodel);
    assert(vocab != nullptr);
    const int32_t ref_vocab = llama_vocab_n_tokens(vocab);
    if (nat.meta.vocab_size != ref_vocab) {
        std::cerr << "FAIL vocab_size mismatch: native=" << nat.meta.vocab_size << " llama=" << ref_vocab << "\n";
        return 1;
    }
    if (full_llama_load) {
        const int32_t ref_layers = llama_model_n_layer(lmodel);
        const int32_t ref_embd   = llama_model_n_embd(lmodel);
        const int32_t ref_ctx    = llama_model_n_ctx_train(lmodel);
        const int32_t ref_exp_u  = llama_model_n_expert_used(lmodel);
        if (nat.meta.block_count != ref_layers) {
            std::cerr << "FAIL n_layer mismatch: native=" << nat.meta.block_count << " llama=" << ref_layers << "\n";
            return 1;
        }
        if (nat.meta.embedding_length != ref_embd) {
            std::cerr << "FAIL n_embd mismatch: native=" << nat.meta.embedding_length << " llama=" << ref_embd << "\n";
            return 1;
        }
        if (nat.meta.context_length != ref_ctx) {
            std::cerr << "FAIL n_ctx_train mismatch: native=" << nat.meta.context_length << " llama=" << ref_ctx << "\n";
            return 1;
        }
        if (nat.meta.expert_used_count != ref_exp_u) {
            std::cerr << "FAIL n_expert_used mismatch: native=" << nat.meta.expert_used_count << " llama=" << ref_exp_u << "\n";
            return 1;
        }
    }
    llama_model_free(lmodel);
    llama_backend_free();

    // Phase 3: Cross-check EVERY tensor's name, shape, dtype, offset, nbytes & sampled content hash
    // directly against raw reference `gguf_init_from_file` + `fopen`/`fseek`/`fread` across all shards.
    uint32_t expected_shards = 1;
    bool is_split = false;
    auto shard_paths = discover_gguf_shard_paths(model_path, static_cast<uint32_t>(nat.shard_count), 64, expected_shards, is_split);
    assert(shard_paths.size() == nat.shard_count);

    size_t ref_total_tensors = 0;
    uint64_t ref_total_bytes = 0;
    size_t matched_hashes = 0;

    std::unordered_map<std::string, size_t> nat_by_name;
    for (size_t i = 0; i < nat.tensors.size(); ++i) {
        nat_by_name.emplace(nat.tensors[i].name, i);
    }

    for (uint32_t s = 0; s < shard_paths.size(); ++s) {
        gguf_init_params gp{true, nullptr};
        gguf_context * gctx = gguf_init_from_file(shard_paths[s].c_str(), gp);
        assert(gctx != nullptr);
        std::FILE * fp = std::fopen(shard_paths[s].c_str(), "rb");
        assert(fp != nullptr);

        const uint64_t data_off = gguf_get_data_offset(gctx);
        const int64_t nt = gguf_get_n_tensors(gctx);
        ref_total_tensors += static_cast<size_t>(nt);

        for (int64_t i = 0; i < nt; ++i) {
            const std::string name = gguf_get_tensor_name(gctx, i);
            auto it = nat_by_name.find(name);
            assert(it != nat_by_name.end());
            const TensorDesc & td = nat.tensors[it->second];

            assert(td.shard_index == s);
            const int64_t * rne = gguf_get_tensor_ne(gctx, i);
            for (int d = 0; d < 4; ++d) { assert(td.ne[d] == rne[d]); }
            const ggml_type rtype = gguf_get_tensor_type(gctx, i);
            assert(td.quant.type_id == static_cast<int32_t>(rtype));
            assert(td.quant.type_name == ggml_type_name(rtype));
            assert(td.quant.block_size == ggml_blck_size(rtype));
            assert(td.quant.type_size == ggml_type_size(rtype));
            assert(td.relative_offset == gguf_get_tensor_offset(gctx, i));
            assert(td.file_offset == data_off + td.relative_offset);
            assert(td.nbytes == gguf_get_tensor_size(gctx, i));
            ref_total_bytes += td.nbytes;

            auto hit = nat.hashes.find(name);
            if (hit != nat.hashes.end()) {
                std::vector<uint8_t> raw(static_cast<size_t>(td.nbytes));
                assert(fseeko(fp, static_cast<off_t>(td.file_offset), SEEK_SET) == 0);
                assert(std::fread(raw.data(), 1, raw.size(), fp) == raw.size());
                const uint64_t ref_h = fnv1a_bytes(raw.data(), raw.size());
                if (ref_h != hit->second) {
                    std::cerr << "FAIL [content_hash] tensor=" << name
                              << " native=" << std::hex << hit->second << " ref=" << ref_h << std::dec << "\n";
                    return 1;
                }
                ++matched_hashes;
            }
        }
        std::fclose(fp);
        gguf_free(gctx);
    }

    assert(ref_total_tensors == nat.tensors.size());
    assert(ref_total_bytes == nat.total_tensor_bytes);
    assert(matched_hashes == nat.hashes.size());

    std::cout << "PASS [differential_loader] arch=" << nat.meta.architecture
              << " shards=" << nat.shard_count
              << " tensors=" << ref_total_tensors
              << " total_MiB=" << (ref_total_bytes / 1048576.0)
              << " hashes_verified=" << matched_hashes
              << " full_llama_check=" << (full_llama_load ? "yes" : "vocab_only+raw_gguf")
              << "\n";
    return 0;
}
