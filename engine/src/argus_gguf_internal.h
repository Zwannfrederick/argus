#pragma once
// Private internal helpers shared strictly between argus_gguf_loader.cpp and argus_gguf_kv.cpp.
// Links ONLY against libggml-base (ZERO libllama dependency).

#include "argus_gguf_loader.h"
#include "gguf.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace argus::native {

struct GgufDeleter {
    void operator()(gguf_context * ctx) const noexcept {
        if (ctx) { gguf_free(ctx); }
    }
};
using UniqueGguf = std::unique_ptr<gguf_context, GgufDeleter>;

struct NativeGgufModel::KvStore {
    UniqueGguf primary;
};

namespace detail {

std::optional<std::string>          safe_kv_str(const gguf_context * ctx, const char * key);
std::optional<int64_t>              safe_kv_i64(const gguf_context * ctx, const char * key);
std::optional<uint64_t>             safe_kv_u64(const gguf_context * ctx, const char * key);
std::optional<double>               safe_kv_f64(const gguf_context * ctx, const char * key);
std::optional<bool>                 safe_kv_bool(const gguf_context * ctx, const char * key);
std::optional<std::vector<int64_t>>     safe_kv_i64_array(const gguf_context * ctx, const char * key);
std::optional<std::vector<std::string>> safe_kv_str_array(const gguf_context * ctx, const char * key);
void populate_model_metadata(const gguf_context * gctx, uint32_t split_count, ModelMetadata & m);

} // namespace detail
} // namespace argus::native
