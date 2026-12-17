// Standalone G2.1 / G2.2 ARGUS Native GGUF Loader test suite.
// Compiled and linked STRICTLY WITHOUT libllama (proves G2.10 build & runtime independence).
#include "argus_gguf_loader.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace argus::native;

namespace {

int count_open_fds() {
    int count = 0;
    if (DIR * d = opendir("/proc/self/fd")) {
        while (struct dirent * ent = readdir(d)) {
            if (ent->d_name[0] != '.') { ++count; }
        }
        closedir(d);
    }
    return count;
}

struct BufWriter {
    std::vector<uint8_t> buf;
    void u8(uint8_t v)   { buf.push_back(v); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF)); }
    void i32(int32_t v)  { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF)); }
    void i64(int64_t v)  { u64(static_cast<uint64_t>(v)); }
    void str(const std::string & s) {
        u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string & k, const std::string & v) {
        str(k); u32(8 /* GGUF_TYPE_STRING */); str(v);
    }
    void kv_u32(const std::string & k, uint32_t v) {
        str(k); u32(4 /* GGUF_TYPE_UINT32 */); u32(v);
    }
    void kv_u64(const std::string & k, uint64_t v) {
        str(k); u32(10 /* GGUF_TYPE_UINT64 */); u64(v);
    }
    void pad_to(size_t align) {
        while (align > 1 && (buf.size() % align) != 0) { buf.push_back(0); }
    }
    void write_file(const fs::path & p) const {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        assert(f.good());
        f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        assert(f.good());
    }
};

// Helper to emit a valid minimal GGUF v3 file with optional split metadata and tensors.
struct SynthTensor {
    std::string          name;
    std::vector<int64_t> dims;
    int32_t              type;     // 0=F32, 1=F16, 2=Q4_0
    uint64_t             offset;
    std::vector<uint8_t> payload;
};

void write_synth_gguf(
        const fs::path &                 path,
        const std::string &              arch,
        uint32_t                         alignment,
        int                              split_no,
        int                              split_count,
        int                              split_tensors_total,
        const std::vector<SynthTensor> & tensors,
        bool                             truncate_data_bytes = false) {
    BufWriter w;
    w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
    w.u32(3); // version 3
    w.u64(tensors.size());
    uint64_t n_kv = 1; // general.architecture
    if (alignment != 32)          { ++n_kv; }
    if (split_count > 1)          { n_kv += 2; }
    if (split_tensors_total >= 0) { ++n_kv; }
    w.u64(n_kv);

    w.kv_str("general.architecture", arch);
    if (alignment != 32)          { w.kv_u32("general.alignment", alignment); }
    if (split_count > 1) {
        w.kv_u32("split.no", static_cast<uint32_t>(split_no));
        w.kv_u32("split.count", static_cast<uint32_t>(split_count));
    }
    if (split_tensors_total >= 0) {
        w.kv_u64("split.tensors.count", static_cast<uint64_t>(split_tensors_total));
    }

    for (const auto & t : tensors) {
        w.str(t.name);
        w.u32(static_cast<uint32_t>(t.dims.size()));
        for (int64_t d : t.dims) { w.i64(d); }
        w.i32(t.type);
        w.u64(t.offset);
    }

    const size_t align = (alignment > 0 && (alignment & (alignment - 1)) == 0) ? alignment : 32;
    if (!tensors.empty()) {
        w.pad_to(align);
        for (const auto & t : tensors) {
            w.buf.insert(w.buf.end(), t.payload.begin(), t.payload.end());
            w.pad_to(align);
        }
        if (truncate_data_bytes && w.buf.size() > 8) {
            w.buf.resize(w.buf.size() - 8);
        }
    }
    w.write_file(path);
}

void expect_fail(const fs::path & p, const char * label, const LoaderOptions & opts = {}) {
    std::unique_ptr<NativeGgufModel> m;
    const LoaderError err = NativeGgufModel::open(p.string(), opts, m);
    if (err.ok() || m != nullptr) {
        std::cerr << "FAIL [" << label << "]: expected error but succeeded!\n";
        std::exit(1);
    }
    std::cout << "PASS [reject:" << label << "] code=" << static_cast<int>(err.code)
              << " msg=" << err.message << "\n";
}

void test_synthetic_security_and_shards(const fs::path & tmp) {
    const int fd_before = count_open_fds();

    // 1. Truncated header (< 24 bytes)
    {
        BufWriter w;
        w.buf = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
        auto p = tmp / "trunc_hdr.gguf";
        w.write_file(p);
        expect_fail(p, "truncated_header");
    }

    // 2. Bad magic & bad version
    {
        BufWriter w;
        w.buf = {'B', 'A', 'D', '!'};
        w.u32(3); w.u64(0); w.u64(0);
        auto p = tmp / "bad_magic.gguf";
        w.write_file(p);
        expect_fail(p, "bad_magic");
    }
    {
        BufWriter w;
        w.buf = {'G', 'G', 'U', 'F'};
        w.u32(99); w.u64(0); w.u64(0);
        auto p = tmp / "bad_ver.gguf";
        w.write_file(p);
        expect_fail(p, "bad_version");
    }

    // 3. DoS cap: huge n_kv and huge n_tensors
    {
        BufWriter w;
        w.buf = {'G', 'G', 'U', 'F'};
        w.u32(3); w.u64(0); w.u64(50'000'000ULL);
        auto p = tmp / "dos_nkv.gguf";
        w.write_file(p);
        expect_fail(p, "dos_n_kv_cap");
    }
    {
        BufWriter w;
        w.buf = {'G', 'G', 'U', 'F'};
        w.u32(3); w.u64(50'000'000ULL); w.u64(0);
        auto p = tmp / "dos_ntensors.gguf";
        w.write_file(p);
        expect_fail(p, "dos_n_tensors_cap");
    }

    // 4. DoS cap: oversized string claiming 512 MiB
    {
        BufWriter w;
        w.buf = {'G', 'G', 'U', 'F'};
        w.u32(3); w.u64(0); w.u64(1);
        w.u64(512ULL << 20); // giant key length
        w.buf.resize(w.buf.size() + 64, 'a');
        auto p = tmp / "dos_giant_str.gguf";
        w.write_file(p);
        expect_fail(p, "dos_oversized_string");
    }

    // 5. Invalid alignment (non-power-of-two 48 and excessive 4 MiB)
    {
        auto p = tmp / "bad_align48.gguf";
        write_synth_gguf(p, "qwen2", 48, 0, 1, -1, {});
        expect_fail(p, "invalid_alignment_48");
    }
    {
        auto p = tmp / "bad_align4m.gguf";
        write_synth_gguf(p, "qwen2", 4u << 20, 0, 1, -1, {});
        expect_fail(p, "invalid_alignment_4mib");
    }

    // 6. Invalid dimensions: zero dim, negative dim, >4 dims, integer overflow
    {
        auto p = tmp / "zero_dim.gguf";
        write_synth_gguf(p, "qwen2", 32, 0, 1, -1, {{"w", {0, 4}, 0, 0, {}}});
        expect_fail(p, "zero_dimension");
    }
    {
        auto p = tmp / "neg_dim.gguf";
        write_synth_gguf(p, "qwen2", 32, 0, 1, -1, {{"w", {-8, 4}, 0, 0, {}}});
        expect_fail(p, "negative_dimension");
    }
    {
        auto p = tmp / "too_many_dims.gguf";
        write_synth_gguf(p, "qwen2", 32, 0, 1, -1, {{"w", {2, 2, 2, 2, 2}, 0, 0, {}}});
        expect_fail(p, "ndims_gt_4");
    }
    {
        auto p = tmp / "overflow_dims.gguf";
        write_synth_gguf(p, "qwen2", 32, 0, 1, -1, {{"w", {1LL << 40, 1LL << 40}, 0, 0, {}}});
        expect_fail(p, "int64_dim_overflow");
    }

    // 7. Invalid block alignment (Q4_0 requires ne[0] % 32 == 0)
    {
        auto p = tmp / "bad_block_align.gguf";
        write_synth_gguf(p, "qwen2", 32, 0, 1, -1, {{"w", {30, 2}, 2 /* Q4_0 */, 0, std::vector<uint8_t>(64, 0)}});
        expect_fail(p, "invalid_q4_0_block_alignment");
    }

    // 8. Unsupported quantization type (999)
    {
        auto p = tmp / "bad_quant.gguf";
        write_synth_gguf(p, "qwen2", 32, 0, 1, -1, {{"w", {32, 2}, 999, 0, std::vector<uint8_t>(64, 0)}});
        expect_fail(p, "unsupported_quantization");
    }

    // 9. Out-of-bounds / truncated tensor payload (gguf_init_from_file no_alloc misses this!)
    {
        auto p = tmp / "trunc_payload.gguf";
        write_synth_gguf(p, "qwen2", 32, 0, 1, -1, {{"w", {32, 4}, 0 /* F32 = 512 B */, 0, std::vector<uint8_t>(512, 7)}}, true);
        expect_fail(p, "truncated_tensor_data_oob");
    }

    // 10. Invalid / misaligned tensor offset
    {
        auto p = tmp / "bad_offset.gguf";
        write_synth_gguf(p, "qwen2", 32, 0, 1, -1, {{"w", {8}, 0 /* F32 = 32 B */, 16 /* misaligned */, std::vector<uint8_t>(64, 1)}});
        expect_fail(p, "invalid_tensor_offset");
    }

    // 11. Duplicate tensor name in single shard
    {
        auto p = tmp / "dup_tensor.gguf";
        write_synth_gguf(p, "qwen2", 32, 0, 1, -1, {
            {"dup.weight", {8}, 0, 0, std::vector<uint8_t>(32, 1)},
            {"dup.weight", {8}, 0, 32, std::vector<uint8_t>(32, 2)},
        });
        expect_fail(p, "duplicate_tensor_single_shard");
    }

    // 12. Valid 2-shard model + missing shard + inconsistent shard metadata + cross-shard duplicate
    {
        auto s1 = tmp / "testsplit-00001-of-00002.gguf";
        auto s2 = tmp / "testsplit-00002-of-00002.gguf";
        std::vector<uint8_t> p1(64, 0x11), p2(64, 0x22);
        write_synth_gguf(s1, "qwen2", 32, 0, 2, 2, {{"blk.0.w", {16}, 0, 0, p1}});
        // Missing shard 2 -> must reject cleanly
        expect_fail(s1, "missing_shard_2_of_2");

        // Inconsistent architecture on shard 2 -> partial-init must roll back shard 1's mmap & fd!
        write_synth_gguf(s2, "gemma4", 32, 1, 2, 2, {{"blk.1.w", {16}, 0, 0, p2}});
        expect_fail(s1, "inconsistent_shard_arch");

        // Duplicate tensor across shards -> must reject & clean up
        write_synth_gguf(s2, "qwen2", 32, 1, 2, 2, {{"blk.0.w", {16}, 0, 0, p2}});
        expect_fail(s1, "duplicate_tensor_across_shards");

        // Inconsistent split.tensors.count
        write_synth_gguf(s2, "qwen2", 32, 1, 2, 99, {{"blk.1.w", {16}, 0, 0, p2}});
        expect_fail(s1, "inconsistent_split_tensors_count");

        // Now write valid shard 2 and open from BOTH shard 1 and shard 2!
        write_synth_gguf(s2, "qwen2", 32, 1, 2, 2, {{"blk.1.w", {16}, 0, 0, p2}});
        for (const auto & entry_path : {s1, s2}) {
            std::unique_ptr<NativeGgufModel> m;
            LoaderError err = NativeGgufModel::open(entry_path.string(), LoaderOptions{}, m);
            if (!err.ok() || !m) {
                std::cerr << "FAIL [valid_2shard]: " << err.message << "\n";
                std::exit(1);
            }
            assert(m->shards().size() == 2);
            assert(m->tensor_count() == 2);
            assert(m->total_tensor_bytes() == 128);
            assert(m->is_mapped());
            const TensorDesc * t0 = m->find_tensor("blk.0.w");
            const TensorDesc * t1 = m->find_tensor("blk.1.w");
            assert(t0 && t1);
            assert(t0->shard_index == 0 && t1->shard_index == 1);
            const uint8_t * d0 = m->tensor_data(*t0);
            const uint8_t * d1 = m->tensor_data(*t1);
            assert(d0 && d1 && d0[0] == 0x11 && d0[63] == 0x11 && d1[0] == 0x22 && d1[63] == 0x22);
            uint64_t h0_map = 0, h0_pread = 0;
            assert(m->tensor_content_hash64(*t0, h0_map).ok());
            m->unmap();
            assert(!m->is_mapped() && m->tensor_data(*t0) == nullptr);
            // Re-open in inspect-only mode (no mmap) and confirm identical content hash via pread
            std::unique_ptr<NativeGgufModel> mi;
            LoaderOptions io; io.map_tensors = false;
            assert(NativeGgufModel::open(entry_path.string(), io, mi).ok());
            assert(!mi->is_mapped() && mi->total_mapped_bytes() == 0);
            assert(mi->tensor_content_hash64(*mi->find_tensor("blk.0.w"), h0_pread).ok());
            assert(h0_map == h0_pread);
        }
        std::cout << "PASS [valid_2shard_and_inspect_vs_mmap_parity]\n";
    }

    const int fd_after = count_open_fds();
    if (fd_after != fd_before) {
        std::cerr << "FAIL [fd_leak]: before=" << fd_before << " after=" << fd_after << "\n";
        std::exit(1);
    }
    std::cout << "PASS [zero_fd_leak_after_partial_init_and_unmap] fds=" << fd_after << "\n";
}

void test_real_model(const std::string & model_path) {
    const int fd_before = count_open_fds();
    for (int rep = 0; rep < 2; ++rep) {
        LoaderOptions opts;
        opts.map_tensors = (rep == 1);
        std::unique_ptr<NativeGgufModel> m;
        const LoaderError err = NativeGgufModel::open(model_path, opts, m);
        if (!err.ok() || !m) {
            std::cerr << "FAIL [real_model:" << model_path << "]: " << err.message << "\n";
            std::exit(1);
        }
        assert(!m->metadata().architecture.empty());
        assert(m->tensor_count() > 0);
        assert(m->total_tensor_bytes() > 0);
        if (opts.map_tensors) {
            assert(m->is_mapped());
            assert(m->total_mapped_bytes() >= m->total_tensor_bytes());
            const TensorDesc & first = m->tensors().front();
            const TensorDesc & last  = m->tensors().back();
            assert(m->tensor_data(first) != nullptr);
            assert(m->tensor_data(last)  != nullptr);
        } else {
            assert(!m->is_mapped());
            assert(m->total_mapped_bytes() == 0);
        }
        if (rep == 1) {
            std::cout << "PASS [real_model] path=" << fs::path(model_path).filename().string()
                      << " arch=" << m->metadata().architecture
                      << " shards=" << m->shards().size()
                      << " tensors=" << m->tensor_count()
                      << " tensor_MiB=" << (m->total_tensor_bytes() / 1048576.0)
                      << " mapped_MiB=" << (m->total_mapped_bytes() / 1048576.0)
                      << " layers=" << m->metadata().block_count
                      << " vocab=" << m->metadata().vocab_size << "\n";
        }
    }
    const int fd_after = count_open_fds();
    assert(fd_after == fd_before);
}

} // namespace

int main(int argc, char ** argv) {
    const fs::path tmp = fs::temp_directory_path() / "argus_native_loader_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    test_synthetic_security_and_shards(tmp);
    fs::remove_all(tmp);

    for (int i = 1; i < argc; ++i) {
        test_real_model(argv[i]);
    }
    std::cout << "ALL test_argus_native_loader PASSED\n";
    return 0;
}
