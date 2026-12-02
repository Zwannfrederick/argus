// Pure C++17 zero-dependency Native Value-of-Compute (VoC) gate loader and scorer.
// Supports both linear Q4_0-native probes (`voc_gate_q40.npz`) and 2-layer MLP reference
// gates (`voc_gate.npz`) with exact numerical parity against `argus_cache/voc.py`.
// Gate files are loaded ONLY from a trusted startup directory (`--argus-voc-dir` / `ARGUS_VOC_DIR`),
// never from per-request HTTP fields.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

struct ArgusVocDecision {
    double voc             = 0.0;
    int    moe_top_k       = 2;
    bool   enable_thinking = false;
};

struct ArgusVocGate {
    bool   valid            = false;
    bool   is_linear        = false;
    size_t hidden_dim       = 0;
    size_t mlp_hidden       = 0;
    size_t n_params         = 0;
    double tau_k4           = 0.0;
    double tau_k8           = 0.0;
    bool   use_logit        = false;
    double default_entropy  = 0.5;
    double default_max_prob = 0.8;
    std::string gate_file;
    std::string error;

    // Linear gate weights
    std::vector<float> linear_w;
    float              linear_b = 0.0f;

    // 2-layer MLP gate weights
    std::vector<float> norm_w;  // [H]
    std::vector<float> fc1_w;   // [M, H + 2]
    std::vector<float> fc1_b;   // [M]
    std::vector<float> fc2_w;   // [M]
    float              fc2_b = 0.0f;

    double predict(const float * h, size_t n, double entropy = -1.0, double max_prob = -1.0) const {
        if (!valid || !h || n != hidden_dim || hidden_dim == 0) {
            return 0.0;
        }
        double sq_sum = 0.0;
        for (size_t i = 0; i < hidden_dim; ++i) {
            const double v = static_cast<double>(h[i]);
            sq_sum += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(sq_sum / static_cast<double>(hidden_dim) + 1e-6);

        if (is_linear) {
            double dot = 0.0;
            for (size_t i = 0; i < hidden_dim; ++i) {
                dot += (static_cast<double>(h[i]) * inv_rms) * static_cast<double>(linear_w[i]);
            }
            const double logit = dot + static_cast<double>(linear_b);
            if (use_logit) {
                return logit;
            }
            const double clamped = std::max(-30.0, std::min(30.0, logit));
            return 1.0 / (1.0 + std::exp(-clamped));
        }

        const double ent = (entropy >= 0.0) ? entropy : default_entropy;
        const double mp  = (max_prob >= 0.0) ? max_prob : default_max_prob;
        const size_t in_dim = hidden_dim + 2;
        std::vector<double> x(in_dim);
        for (size_t i = 0; i < hidden_dim; ++i) {
            x[i] = (static_cast<double>(h[i]) * inv_rms) * static_cast<double>(norm_w[i]);
        }
        x[hidden_dim]     = ent;
        x[hidden_dim + 1] = mp;

        double out = static_cast<double>(fc2_b);
        for (size_t j = 0; j < mlp_hidden; ++j) {
            const float * row = fc1_w.data() + j * in_dim;
            double acc = static_cast<double>(fc1_b[j]);
            for (size_t i = 0; i < in_dim; ++i) {
                acc += x[i] * static_cast<double>(row[i]);
            }
            const double c = std::max(-40.0, std::min(40.0, acc));
            const double act = acc / (1.0 + std::exp(-c));
            out += act * static_cast<double>(fc2_w[j]);
        }
        return out;
    }

    ArgusVocDecision route(double voc, int think_k = 4) const {
        const int tk = (think_k == 4 || think_k == 8) ? think_k : 4;
        if (voc >= tau_k8) {
            return {voc, tk, true};
        }
        if (voc >= tau_k4) {
            return {voc, 4, false};
        }
        return {voc, 2, false};
    }
};

namespace argus_voc_detail {

inline uint16_t rd_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float f = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct NpyArray {
    std::vector<size_t> shape;
    std::vector<float>  data;
};

inline bool parse_npy(const uint8_t * buf, size_t len, NpyArray & out, std::string & err) {
    if (len < 10 || std::memcmp(buf, "\x93NUMPY", 6) != 0) {
        err = "invalid .npy magic";
        return false;
    }
    const uint8_t major = buf[6];
    size_t hdr_len = 0;
    size_t hdr_off = 0;
    if (major == 1) {
        hdr_len = rd_u16(buf + 8);
        hdr_off = 10;
    } else if (major == 2 || major == 3) {
        if (len < 12) { err = "truncated .npy v2/v3 header"; return false; }
        hdr_len = rd_u32(buf + 8);
        hdr_off = 12;
    } else {
        err = "unsupported .npy version";
        return false;
    }
    if (hdr_len > 65536 || hdr_off + hdr_len > len) {
        err = "corrupt .npy header length";
        return false;
    }
    const std::string hdr(reinterpret_cast<const char *>(buf + hdr_off), hdr_len);
    if (hdr.find("'fortran_order': True") != std::string::npos ||
        hdr.find("\"fortran_order\": True") != std::string::npos) {
        err = "fortran_order .npy not supported";
        return false;
    }

    int elem_kind = 0; // 4=f32, 8=f64, 2=f16
    if (hdr.find("<f4") != std::string::npos || hdr.find("|f4") != std::string::npos || hdr.find("=f4") != std::string::npos) {
        elem_kind = 4;
    } else if (hdr.find("<f8") != std::string::npos || hdr.find("=f8") != std::string::npos) {
        elem_kind = 8;
    } else if (hdr.find("<f2") != std::string::npos || hdr.find("=f2") != std::string::npos) {
        elem_kind = 2;
    } else {
        err = "unsupported .npy float dtype";
        return false;
    }

    const size_t sp = hdr.find("'shape'");
    const size_t sp2 = (sp == std::string::npos) ? hdr.find("\"shape\"") : sp;
    if (sp2 == std::string::npos) { err = "missing .npy shape"; return false; }
    const size_t lp = hdr.find('(', sp2);
    const size_t rp = (lp == std::string::npos) ? std::string::npos : hdr.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) { err = "malformed .npy shape"; return false; }

    out.shape.clear();
    size_t count = 1;
    size_t pos = lp + 1;
    while (pos < rp) {
        while (pos < rp && (hdr[pos] == ' ' || hdr[pos] == ',' || hdr[pos] == '\t')) { ++pos; }
        if (pos >= rp) { break; }
        if (hdr[pos] < '0' || hdr[pos] > '9') { err = "non-numeric .npy shape dim"; return false; }
        size_t dim = 0;
        while (pos < rp && hdr[pos] >= '0' && hdr[pos] <= '9') {
            if (dim > 10000000u) { err = ".npy shape dim overflow"; return false; }
            dim = dim * 10u + static_cast<size_t>(hdr[pos] - '0');
            ++pos;
        }
        out.shape.push_back(dim);
        if (dim > 0 && count > (size_t(16) << 20) / dim) { err = ".npy element count overflow"; return false; }
        count *= dim;
    }

    const size_t data_off = hdr_off + hdr_len;
    const size_t need_bytes = count * static_cast<size_t>(elem_kind);
    if (data_off + need_bytes > len) {
        err = "truncated .npy payload";
        return false;
    }

    out.data.resize(count);
    const uint8_t * raw = buf + data_off;
    for (size_t i = 0; i < count; ++i) {
        float v = 0.0f;
        if (elem_kind == 4) {
            std::memcpy(&v, raw + i * 4u, 4u);
        } else if (elem_kind == 8) {
            double d = 0.0;
            std::memcpy(&d, raw + i * 8u, 8u);
            v = static_cast<float>(d);
        } else {
            v = fp16_to_f32(rd_u16(raw + i * 2u));
        }
        if (!std::isfinite(v)) {
            err = "non-finite weight in .npy";
            return false;
        }
        out.data[i] = v;
    }
    return true;
}

inline bool load_npz(const std::filesystem::path & path, std::unordered_map<std::string, NpyArray> & arrays, std::string & err) {
    constexpr size_t kMaxFileBytes = size_t(64) << 20;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open .npz file"; return false; }
    const std::streamoff fsize = f.tellg();
    if (fsize < 22 || static_cast<size_t>(fsize) > kMaxFileBytes) {
        err = ".npz file size out of safe bounds";
        return false;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(bytes.data()), fsize)) {
        err = "failed to read .npz file";
        return false;
    }

    // Locate ZIP End-of-Central-Directory (PK\x05\x06) from the tail.
    const size_t search_start = (bytes.size() > 65557u) ? (bytes.size() - 65557u) : 0u;
    size_t eocd = std::string::npos;
    for (size_t p = bytes.size() - 22u; ; --p) {
        if (bytes[p] == 0x50 && bytes[p + 1] == 0x4b && bytes[p + 2] == 0x05 && bytes[p + 3] == 0x06) {
            eocd = p;
            break;
        }
        if (p == search_start) { break; }
    }
    if (eocd == std::string::npos) { err = "missing ZIP EOCD in .npz"; return false; }

    const uint16_t n_entries = rd_u16(bytes.data() + eocd + 10u);
    const uint32_t cd_size   = rd_u32(bytes.data() + eocd + 12u);
    const uint32_t cd_off    = rd_u32(bytes.data() + eocd + 16u);
    if (n_entries == 0 || n_entries > 64 || static_cast<size_t>(cd_off) + static_cast<size_t>(cd_size) > bytes.size()) {
        err = "corrupt ZIP central directory in .npz";
        return false;
    }

    size_t cur = cd_off;
    for (uint16_t ei = 0; ei < n_entries; ++ei) {
        if (cur + 46u > bytes.size() ||
            bytes[cur] != 0x50 || bytes[cur + 1] != 0x4b || bytes[cur + 2] != 0x01 || bytes[cur + 3] != 0x02) {
            err = "invalid ZIP central directory entry";
            return false;
        }
        const uint16_t method    = rd_u16(bytes.data() + cur + 10u);
        const uint32_t comp_sz   = rd_u32(bytes.data() + cur + 20u);
        const uint32_t uncomp_sz = rd_u32(bytes.data() + cur + 24u);
        const uint16_t name_len  = rd_u16(bytes.data() + cur + 28u);
        const uint16_t extra_len = rd_u16(bytes.data() + cur + 30u);
        const uint16_t cmt_len   = rd_u16(bytes.data() + cur + 32u);
        const uint32_t lfh_off   = rd_u32(bytes.data() + cur + 42u);
        if (cur + 46u + name_len + extra_len + cmt_len > bytes.size()) {
            err = "truncated ZIP central directory metadata";
            return false;
        }
        std::string name(reinterpret_cast<const char *>(bytes.data() + cur + 46u), name_len);
        cur += 46u + name_len + extra_len + cmt_len;

        if (name.find("..") != std::string::npos || name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
            err = "unsafe entry name in .npz";
            return false;
        }
        if (method != 0) {
            err = "compressed .npz entries are not supported (save with np.savez uncompressed)";
            return false;
        }
        if (comp_sz != uncomp_sz || static_cast<size_t>(lfh_off) + 30u > bytes.size()) {
            err = "corrupt local header offset in .npz";
            return false;
        }
        const uint8_t * lfh = bytes.data() + lfh_off;
        if (lfh[0] != 0x50 || lfh[1] != 0x4b || lfh[2] != 0x03 || lfh[3] != 0x04) {
            err = "bad local file header signature in .npz";
            return false;
        }
        const uint16_t l_name  = rd_u16(lfh + 26u);
        const uint16_t l_extra = rd_u16(lfh + 28u);
        const size_t data_off  = static_cast<size_t>(lfh_off) + 30u + l_name + l_extra;
        if (data_off + comp_sz > bytes.size()) {
            err = "truncated entry payload in .npz";
            return false;
        }
        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) {
            NpyArray arr;
            if (!parse_npy(bytes.data() + data_off, comp_sz, arr, err)) {
                return false;
            }
            arrays.emplace(name.substr(0, name.size() - 4), std::move(arr));
        }
    }
    return !arrays.empty();
}

inline bool extract_json_number(const std::string & s, const char * key, double & out) {
    const std::string needle = std::string("\"") + key + "\"";
    const size_t p = s.find(needle);
    if (p == std::string::npos) { return false; }
    size_t c = s.find(':', p + needle.size());
    if (c == std::string::npos) { return false; }
    ++c;
    while (c < s.size() && (s[c] == ' ' || s[c] == '\t' || s[c] == '\n' || s[c] == '\r')) { ++c; }
    char * endp = nullptr;
    const double val = std::strtod(s.c_str() + c, &endp);
    if (endp == s.c_str() + c || !std::isfinite(val)) { return false; }
    out = val;
    return true;
}

inline bool extract_json_bool(const std::string & s, const char * key, bool & out) {
    const std::string needle = std::string("\"") + key + "\"";
    const size_t p = s.find(needle);
    if (p == std::string::npos) { return false; }
    size_t c = s.find(':', p + needle.size());
    if (c == std::string::npos) { return false; }
    ++c;
    while (c < s.size() && (s[c] == ' ' || s[c] == '\t' || s[c] == '\n' || s[c] == '\r')) { ++c; }
    if (s.compare(c, 4, "true") == 0) { out = true; return true; }
    if (s.compare(c, 5, "false") == 0) { out = false; return true; }
    return false;
}

} // namespace argus_voc_detail

inline ArgusVocGate argus_voc_load_dir(const std::string & dir_str, int32_t expected_n_embd = 0) {
    ArgusVocGate gate;
    if (dir_str.empty()) {
        gate.error = "ARGUS_VOC_DIR not configured";
        return gate;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir(dir_str);
    if (!fs::is_directory(dir, ec)) {
        gate.error = "VoC directory does not exist";
        return gate;
    }
    const fs::path npz = fs::is_regular_file(dir / "voc_gate_q40.npz", ec)
                             ? (dir / "voc_gate_q40.npz")
                             : (dir / "voc_gate.npz");
    const fs::path cal = fs::is_regular_file(dir / "voc_calibration_q40.json", ec)
                             ? (dir / "voc_calibration_q40.json")
                             : (dir / "voc_calibration.json");
    if (!fs::is_regular_file(npz, ec) || !fs::is_regular_file(cal, ec)) {
        gate.error = "VoC gate or calibration file missing in directory";
        return gate;
    }

    // Read calibration JSON (bounded <= 1 MiB)
    std::ifstream cf(cal, std::ios::binary | std::ios::ate);
    if (!cf) { gate.error = "cannot open VoC calibration JSON"; return gate; }
    const std::streamoff csz = cf.tellg();
    if (csz <= 0 || csz > (1 << 20)) { gate.error = "VoC calibration JSON size out of bounds"; return gate; }
    std::string cal_text(static_cast<size_t>(csz), '\0');
    cf.seekg(0);
    if (!cf.read(cal_text.data(), csz)) { gate.error = "failed to read VoC calibration JSON"; return gate; }

    if (!argus_voc_detail::extract_json_number(cal_text, "tau_k4", gate.tau_k4) ||
        !argus_voc_detail::extract_json_number(cal_text, "tau_k8", gate.tau_k8)) {
        gate.error = "VoC calibration JSON missing finite tau_k4/tau_k8";
        return gate;
    }
    (void) argus_voc_detail::extract_json_bool(cal_text, "use_logit", gate.use_logit);
    (void) argus_voc_detail::extract_json_number(cal_text, "default_entropy", gate.default_entropy);
    (void) argus_voc_detail::extract_json_number(cal_text, "default_max_prob", gate.default_max_prob);

    std::unordered_map<std::string, argus_voc_detail::NpyArray> arrays;
    if (!argus_voc_detail::load_npz(npz, arrays, gate.error)) {
        return gate;
    }

    auto it_lw = arrays.find("linear_w");
    if (it_lw != arrays.end()) {
        auto it_lb = arrays.find("linear_b");
        if (it_lb == arrays.end() || it_lw->second.data.empty() || it_lb->second.data.empty()) {
            gate.error = "linear VoC gate missing linear_b or empty weights";
            return gate;
        }
        gate.is_linear  = true;
        gate.linear_w   = std::move(it_lw->second.data);
        gate.linear_b   = it_lb->second.data[0];
        gate.hidden_dim = gate.linear_w.size();
        gate.n_params   = gate.hidden_dim + 1u;
    } else {
        auto it_nw = arrays.find("in_norm.weight");
        auto it_w1 = arrays.find("fc1.weight");
        auto it_b1 = arrays.find("fc1.bias");
        auto it_w2 = arrays.find("fc2.weight");
        auto it_b2 = arrays.find("fc2.bias");
        if (it_nw == arrays.end() || it_w1 == arrays.end() || it_b1 == arrays.end() ||
            it_w2 == arrays.end() || it_b2 == arrays.end()) {
            gate.error = "MLP VoC gate missing required weight tensors";
            return gate;
        }
        const size_t h = it_nw->second.data.size();
        const size_t m = it_b1->second.data.size();
        if (h == 0 || m == 0 ||
            it_w1->second.data.size() != m * (h + 2u) ||
            it_w2->second.data.size() != m ||
            it_b2->second.data.empty()) {
            gate.error = "MLP VoC gate tensor shape mismatch";
            return gate;
        }
        gate.is_linear  = false;
        gate.hidden_dim = h;
        gate.mlp_hidden = m;
        gate.norm_w     = std::move(it_nw->second.data);
        gate.fc1_w      = std::move(it_w1->second.data);
        gate.fc1_b      = std::move(it_b1->second.data);
        gate.fc2_w      = std::move(it_w2->second.data);
        gate.fc2_b      = it_b2->second.data[0];
        gate.n_params   = h + gate.fc1_w.size() + m + m + 1u;
    }

    if (expected_n_embd > 0 && gate.hidden_dim != static_cast<size_t>(expected_n_embd)) {
        gate.error = "VoC hidden dim mismatch: gate=" + std::to_string(gate.hidden_dim) +
                     " model=" + std::to_string(expected_n_embd);
        return gate;
    }
    gate.gate_file = npz.filename().string();
    gate.valid = true;
    return gate;
}
