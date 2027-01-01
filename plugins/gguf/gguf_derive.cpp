// plugins/gguf/gguf_derive.cpp - Unsloth Dynamic 3.0/3.1 load-time derivation (Option A + Option B) and
// offline standalone .gguf exporter. Strictly plugin-local (STL + CUDA runtime + plugin-local headers only).
#include "gguf_derive.hpp"

#ifdef MOENGINE_GGUF_HAS_CUDA
#include "gguf_quant.cuh"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

namespace moengine_gguf_derive {

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF"
constexpr uint32_t kGgufAlign = 32u;

// ------------------------------------------------------------------ minimal JSON helpers (plugin-local)

struct JsonVal {
    enum Kind { kNull, kBool, kNum, kStr, kArr, kObj } kind = kNull;
    bool b = false;
    bool is_uint = false;
    uint64_t u = 0;
    double n = 0.0;
    std::string s;
    std::vector<JsonVal> a;
    std::map<std::string, JsonVal> o;

    const JsonVal* get(const std::string& k) const {
        if (kind != kObj) return nullptr;
        auto it = o.find(k);
        return it == o.end() ? nullptr : &it->second;
    }
    std::string str(const std::string& def = "") const { return kind == kStr ? s : def; }
    int64_t i64(int64_t def = 0) const {
        if (kind != kNum) return def;
        return is_uint ? static_cast<int64_t>(u) : static_cast<int64_t>(n);
    }
    uint64_t u64(uint64_t def = 0) const {
        if (kind != kNum) return def;
        if (is_uint) return u;
        return (n >= 0.0 && std::isfinite(n)) ? static_cast<uint64_t>(n) : def;
    }
    double f64(double def = 0.0) const { return kind == kNum ? n : def; }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_val(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '"') { out.kind = JsonVal::kStr; return parse_str(out.s); }
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) { pos_ += 4; out.kind = JsonVal::kBool; out.b = true; return true; }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out.kind = JsonVal::kBool; out.b = false; return true; }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) { pos_ += 4; out.kind = JsonVal::kNull; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_num(out);
        return false;
    }

    bool parse_str(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos_ + 4 > s_.size()) return false;
                    uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = s_[pos_++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_num(JsonVal& out) {
        const size_t start = pos_;
        const bool neg = (s_[pos_] == '-');
        if (neg) ++pos_;
        const size_t digits_start = pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ == digits_start) return false;
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string tok = s_.substr(start, pos_ - start);
        if (!neg && !is_float) {
            uint64_t v = 0;
            bool fits = true;
            for (size_t i = digits_start; i < pos_; ++i) {
                const uint64_t d = static_cast<uint64_t>(s_[i] - '0');
                if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) {
                    fits = false;
                    break;
                }
                v = v * 10u + d;
            }
            if (fits) {
                out.kind = JsonVal::kNum;
                out.is_uint = true;
                out.u = v;
                out.n = static_cast<double>(v);
                return true;
            }
        }
        try {
            out.kind = JsonVal::kNum;
            out.is_uint = false;
            out.n = std::stod(tok);
            return true;
        } catch (...) {
            return false;
        }
    }

    bool parse_arr(JsonVal& out) {
        ++pos_;
        out.kind = JsonVal::kArr;
        out.a.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        while (pos_ < s_.size()) {
            JsonVal elem;
            if (!parse_val(elem)) return false;
            out.a.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ']') { ++pos_; return true; }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    bool parse_obj(JsonVal& out) {
        ++pos_;
        out.kind = JsonVal::kObj;
        out.o.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_str(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            JsonVal val;
            if (!parse_val(val)) return false;
            out.o.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == '}') { ++pos_; return true; }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    const std::string& s_;
    size_t pos_ = 0;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    return out;
}

bool read_file_text(const std::string& path, std::string& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open " + path; return false; }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

// ------------------------------------------------------------------ minimal binary LE readers/writers

bool read_u32(std::istream& in, uint32_t& v) {
    uint8_t b[4];
    if (!in.read(reinterpret_cast<char*>(b), 4)) return false;
    v = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
        (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    return true;
}

bool read_u64(std::istream& in, uint64_t& v) {
    uint32_t lo = 0, hi = 0;
    if (!read_u32(in, lo) || !read_u32(in, hi)) return false;
    v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return true;
}

bool read_gguf_str(std::istream& in, std::string& out) {
    uint64_t n = 0;
    if (!read_u64(in, n) || n > (64ull << 20)) return false;
    out.resize(static_cast<size_t>(n));
    return n == 0 || static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(n)));
}

bool skip_gguf_val(std::istream& in, uint32_t vtype, std::string* str_out = nullptr, uint64_t* u64_out = nullptr) {
    static const size_t kScalarSz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (vtype < 13 && kScalarSz[vtype] != 0) {
        uint8_t buf[8] = {};
        if (!in.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(kScalarSz[vtype]))) return false;
        if (u64_out != nullptr) {
            uint64_t v = 0;
            for (size_t i = 0; i < kScalarSz[vtype]; ++i) v |= static_cast<uint64_t>(buf[i]) << (8 * i);
            *u64_out = v;
        }
        return true;
    }
    if (vtype == 8) {
        std::string tmp;
        if (!read_gguf_str(in, tmp)) return false;
        if (str_out != nullptr) *str_out = std::move(tmp);
        return true;
    }
    if (vtype == 9) {
        uint32_t etype = 0;
        uint64_t cnt = 0;
        if (!read_u32(in, etype) || !read_u64(in, cnt)) return false;
        if (etype < 13 && kScalarSz[etype] != 0) {
            const uint64_t elem_sz = static_cast<uint64_t>(kScalarSz[etype]);
            if (cnt > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) / elem_sz) {
                return false;
            }
            in.seekg(static_cast<std::streamoff>(elem_sz * cnt), std::ios::cur);
            return static_cast<bool>(in);
        }
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_gguf_val(in, etype)) return false;
        }
        return true;
    }
    return false;
}

void write_u32(std::ostream& out, uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu), static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu), static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    out.write(reinterpret_cast<const char*>(b), 4);
}

void write_u64(std::ostream& out, uint64_t v) {
    write_u32(out, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    write_u32(out, static_cast<uint32_t>(v >> 32));
}

void write_gguf_str(std::ostream& out, const std::string& s) {
    write_u64(out, s.size());
    if (!s.empty()) out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return a <= 1 ? v : ((v + a - 1) / a) * a;
}

size_t local_row_bytes(uint32_t ggml_type, int64_t cols) {
#ifdef MOENGINE_GGUF_HAS_CUDA
    return moengine_gguf_quant::row_bytes(ggml_type, cols);
#else
    switch (ggml_type) {
    case 0: return static_cast<size_t>(cols) * 4u;
    case 1: case 30: return static_cast<size_t>(cols) * 2u;
    case 2: case 20: return (cols % 32) ? 0 : static_cast<size_t>(cols / 32) * 18u;
    case 3: return (cols % 32) ? 0 : static_cast<size_t>(cols / 32) * 20u;
    case 6: return (cols % 32) ? 0 : static_cast<size_t>(cols / 32) * 22u;
    case 7: return (cols % 32) ? 0 : static_cast<size_t>(cols / 32) * 24u;
    case 8: return (cols % 32) ? 0 : static_cast<size_t>(cols / 32) * 34u;
    case 10: return (cols % 256) ? 0 : static_cast<size_t>(cols / 256) * 84u;
    case 11: return (cols % 256) ? 0 : static_cast<size_t>(cols / 256) * 110u;
    case 12: return (cols % 256) ? 0 : static_cast<size_t>(cols / 256) * 144u;
    case 13: return (cols % 256) ? 0 : static_cast<size_t>(cols / 256) * 176u;
    case 14: return (cols % 256) ? 0 : static_cast<size_t>(cols / 256) * 210u;
    case 23: return (cols % 256) ? 0 : static_cast<size_t>(cols / 256) * 136u;
    default: return 0;
    }
#endif
}

struct GgufTensorMeta {
    std::string name;
    std::vector<int64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t rel_offset = 0;
};

struct GgufScanResult {
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    uint64_t kv_start_offset = 24;
    uint64_t kv_end_offset = 24;
    uint64_t data_start_offset = 0;
    uint32_t alignment = kGgufAlign;
    std::string arch;
    std::string name;
    std::vector<GgufTensorMeta> tensors;
};

bool scan_gguf_header(const std::string& path, GgufScanResult& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open GGUF " + path; return false; }
    uint32_t magic = 0;
    if (!read_u32(in, magic) || magic != kGgufMagic) { err = "not a GGUF file: " + path; return false; }
    if (!read_u32(in, out.version) || (out.version != 2 && out.version != 3)) {
        err = "unsupported GGUF version in " + path;
        return false;
    }
    if (!read_u64(in, out.n_tensors) || !read_u64(in, out.n_kv)) { err = "truncated GGUF header"; return false; }
    const std::streampos kv_beg = in.tellg();
    if (kv_beg < 0) { err = "failed reading GGUF KV offset"; return false; }
    out.kv_start_offset = static_cast<uint64_t>(kv_beg);
    out.alignment = kGgufAlign;
    for (uint64_t i = 0; i < out.n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_gguf_str(in, key) || !read_u32(in, vtype)) { err = "truncated GGUF KV"; return false; }
        std::string sval;
        uint64_t uval = 0;
        if (!skip_gguf_val(in, vtype, &sval, &uval)) { err = "invalid GGUF KV value for " + key; return false; }
        if (key == "general.architecture") out.arch = sval;
        else if (key == "general.name") out.name = sval;
        else if (key == "general.alignment" && uval >= 1 && uval <= 4096) out.alignment = static_cast<uint32_t>(uval);
    }
    const std::streampos kv_end = in.tellg();
    if (kv_end < 0) { err = "failed reading GGUF KV end offset"; return false; }
    out.kv_end_offset = static_cast<uint64_t>(kv_end);
    constexpr uint64_t kMaxGgufTensors = 1000000ull;
    if (out.n_tensors > kMaxGgufTensors) { err = "GGUF tensor count exceeds safety limit"; return false; }
    out.tensors.clear();
    out.tensors.reserve(static_cast<size_t>(out.n_tensors));
    for (uint64_t i = 0; i < out.n_tensors; ++i) {
        GgufTensorMeta t;
        uint32_t nd = 0;
        if (!read_gguf_str(in, t.name) || !read_u32(in, nd) || nd > 4) { err = "truncated GGUF tensor"; return false; }
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t dv = 0;
            if (!read_u64(in, dv)) { err = "truncated GGUF dim"; return false; }
            t.dims[d] = static_cast<int64_t>(dv);
        }
        if (!read_u32(in, t.ggml_type) || !read_u64(in, t.rel_offset)) { err = "truncated GGUF tensor tail"; return false; }
        out.tensors.push_back(std::move(t));
    }
    const std::streampos data_pos = in.tellg();
    if (data_pos < 0) { err = "failed reading GGUF data start offset"; return false; }
    out.data_start_offset = align_up(static_cast<uint64_t>(data_pos), out.alignment);
    return true;
}

bool parse_muse_config_from_json(const std::string& cfg_text, DerivedPlan& plan) {
    JsonVal root;
    if (!JsonParser(cfg_text).parse(root) || root.kind != JsonVal::kObj) return false;
    const JsonVal* tc = root.get("text_config");
    if (tc == nullptr || tc->kind != JsonVal::kObj) tc = &root;
    if (const JsonVal* v = tc->get("num_hidden_layers")) plan.n_layers = static_cast<int32_t>(v->i64());
    if (const JsonVal* v = tc->get("num_attention_heads")) plan.n_heads = static_cast<int32_t>(v->i64());
    if (const JsonVal* v = tc->get("num_key_value_heads")) plan.n_kv_heads = static_cast<int32_t>(v->i64());
    if (const JsonVal* v = tc->get("head_dim")) plan.head_dim = static_cast<int32_t>(v->i64());
    if (const JsonVal* v = tc->get("qk_scale_factor")) plan.qk_scale_factor = static_cast<float>(v->f64(1.0));
    plan.sliding_pattern.assign(static_cast<size_t>(std::max<int32_t>(plan.n_layers, 0)), 1u);
    if (const JsonVal* lt = tc->get("layer_types"); lt != nullptr && lt->kind == JsonVal::kArr) {
        plan.sliding_pattern.resize(lt->a.size(), 1u);
        for (size_t i = 0; i < lt->a.size(); ++i) {
            plan.sliding_pattern[i] = (lt->a[i].str().find("full") != std::string::npos) ? 0u : 1u;
        }
    } else if (const JsonVal* swp = tc->get("sliding_window_pattern"); swp != nullptr && swp->kind == JsonVal::kNum) {
        const int64_t period = swp->i64(4);
        if (period > 0) {
            for (int32_t i = 0; i < plan.n_layers; ++i) {
                plan.sliding_pattern[static_cast<size_t>(i)] = ((i + 1) % period == 0) ? 0u : 1u;
            }
        }
    }
    return true;
}

std::string resolve_rel_path(const std::string& base_file, const std::string& p) {
    if (p.empty()) return {};
    fs::path fp(p);
    if (fp.is_absolute()) return fp.string();
    return (fs::path(base_file).parent_path() / fp).lexically_normal().string();
}

#if defined(MOENGINE_GGUF_HAS_CUDA)
// Bit-exact NeoX -> interleaved row unpermutation for sliding-window Q/K projections on standalone GGUF export.
void unpermute_rope_rows_raw(std::vector<uint8_t>& buf, int64_t rows, size_t row_bytes, int32_t n_heads) {
    if (n_heads <= 0 || rows <= 0 || (rows % n_heads) != 0) return;
    const int64_t hd = rows / n_heads;
    if ((hd & 1) != 0) return;
    const int64_t half = hd / 2;
    std::vector<uint8_t> tmp(buf.size());
    for (int32_t h = 0; h < n_heads; ++h) {
        for (int64_t k = 0; k < half; ++k) {
            const int64_t src_even = h * hd + k;
            const int64_t src_odd = h * hd + half + k;
            const int64_t dst_even = h * hd + 2 * k;
            const int64_t dst_odd = h * hd + 2 * k + 1;
            std::memcpy(tmp.data() + static_cast<size_t>(dst_even) * row_bytes,
                        buf.data() + static_cast<size_t>(src_even) * row_bytes, row_bytes);
            std::memcpy(tmp.data() + static_cast<size_t>(dst_odd) * row_bytes,
                        buf.data() + static_cast<size_t>(src_odd) * row_bytes, row_bytes);
        }
    }
    buf.swap(tmp);
}
#endif

float bf16_to_f32(uint16_t raw) {
    const uint32_t u = static_cast<uint32_t>(raw) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1fu;
    uint32_t mant = bits & 0x3ffu;
    uint32_t fbits = 0;
    if (exp == 0) {
        if (mant == 0) fbits = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            fbits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fbits = sign | 0x7f800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &fbits, 4);
    return f;
}

uint16_t f32_to_bf16_round(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

#if defined(MOENGINE_GGUF_HAS_CUDA)
void convert_raw_to_bf16(const uint8_t* src, uint32_t dtype, size_t n, uint16_t* dst) {
    if (dtype == 30) {
        std::memcpy(dst, src, n * 2u);
    } else if (dtype == 0) {
        const auto* fp = reinterpret_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_round(fp[i]);
    } else if (dtype == 1) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_round(f16_to_f32(hp[i]));
    }
}

// Inverse of unpermute_rope_rows_raw: interleaved -> NeoX.
void permute_rope_rows_interleaved_to_neox(std::vector<uint8_t>& buf, int64_t rows, size_t row_bytes, int32_t n_heads) {
    if (n_heads <= 0 || rows <= 0 || (rows % n_heads) != 0) return;
    const int64_t hd = rows / n_heads;
    if ((hd & 1) != 0) return;
    const int64_t half = hd / 2;
    std::vector<uint8_t> tmp(buf.size());
    for (int32_t h = 0; h < n_heads; ++h) {
        for (int64_t k = 0; k < half; ++k) {
            std::memcpy(tmp.data() + static_cast<size_t>(h * hd + k) * row_bytes,
                        buf.data() + static_cast<size_t>(h * hd + 2 * k) * row_bytes, row_bytes);
            std::memcpy(tmp.data() + static_cast<size_t>(h * hd + half + k) * row_bytes,
                        buf.data() + static_cast<size_t>(h * hd + 2 * k + 1) * row_bytes, row_bytes);
        }
    }
    buf.swap(tmp);
}
#endif

}  // namespace

// ------------------------------------------------------------------ type name mapping

bool parse_ggml_type_name(const std::string& name, uint32_t& out) {
    std::string u;
    u.reserve(name.size());
    for (char c : name) u.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    if (u == "F32") { out = 0; return true; }
    if (u == "F16") { out = 1; return true; }
    if (u == "Q4_0") { out = 2; return true; }
    if (u == "Q4_1") { out = 3; return true; }
    if (u == "Q5_0") { out = 6; return true; }
    if (u == "Q5_1") { out = 7; return true; }
    if (u == "Q8_0") { out = 8; return true; }
    if (u == "Q2_K") { out = 10; return true; }
    if (u == "Q3_K") { out = 11; return true; }
    if (u == "Q4_K") { out = 12; return true; }
    if (u == "Q5_K") { out = 13; return true; }
    if (u == "Q6_K") { out = 14; return true; }
    if (u == "IQ4_NL") { out = 20; return true; }
    if (u == "IQ4_XS") { out = 23; return true; }
    if (u == "BF16") { out = 30; return true; }
    try {
        size_t idx = 0;
        const unsigned long v = std::stoul(u, &idx, 10);
        if (idx == u.size() && v <= 64) { out = static_cast<uint32_t>(v); return true; }
    } catch (...) {}
    return false;
}

std::string ggml_type_to_name(uint32_t t) {
    switch (t) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 20: return "IQ4_NL";
    case 23: return "IQ4_XS";
    case 30: return "BF16";
    default: return std::to_string(t);
    }
}

// ------------------------------------------------------------------ SafetensorsDir

bool SafetensorsDir::open(const std::string& path, std::string& err) {
    dir = path;
    tensors.clear();
    const fs::path root(path);
    if (!fs::is_directory(root)) { err = "safetensors base_dir is not a directory: " + path; return false; }
    const fs::path cfg_p = root / "config.json";
    if (!read_file_text(cfg_p.string(), config_json, err)) return false;

    std::vector<fs::path> shards;
    const fs::path idx_p = root / "model.safetensors.index.json";
    if (fs::is_regular_file(idx_p)) {
        std::string idx_text;
        if (!read_file_text(idx_p.string(), idx_text, err)) return false;
        JsonVal idx_json;
        if (!JsonParser(idx_text).parse(idx_json)) { err = "invalid JSON in " + idx_p.string(); return false; }
        const JsonVal* wm = idx_json.get("weight_map");
        if (wm == nullptr || wm->kind != JsonVal::kObj) { err = "missing weight_map in " + idx_p.string(); return false; }
        std::error_code ec;
        const fs::path root_canon = fs::canonical(root, ec);
        if (ec) { err = "cannot canonicalize base_dir: " + path; return false; }
        std::map<std::string, bool> seen;
        for (const auto& kv : wm->o) {
            const std::string sh = kv.second.str();
            if (sh.empty()) continue;
            fs::path rel(sh);
            if (rel.is_absolute()) { err = "weight_map shard path must be relative: " + sh; return false; }
            for (const auto& part : rel) {
                if (part == "..") { err = "weight_map shard path escapes base_dir: " + sh; return false; }
            }
            const fs::path cand = fs::canonical(root_canon / rel, ec);
            if (ec) { err = "weight_map shard not found: " + sh; return false; }
            const auto [it_r, it_c] = std::mismatch(root_canon.begin(), root_canon.end(), cand.begin(), cand.end());
            (void) it_c;
            if (it_r != root_canon.end()) { err = "weight_map shard escapes base_dir: " + sh; return false; }
            if (seen.emplace(cand.string(), true).second) shards.push_back(cand);
        }
    } else if (fs::is_regular_file(root / "model.safetensors")) {
        shards.push_back(root / "model.safetensors");
    } else {
        for (const auto& ent : fs::directory_iterator(root)) {
            if (ent.is_regular_file() && ent.path().extension() == ".safetensors") shards.push_back(ent.path());
        }
        std::sort(shards.begin(), shards.end());
    }
    if (shards.empty()) { err = "no .safetensors shards found in " + path; return false; }

    for (const fs::path& sp : shards) {
        std::error_code fec;
        const uint64_t shard_size = fs::file_size(sp, fec);
        if (fec || shard_size < 8ull) { err = "invalid shard size: " + sp.string(); return false; }
        std::ifstream in(sp, std::ios::binary);
        if (!in) { err = "cannot open shard " + sp.string(); return false; }
        uint64_t hdr_len = 0;
        if (!read_u64(in, hdr_len) || hdr_len == 0 || hdr_len > (128ull << 20) || hdr_len > shard_size - 8ull) {
            err = "invalid safetensors header length in " + sp.string();
            return false;
        }
        std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
        if (!in.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len))) {
            err = "truncated safetensors header in " + sp.string();
            return false;
        }
        JsonVal hdr;
        if (!JsonParser(hdr_str).parse(hdr) || hdr.kind != JsonVal::kObj) {
            err = "invalid safetensors JSON header in " + sp.string();
            return false;
        }
        const uint64_t base_off = 8u + hdr_len;
        for (const auto& kv : hdr.o) {
            if (kv.first == "__metadata__" || kv.second.kind != JsonVal::kObj) continue;
            const std::string dt = kv.second.get("dtype") ? kv.second.get("dtype")->str() : "";
            uint32_t ggml_dt = 30;
            if (dt == "BF16") ggml_dt = 30;
            else if (dt == "F16") ggml_dt = 1;
            else if (dt == "F32") ggml_dt = 0;
            else continue;  // skip non-float metadata tensors if any
            const JsonVal* sh = kv.second.get("shape");
            const JsonVal* offs = kv.second.get("data_offsets");
            if (!sh || sh->kind != JsonVal::kArr || !offs || offs->kind != JsonVal::kArr || offs->a.size() != 2) continue;
            SafetensorEntry e;
            e.shard_path = sp.string();
            e.ggml_dtype = ggml_dt;
            for (const auto& dv : sh->a) e.shape.push_back(dv.i64());
            const uint64_t a = offs->a[0].u64();
            const uint64_t b = offs->a[1].u64();
            if (b < a || a > shard_size - base_off || (b - a) > (shard_size - base_off) - a) continue;
            e.data_offset = base_off + a;
            e.byte_size = b - a;
            tensors.emplace(kv.first, std::move(e));
        }
    }
    return !tensors.empty();
}

bool SafetensorsDir::read_tensor_raw(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) { err = "safetensor not found: " + name; return false; }
    const SafetensorEntry& e = it->second;
    std::ifstream in(e.shard_path, std::ios::binary);
    if (!in) { err = "cannot open shard " + e.shard_path; return false; }
    in.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
    out.resize(static_cast<size_t>(e.byte_size));
    if (e.byte_size != 0 && !in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(e.byte_size))) {
        err = "truncated read for safetensor " + name;
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ ImatrixData

bool ImatrixData::load(const std::string& path, std::string& err) {
    weights.clear();
    chunk_count = 0;
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open imatrix file: " + path; return false; }
    uint32_t magic = 0;
    if (!read_u32(in, magic)) { err = "empty imatrix file: " + path; return false; }

    if (magic == kGgufMagic) {
        // GGUF-wrapped imatrix (Unsloth Dynamic 3.0/3.1 imatrix_unsloth.gguf_file)
        in.close();
        GgufScanResult scan;
        if (!scan_gguf_header(path, scan, err)) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot reopen imatrix GGUF"; return false; }

        struct Pair {
            const GgufTensorMeta* sum2 = nullptr;
            const GgufTensorMeta* cnt = nullptr;
        };
        std::map<std::string, Pair> pairs;
        const std::string s_sum2 = ".in_sum2";
        const std::string s_cnt = ".counts";
        for (const auto& t : scan.tensors) {
            if (t.name.size() > s_sum2.size() && t.name.compare(t.name.size() - s_sum2.size(), s_sum2.size(), s_sum2) == 0) {
                pairs[t.name.substr(0, t.name.size() - s_sum2.size())].sum2 = &t;
            } else if (t.name.size() > s_cnt.size() && t.name.compare(t.name.size() - s_cnt.size(), s_cnt.size(), s_cnt) == 0) {
                pairs[t.name.substr(0, t.name.size() - s_cnt.size())].cnt = &t;
            }
        }
        for (const auto& kv : pairs) {
            if (kv.second.sum2 == nullptr || kv.second.sum2->ggml_type != 0 || kv.second.sum2->dims.empty()) continue;
            const int64_t n = kv.second.sum2->dims[0];
            if (n <= 0) continue;
            std::vector<float> vals(static_cast<size_t>(n));
            f.seekg(static_cast<std::streamoff>(scan.data_start_offset + kv.second.sum2->rel_offset), std::ios::beg);
            if (!f.read(reinterpret_cast<char*>(vals.data()), static_cast<std::streamsize>(vals.size() * 4u))) {
                err = "truncated imatrix in_sum2 for " + kv.first;
                return false;
            }
            float cnt = 1.0f;
            if (kv.second.cnt != nullptr && kv.second.cnt->ggml_type == 0) {
                f.seekg(static_cast<std::streamoff>(scan.data_start_offset + kv.second.cnt->rel_offset), std::ios::beg);
                f.read(reinterpret_cast<char*>(&cnt), 4);
                if (!(cnt > 0.0f)) cnt = 1.0f;
            }
            const float inv = 1.0f / cnt;
            for (float& v : vals) v *= inv;
            weights.emplace(kv.first, std::move(vals));
        }
        if (weights.empty()) { err = "no imatrix entries found in GGUF " + path; return false; }
        return true;
    }

    // Legacy binary imatrix.dat format: int32 n_entries, then [int32 len, chars, int32 ncall, int32 nval, float[nval]]
    in.seekg(0, std::ios::beg);
    uint32_t n_entries = 0;
    if (!read_u32(in, n_entries) || n_entries == 0 || n_entries > 1000000u) {
        err = "unrecognized imatrix format: " + path;
        return false;
    }
    for (uint32_t i = 0; i < n_entries; ++i) {
        uint32_t nlen = 0;
        if (!read_u32(in, nlen) || nlen == 0 || nlen > 4096u) { err = "corrupt legacy imatrix.dat"; return false; }
        std::string tname(nlen, '\0');
        if (!in.read(tname.data(), static_cast<std::streamsize>(nlen))) { err = "truncated imatrix.dat name"; return false; }
        uint32_t ncall = 0, nval = 0;
        if (!read_u32(in, ncall) || !read_u32(in, nval) || nval == 0 || nval > (1u << 24)) {
            err = "corrupt imatrix.dat counts";
            return false;
        }
        std::vector<float> vals(nval);
        if (!in.read(reinterpret_cast<char*>(vals.data()), static_cast<std::streamsize>(nval * 4u))) {
            err = "truncated imatrix.dat data";
            return false;
        }
        const float inv = 1.0f / static_cast<float>(std::max<uint32_t>(1u, ncall));
        for (float& v : vals) v *= inv;
        weights.emplace(std::move(tname), std::move(vals));
    }
    return !weights.empty();
}

// ------------------------------------------------------------------ Bidirectional name mapping

std::string gguf_to_hf_name(const std::string& g, const std::string& arch) {
    const bool muse = (arch.find("muse") != std::string::npos);
    const std::string pfx = muse ? "model.language_model." : "model.";
    if (g == "output.weight") return "lm_head.weight";
    if (g == "output_norm.weight") return pfx + "norm.weight";
    if (g == "token_embd.weight") return pfx + "embed_tokens.weight";
    if (g.rfind("blk.", 0) == 0) {
        const size_t dot = g.find('.', 4);
        if (dot == std::string::npos) return {};
        const std::string layer = g.substr(4, dot - 4);
        const std::string tail = g.substr(dot + 1);
        const std::string lp = pfx + "layers." + layer + ".";
        if (tail == "attn_norm.weight") return lp + "input_layernorm.weight";
        if (tail == "post_attention_norm.weight") return lp + "post_attention_layernorm.weight";
        if (tail == "ffn_norm.weight") return lp + (muse ? "pre_feedforward_layernorm.weight" : "post_attention_layernorm.weight");
        if (tail == "post_ffw_norm.weight") return lp + "post_feedforward_layernorm.weight";
        if (tail == "attn_q.weight") return lp + "self_attn.q_proj.weight";
        if (tail == "attn_k.weight") return lp + "self_attn.k_proj.weight";
        if (tail == "attn_v.weight") return lp + "self_attn.v_proj.weight";
        if (tail == "attn_output.weight") return lp + "self_attn.o_proj.weight";
        if (tail == "attn_gate.weight") return lp + "self_attn.gate_proj.weight";
        if (tail == "ffn_gate.weight") return lp + "mlp.gate_proj.weight";
        if (tail == "ffn_up.weight") return lp + "mlp.up_proj.weight";
        if (tail == "ffn_down.weight") return lp + "mlp.down_proj.weight";
    }
    return {};
}

std::string hf_to_gguf_name(const std::string& hf, const std::string& /*arch*/) {
    if (hf == "lm_head.weight") return "output.weight";
    if (hf == "model.language_model.norm.weight" || hf == "model.norm.weight") return "output_norm.weight";
    if (hf == "model.language_model.embed_tokens.weight" || hf == "model.embed_tokens.weight") return "token_embd.weight";
    const size_t pos = hf.find("layers.");
    if (pos != std::string::npos) {
        const size_t lstart = pos + 7;
        const size_t ldot = hf.find('.', lstart);
        if (ldot == std::string::npos) return {};
        const std::string layer = hf.substr(lstart, ldot - lstart);
        const std::string tail = hf.substr(ldot + 1);
        const std::string gp = "blk." + layer + ".";
        if (tail == "input_layernorm.weight") return gp + "attn_norm.weight";
        if (tail == "post_attention_layernorm.weight") return gp + "post_attention_norm.weight";
        if (tail == "pre_feedforward_layernorm.weight") return gp + "ffn_norm.weight";
        if (tail == "post_feedforward_layernorm.weight") return gp + "post_ffw_norm.weight";
        if (tail == "self_attn.q_proj.weight") return gp + "attn_q.weight";
        if (tail == "self_attn.k_proj.weight") return gp + "attn_k.weight";
        if (tail == "self_attn.v_proj.weight") return gp + "attn_v.weight";
        if (tail == "self_attn.o_proj.weight") return gp + "attn_output.weight";
        if (tail == "self_attn.gate_proj.weight") return gp + "attn_gate.weight";
        if (tail == "mlp.gate_proj.weight") return gp + "ffn_gate.weight";
        if (tail == "mlp.up_proj.weight") return gp + "ffn_up.weight";
        if (tail == "mlp.down_proj.weight") return gp + "ffn_down.weight";
    }
    return {};
}

// ------------------------------------------------------------------ LoraSourceMap (Mode 1 merge-before-quant)

bool LoraSourceMap::load(const std::string& path, float user_scale, const std::string& arch, std::string& err) {
    pairs.clear();
    if (path.empty()) return true;
    const fs::path p(path);
    if (fs::is_directory(p)) {
        const fs::path cfg_p = p / "adapter_config.json";
        const fs::path st_p = p / "adapter_model.safetensors";
        if (!fs::is_regular_file(st_p)) { err = "PEFT LoRA dir missing adapter_model.safetensors: " + path; return false; }
        float alpha = 0.0f;
        int32_t cfg_r = 0;
        bool use_rslora = false;
        if (fs::is_regular_file(cfg_p)) {
            std::string ct;
            if (!read_file_text(cfg_p.string(), ct, err)) return false;
            JsonVal j;
            if (!JsonParser(ct).parse(j)) { err = "invalid adapter_config.json"; return false; }
            if (const JsonVal* v = j.get("lora_alpha")) alpha = static_cast<float>(v->f64());
            if (const JsonVal* v = j.get("r")) cfg_r = static_cast<int32_t>(v->i64());
            if (const JsonVal* v = j.get("use_rslora")) use_rslora = v->b;
        }
        std::ifstream sf(st_p, std::ios::binary);
        if (!sf) { err = "cannot open " + st_p.string(); return false; }
        uint64_t hl = 0;
        if (!read_u64(sf, hl) || hl == 0 || hl > (128ull << 20)) { err = "bad safetensors header"; return false; }
        std::string hstr(static_cast<size_t>(hl), '\0');
        if (!sf.read(hstr.data(), static_cast<std::streamsize>(hl))) { err = "truncated safetensors header"; return false; }
        JsonVal hdr;
        if (!JsonParser(hstr).parse(hdr) || hdr.kind != JsonVal::kObj) { err = "invalid safetensors JSON"; return false; }
        const uint64_t data_base = 8u + hl;
        const std::string suf_a = ".lora_A.weight", suf_b = ".lora_B.weight";
        for (const auto& kv : hdr.o) {
            if (kv.first == "__metadata__" || kv.second.kind != JsonVal::kObj) continue;
            bool is_a = false;
            std::string base;
            if (kv.first.size() > suf_a.size() && kv.first.compare(kv.first.size() - suf_a.size(), suf_a.size(), suf_a) == 0) {
                is_a = true; base = kv.first.substr(0, kv.first.size() - suf_a.size()) + ".weight";
            } else if (kv.first.size() > suf_b.size() && kv.first.compare(kv.first.size() - suf_b.size(), suf_b.size(), suf_b) == 0) {
                base = kv.first.substr(0, kv.first.size() - suf_b.size()) + ".weight";
            } else continue;
            const std::string gname = hf_to_gguf_name(base, arch);
            if (gname.empty()) continue;
            const std::string dts = kv.second.get("dtype") ? kv.second.get("dtype")->str() : "";
            uint32_t dt = 0;
            if (dts == "F32") dt = 0; else if (dts == "F16") dt = 1; else if (dts == "BF16") dt = 30; else continue;
            const JsonVal* sh = kv.second.get("shape");
            const JsonVal* offs = kv.second.get("data_offsets");
            if (!sh || sh->a.size() != 2 || !offs || offs->a.size() != 2) continue;
            auto& pr = pairs[gname];
            pr.file_path = st_p.string();
            pr.from_gguf = false;
            const uint64_t o0 = offs->a[0].u64(), o1 = offs->a[1].u64();
            if (o1 < o0 || data_base > std::numeric_limits<uint64_t>::max() - o0) continue;
            if (is_a) {
                pr.rank = static_cast<int32_t>(sh->a[0].i64()); pr.cols = sh->a[1].i64();
                pr.a_dtype = dt; pr.a_off = data_base + o0; pr.a_bytes = o1 - o0;
            } else {
                pr.rows = sh->a[0].i64(); pr.rank = static_cast<int32_t>(sh->a[1].i64());
                pr.b_dtype = dt; pr.b_off = data_base + o0; pr.b_bytes = o1 - o0;
            }
            const float eff_a = alpha > 0.0f ? alpha : static_cast<float>(cfg_r > 0 ? cfg_r : pr.rank);
            const float denom = use_rslora ? std::sqrt(static_cast<float>(std::max<int32_t>(pr.rank, 1)))
                                           : static_cast<float>(std::max<int32_t>(pr.rank, 1));
            pr.scale = (eff_a / denom) * user_scale;
        }
        return !pairs.empty();
    }

    // GGUF LoRA file
    GgufScanResult scan;
    if (!scan_gguf_header(path, scan, err)) return false;
    float adapter_alpha = 0.0f;
    {
        std::ifstream f(path, std::ios::binary);
        f.seekg(static_cast<std::streamoff>(scan.kv_start_offset), std::ios::beg);
        for (uint64_t i = 0; i < scan.n_kv; ++i) {
            std::string k;
            uint32_t vt = 0;
            if (!read_gguf_str(f, k) || !read_u32(f, vt)) break;
            if (k == "adapter.lora.alpha" && vt == 6) {
                uint32_t raw = 0;
                if (read_u32(f, raw)) std::memcpy(&adapter_alpha, &raw, 4);
            } else {
                if (!skip_gguf_val(f, vt)) break;
            }
        }
    }
    const std::string suf_a = ".lora_a", suf_b = ".lora_b";
    for (const auto& t : scan.tensors) {
        bool is_a = false;
        std::string gname;
        if (t.name.size() > suf_a.size() && t.name.compare(t.name.size() - suf_a.size(), suf_a.size(), suf_a) == 0) {
            is_a = true; gname = t.name.substr(0, t.name.size() - suf_a.size());
        } else if (t.name.size() > suf_b.size() && t.name.compare(t.name.size() - suf_b.size(), suf_b.size(), suf_b) == 0) {
            gname = t.name.substr(0, t.name.size() - suf_b.size());
        } else continue;
        if (t.dims.size() < 2) continue;
        const size_t esz = (t.ggml_type == 0) ? 4u : ((t.ggml_type == 1 || t.ggml_type == 30) ? 2u : 0u);
        if (esz == 0) continue;
        auto& pr = pairs[gname];
        pr.file_path = p.string();
        pr.from_gguf = true;
        if (is_a) {
            pr.cols = t.dims[0]; pr.rank = static_cast<int32_t>(t.dims[1]);
            pr.a_dtype = t.ggml_type; pr.a_off = scan.data_start_offset + t.rel_offset;
            pr.a_bytes = static_cast<uint64_t>(t.dims[0] * t.dims[1]) * esz;
        } else {
            pr.rank = static_cast<int32_t>(t.dims[0]); pr.rows = t.dims[1];
            pr.b_dtype = t.ggml_type; pr.b_off = scan.data_start_offset + t.rel_offset;
            pr.b_bytes = static_cast<uint64_t>(t.dims[0] * t.dims[1]) * esz;
        }
        const float eff_a = adapter_alpha > 0.0f ? adapter_alpha : static_cast<float>(std::max<int32_t>(pr.rank, 1));
        pr.scale = (eff_a / static_cast<float>(std::max<int32_t>(pr.rank, 1))) * user_scale;
    }
    if (pairs.empty()) { err = "no LoRA pairs found in " + path; return false; }
    return true;
}

// ------------------------------------------------------------------ Probe & Plan loader

bool probe_derived_file(const std::string& path, DeriveMode* mode_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint8_t head[64] = {};
    in.read(reinterpret_cast<char*>(head), sizeof head);
    const std::streamsize got = in.gcount();
    if (got >= 4) {
        const uint32_t m = static_cast<uint32_t>(head[0]) | (static_cast<uint32_t>(head[1]) << 8) |
                           (static_cast<uint32_t>(head[2]) << 16) | (static_cast<uint32_t>(head[3]) << 24);
        if (m == kGghdMagic) {
            if (mode_out) *mode_out = DeriveMode::kHeaderSidecar;
            return true;
        }
    }
    // Check Option A JSON recipe
    std::string prefix(reinterpret_cast<const char*>(head), static_cast<size_t>(got));
    size_t i = 0;
    while (i < prefix.size() && std::isspace(static_cast<unsigned char>(prefix[i]))) ++i;
    if (i < prefix.size() && prefix[i] == '{') {
        std::string all;
        in.seekg(0, std::ios::beg);
        char buf[4096];
        in.read(buf, sizeof buf);
        all.assign(buf, static_cast<size_t>(in.gcount()));
        if (all.find("moengine.gguf_recipe.v1") != std::string::npos) {
            if (mode_out) *mode_out = DeriveMode::kImatrixRecipe;
            return true;
        }
    }
    return false;
}

static void annotate_tensor_semantics(DerivedPlan& plan, DerivedTensorSpec& spec) {
    spec.is_block_norm = false;
    spec.is_sliding_qk = false;
    spec.n_heads = 0;
    if (spec.gguf_name.rfind("blk.", 0) != 0) return;
    const size_t dot = spec.gguf_name.find('.', 4);
    if (dot == std::string::npos) return;
    int layer = -1;
    try { layer = std::stoi(spec.gguf_name.substr(4, dot - 4)); } catch (...) { return; }
    const std::string tail = spec.gguf_name.substr(dot + 1);
    if (tail == "attn_norm.weight" || tail == "post_attention_norm.weight" ||
        tail == "ffn_norm.weight" || tail == "post_ffw_norm.weight") {
        spec.is_block_norm = true;
    } else if (tail == "attn_q.weight" || tail == "attn_k.weight") {
        const bool sliding = (layer >= 0 && static_cast<size_t>(layer) < plan.sliding_pattern.size())
                                 ? (plan.sliding_pattern[static_cast<size_t>(layer)] != 0)
                                 : true;
        if (sliding) {
            spec.is_sliding_qk = true;
            spec.n_heads = (tail == "attn_q.weight") ? plan.n_heads : plan.n_kv_heads;
        }
    }
}

bool load_derived_plan(const std::string& path, bool include_export_synth, DerivedPlan& plan, std::string& err) {
    plan = DerivedPlan{};
    plan.source_path = path;
    DeriveMode mode{};
    if (!probe_derived_file(path, &mode)) {
        err = "not a MoEngine GGUF recipe or .gguf_hdrs sidecar: " + path;
        return false;
    }
    plan.mode = mode;

    JsonVal meta;
    uint64_t hdr_blob_base = 0;
    if (mode == DeriveMode::kImatrixRecipe) {
        std::string txt;
        if (!read_file_text(path, txt, err)) return false;
        if (!JsonParser(txt).parse(meta) || meta.kind != JsonVal::kObj) {
            err = "invalid JSON in recipe: " + path;
            return false;
        }
    } else {
        std::ifstream in(path, std::ios::binary);
        if (!in) { err = "cannot open .gguf_hdrs: " + path; return false; }
        uint32_t magic = 0, ver = 0;
        uint64_t meta_len = 0;
        if (!read_u32(in, magic) || magic != kGghdMagic || !read_u32(in, ver) || ver != 1 || !read_u64(in, meta_len) ||
            meta_len == 0 || meta_len > (128ull << 20)) {
            err = "invalid .gguf_hdrs header: " + path;
            return false;
        }
        std::string meta_str(static_cast<size_t>(meta_len), '\0');
        if (!in.read(meta_str.data(), static_cast<std::streamsize>(meta_len))) {
            err = "truncated .gguf_hdrs metadata";
            return false;
        }
        hdr_blob_base = 16u + meta_len;
        if (!JsonParser(meta_str).parse(meta) || meta.kind != JsonVal::kObj) {
            err = "invalid JSON metadata in .gguf_hdrs";
            return false;
        }
    }

    plan.architecture = meta.get("architecture") ? meta.get("architecture")->str("muse-glimmer") : "muse-glimmer";
    plan.model_name = meta.get("model_name") ? meta.get("model_name")->str() : fs::path(path).stem().string();
    plan.base_dir = resolve_rel_path(path, meta.get("base_dir") ? meta.get("base_dir")->str() : "");
    plan.imatrix_path = resolve_rel_path(path, meta.get("imatrix") ? meta.get("imatrix")->str() : "");
    plan.lora_path = resolve_rel_path(path, meta.get("lora") ? meta.get("lora")->str() : "");
    plan.lora_scale = static_cast<float>(meta.get("lora_scale") ? meta.get("lora_scale")->f64(1.0) : 1.0);
    plan.template_gguf = resolve_rel_path(path, meta.get("template_gguf") ? meta.get("template_gguf")->str() : "");
    if (plan.base_dir.empty()) { err = "missing base_dir in " + path; return false; }

    if (!plan.st.open(plan.base_dir, err)) return false;
    parse_muse_config_from_json(plan.st.config_json, plan);
    if (!plan.lora_path.empty()) {
        if (!plan.lora.load(plan.lora_path, plan.lora_scale, plan.architecture, err)) return false;
    }

    if (mode == DeriveMode::kImatrixRecipe) {
        if (!plan.imatrix_path.empty()) {
            if (!plan.imatrix.load(plan.imatrix_path, err)) return false;
        }
        const JsonVal* ttypes = meta.get("tensor_types");
        if (ttypes == nullptr || ttypes->kind != JsonVal::kObj) {
            err = "missing tensor_types map in recipe " + path;
            return false;
        }
        // Preserve deterministic order (optional tensor_order array, else sorted keys).
        std::vector<std::string> names;
        if (const JsonVal* ord = meta.get("tensor_order"); ord != nullptr && ord->kind == JsonVal::kArr) {
            for (const auto& v : ord->a) names.push_back(v.str());
        } else {
            for (const auto& kv : ttypes->o) names.push_back(kv.first);
        }
        for (const std::string& gname : names) {
            const JsonVal* tv = ttypes->get(gname);
            if (tv == nullptr) continue;
            uint32_t gtype = 0;
            if (!parse_ggml_type_name(tv->kind == JsonVal::kStr ? tv->s : std::to_string(tv->i64()), gtype)) {
                err = "unknown ggml_type for " + gname;
                return false;
            }
            // Synthesized q_norm / k_norm in muse-glimmer GGUFs
            const bool is_qn = (gname.find(".attn_q_norm.weight") != std::string::npos);
            const bool is_kn = (gname.find(".attn_k_norm.weight") != std::string::npos);
            if (is_qn || is_kn) {
                if (!include_export_synth) continue;
                DerivedTensorSpec sp;
                sp.gguf_name = gname;
                sp.ggml_type = 0;  // F32
                sp.cols = plan.head_dim > 0 ? plan.head_dim : 128;
                sp.rows = 1;
                sp.gguf_dims = {sp.cols};
                sp.quant_bytes = static_cast<uint64_t>(sp.cols) * 4u;
                sp.is_synthesized = true;
                sp.synth_fill_value = is_qn ? plan.qk_scale_factor : 1.0f;
                plan.tensors.push_back(std::move(sp));
                continue;
            }
            const std::string hf = gguf_to_hf_name(gname, plan.architecture);
            auto it = plan.st.tensors.find(hf);
            if (it == plan.st.tensors.end()) {
                err = "recipe tensor '" + gname + "' -> HF '" + hf + "' not found in " + plan.base_dir;
                return false;
            }
            const SafetensorEntry& se = it->second;
            DerivedTensorSpec sp;
            sp.gguf_name = gname;
            sp.hf_name = hf;
            sp.ggml_type = gtype;
            if (se.shape.size() == 2) {
                sp.rows = se.shape[0];
                sp.cols = se.shape[1];
                sp.gguf_dims = {sp.cols, sp.rows};
            } else if (se.shape.size() == 1) {
                sp.rows = 1;
                sp.cols = se.shape[0];
                sp.gguf_dims = {sp.cols};
            } else {
                err = "unsupported tensor rank for " + hf;
                return false;
            }
            const size_t rb = local_row_bytes(gtype, sp.cols);
            if (rb == 0) { err = "unsupported quant type " + ggml_type_to_name(gtype) + " for " + gname; return false; }
            sp.quant_bytes = static_cast<uint64_t>(sp.rows) * static_cast<uint64_t>(rb);
            annotate_tensor_semantics(plan, sp);
            plan.tensors.push_back(std::move(sp));
        }
    } else {
        // Option B: .gguf_hdrs sidecar
        std::error_code sec;
        const uint64_t sidecar_size = fs::file_size(path, sec);
        if (sec || sidecar_size < hdr_blob_base) {
            err = "invalid .gguf_hdrs file size: " + path;
            return false;
        }
        const uint64_t blob_avail = sidecar_size - hdr_blob_base;
        const JsonVal* tarr = meta.get("tensors");
        if (tarr == nullptr || tarr->kind != JsonVal::kArr) {
            err = "missing tensors array in .gguf_hdrs";
            return false;
        }
        constexpr size_t kMaxSidecarTensors = 1000000u;
        if (tarr->a.size() > kMaxSidecarTensors) {
            err = "sidecar tensor count exceeds safety limit";
            return false;
        }
        for (const auto& tv : tarr->a) {
            if (tv.kind != JsonVal::kObj) continue;
            const std::string gname = tv.get("name") ? tv.get("name")->str() : "";
            uint32_t gtype = static_cast<uint32_t>(tv.get("ggml_type") ? tv.get("ggml_type")->u64() : 0);
            const uint64_t h_off = tv.get("hdr_offset") ? tv.get("hdr_offset")->u64() : 0;
            const uint64_t h_len = tv.get("hdr_bytes") ? tv.get("hdr_bytes")->u64() : 0;
            if (h_off > blob_avail || h_len > blob_avail - h_off) {
                err = "sidecar header span out of bounds for " + gname;
                return false;
            }
            const bool is_qn = (gname.find(".attn_q_norm.weight") != std::string::npos);
            const bool is_kn = (gname.find(".attn_k_norm.weight") != std::string::npos);
            if (is_qn || is_kn) {
                if (!include_export_synth) continue;
                DerivedTensorSpec sp;
                sp.gguf_name = gname;
                sp.ggml_type = 0;
                sp.cols = plan.head_dim > 0 ? plan.head_dim : 128;
                sp.rows = 1;
                sp.gguf_dims = {sp.cols};
                sp.quant_bytes = static_cast<uint64_t>(sp.cols) * 4u;
                sp.hdr_file_offset = hdr_blob_base + h_off;
                sp.hdr_file_bytes = h_len;
                sp.is_synthesized = true;
                sp.synth_fill_value = is_qn ? plan.qk_scale_factor : 1.0f;
                plan.tensors.push_back(std::move(sp));
                continue;
            }
            const std::string hf = gguf_to_hf_name(gname, plan.architecture);
            auto it = plan.st.tensors.find(hf);
            if (it == plan.st.tensors.end()) {
                err = "sidecar tensor '" + gname + "' -> HF '" + hf + "' not found in " + plan.base_dir;
                return false;
            }
            const SafetensorEntry& se = it->second;
            DerivedTensorSpec sp;
            sp.gguf_name = gname;
            sp.hf_name = hf;
            sp.ggml_type = gtype;
            if (se.shape.size() == 2) {
                sp.rows = se.shape[0];
                sp.cols = se.shape[1];
                sp.gguf_dims = {sp.cols, sp.rows};
            } else if (se.shape.size() == 1) {
                sp.rows = 1;
                sp.cols = se.shape[0];
                sp.gguf_dims = {sp.cols};
            } else {
                err = "unsupported tensor rank for " + hf;
                return false;
            }
            const size_t rb = local_row_bytes(gtype, sp.cols);
            if (rb == 0) { err = "unsupported quant type for " + gname; return false; }
            if (sp.rows > 0 && static_cast<uint64_t>(sp.rows) > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(rb)) {
                err = "quantized byte size overflow for " + gname;
                return false;
            }
            sp.quant_bytes = static_cast<uint64_t>(sp.rows) * static_cast<uint64_t>(rb);
            sp.hdr_file_offset = hdr_blob_base + h_off;
            sp.hdr_file_bytes = h_len;
            annotate_tensor_semantics(plan, sp);
            plan.tensors.push_back(std::move(sp));
        }
    }
    return !plan.tensors.empty();
}

// ------------------------------------------------------------------ DeriveRunner

DeriveRunner::~DeriveRunner() { release_gpu(); }

void DeriveRunner::release_gpu() {
#ifdef MOENGINE_GGUF_HAS_CUDA
    auto safe_free = [](void*& p, size_t& cap) {
        if (!p) return;
        int prev_dev = -1;
        const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        cudaPointerAttributes attr{};
        bool switched = false;
        if (cudaPointerGetAttributes(&attr, p) == cudaSuccess && attr.device >= 0 &&
            (!have_prev || attr.device != prev_dev)) {
            if (cudaSetDevice(attr.device) == cudaSuccess) switched = true;
        }
        (void) cudaStreamSynchronize(nullptr);
        (void) cudaFree(p);
        (void) cudaGetLastError();
        if (switched && have_prev) (void) cudaSetDevice(prev_dev);
        p = nullptr;
        cap = 0;
    };
    safe_free(d_src_, d_src_cap_);
    safe_free(d_merged_, d_merged_cap_);
    safe_free(d_lora_a_, d_lora_a_cap_);
    safe_free(d_lora_b_, d_lora_b_cap_);
    safe_free(d_aux_, d_aux_cap_);
    safe_free(d_dst_, d_dst_cap_);
#endif
    h_src_.clear(); h_src_.shrink_to_fit();
    h_aux_.clear(); h_aux_.shrink_to_fit();
}

bool DeriveRunner::materialize_tensor(const DerivedPlan& plan, const DerivedTensorSpec& spec, void* dst,
                                      size_t dst_bytes, bool for_gguf_export, std::string& err) {
    if (dst == nullptr || dst_bytes < spec.quant_bytes) {
        err = "destination buffer too small for " + spec.gguf_name;
        return false;
    }

    // 1. Synthesized tensors (attn_q_norm / attn_k_norm during export)
    if (spec.is_synthesized) {
        auto* fp = static_cast<float*>(dst);
        for (int64_t i = 0; i < spec.cols; ++i) fp[i] = spec.synth_fill_value;
        return true;
    }

    // 2. Unquantized small tensors (F32 / F16 / BF16 norms): handle directly on CPU (instant, exact +1.0f shift)
    if (spec.ggml_type == 0 || spec.ggml_type == 1 || spec.ggml_type == 30) {
        auto it = plan.st.tensors.find(spec.hf_name);
        if (it == plan.st.tensors.end()) { err = "missing HF tensor " + spec.hf_name; return false; }
        if (!plan.st.read_tensor_raw(spec.hf_name, h_src_, err)) return false;
        const size_t n = static_cast<size_t>(spec.rows) * static_cast<size_t>(spec.cols);
        const uint32_t sdt = it->second.ggml_dtype;
        const float shift = (for_gguf_export && spec.is_block_norm) ? 1.0f : 0.0f;
        if (spec.ggml_type == 0) {
            auto* out = static_cast<float*>(dst);
            if (sdt == 0) {
                std::memcpy(out, h_src_.data(), n * 4u);
                if (shift != 0.0f) for (size_t i = 0; i < n; ++i) out[i] += shift;
            } else if (sdt == 30) {
                const auto* p = reinterpret_cast<const uint16_t*>(h_src_.data());
                for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]) + shift;
            } else if (sdt == 1) {
                const auto* p = reinterpret_cast<const uint16_t*>(h_src_.data());
                for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]) + shift;
            }
            return true;
        }
        if (spec.ggml_type == 30 && sdt == 30) {
            if (shift == 0.0f) {
                std::memcpy(dst, h_src_.data(), n * 2u);
            } else {
                const auto* p = reinterpret_cast<const uint16_t*>(h_src_.data());
                auto* out = static_cast<uint16_t*>(dst);
                for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_round(bf16_to_f32(p[i]) + shift);
            }
            return true;
        }
    }

#ifdef MOENGINE_GGUF_HAS_CUDA
    auto it = plan.st.tensors.find(spec.hf_name);
    if (it == plan.st.tensors.end()) { err = "missing HF tensor " + spec.hf_name; return false; }
    if (!plan.st.read_tensor_raw(spec.hf_name, h_src_, err)) return false;
    const uint32_t sdt = it->second.ggml_dtype;
    const size_t elem_sz = (sdt == 0) ? 4u : 2u;

    // On standalone .gguf export, sliding-window Q/K rows must be unpermuted to GGUF interleaved layout
    // BEFORE quantization so llama.cpp consumes them bit-compatibly.
    // On MoEngine load-time serving, Option B .gguf_hdrs headers were extracted from GGUF interleaved rows,
    // so for Option B + sliding Q/K we permute rows to match headers, pack, then permute packed blocks back to NeoX!
    const bool need_interleave_pre = spec.is_sliding_qk && (for_gguf_export || plan.mode == DeriveMode::kHeaderSidecar);
    const bool need_neox_post = spec.is_sliding_qk && (!for_gguf_export && plan.mode == DeriveMode::kHeaderSidecar);
    if (need_interleave_pre) {
        unpermute_rope_rows_raw(h_src_, spec.rows, static_cast<size_t>(spec.cols) * elem_sz, spec.n_heads);
    }

    auto ensure_buf = [](void*& ptr, size_t& cap, size_t need) -> bool {
        if (cap >= need) return true;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        if (cudaMalloc(&ptr, need) != cudaSuccess) return false;
        cap = need;
        return true;
    };

    if (!ensure_buf(d_src_, d_src_cap_, h_src_.size()) || !ensure_buf(d_dst_, d_dst_cap_, spec.quant_bytes)) {
        err = "CUDA malloc failed during load-time GGUF derivation for " + spec.gguf_name;
        return false;
    }
    if (cudaMemcpy(d_src_, h_src_.data(), h_src_.size(), cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: model load
        err = "CUDA H2D failed for " + spec.gguf_name;
        return false;
    }

    // Mode 1 (Merge-Before-Quant): if a LoRA adapter targets this tensor, merge W_base + scale * (B @ A) on GPU
    // in FP32 right before quantization (0% runtime decode overhead).
    const void* quant_src_dev = d_src_;
    uint32_t quant_src_dtype = sdt;
    if (auto lit = plan.lora.pairs.find(spec.gguf_name); lit != plan.lora.pairs.end()) {
        const LoraSourcePair& lp = lit->second;
        if (lp.rows == spec.rows && lp.cols == spec.cols && lp.rank > 0) {
            std::ifstream lf(lp.file_path, std::ios::binary);
            if (!lf) { err = "cannot open LoRA file " + lp.file_path; return false; }
            std::vector<uint8_t> raw_a(static_cast<size_t>(lp.a_bytes)), raw_b(static_cast<size_t>(lp.b_bytes));
            lf.seekg(static_cast<std::streamoff>(lp.a_off), std::ios::beg);
            if (!lf.read(reinterpret_cast<char*>(raw_a.data()), static_cast<std::streamsize>(lp.a_bytes))) {
                err = "truncated LoRA A read for " + spec.gguf_name; return false;
            }
            lf.seekg(static_cast<std::streamoff>(lp.b_off), std::ios::beg);
            if (!lf.read(reinterpret_cast<char*>(raw_b.data()), static_cast<std::streamsize>(lp.b_bytes))) {
                err = "truncated LoRA B read for " + spec.gguf_name; return false;
            }
            const size_t a_elems = static_cast<size_t>(lp.rank) * static_cast<size_t>(lp.cols);
            const size_t b_elems = static_cast<size_t>(lp.rows) * static_cast<size_t>(lp.rank);
            std::vector<uint8_t> bf_a(a_elems * 2u), bf_b(b_elems * 2u);
            convert_raw_to_bf16(raw_a.data(), lp.a_dtype, a_elems, reinterpret_cast<uint16_t*>(bf_a.data()));
            convert_raw_to_bf16(raw_b.data(), lp.b_dtype, b_elems, reinterpret_cast<uint16_t*>(bf_b.data()));
            // Align B's row order with W_base's current row order (interleaved if need_interleave_pre, else NeoX):
            if (spec.is_sliding_qk) {
                if (!lp.from_gguf && need_interleave_pre) {
                    unpermute_rope_rows_raw(bf_b, lp.rows, static_cast<size_t>(lp.rank) * 2u, spec.n_heads);
                } else if (lp.from_gguf && !need_interleave_pre) {
                    permute_rope_rows_interleaved_to_neox(bf_b, lp.rows, static_cast<size_t>(lp.rank) * 2u, spec.n_heads);
                }
            }
            const size_t merged_bytes = static_cast<size_t>(spec.rows) * static_cast<size_t>(spec.cols) * sizeof(float);
            if (!ensure_buf(d_lora_a_, d_lora_a_cap_, bf_a.size()) ||
                !ensure_buf(d_lora_b_, d_lora_b_cap_, bf_b.size()) ||
                !ensure_buf(d_merged_, d_merged_cap_, merged_bytes)) {
                err = "CUDA malloc failed during LoRA merge for " + spec.gguf_name;
                return false;
            }
            if (cudaMemcpy(d_lora_a_, bf_a.data(), bf_a.size(), cudaMemcpyHostToDevice) != cudaSuccess ||  // sync-ok: model load
                cudaMemcpy(d_lora_b_, bf_b.data(), bf_b.size(), cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: model load
                err = "CUDA H2D failed for LoRA A/B";
                return false;
            }
            const int mrc = moengine_gguf_quant::merge_lora_gpu(
                d_src_, sdt, d_lora_a_, d_lora_b_, spec.rows, spec.cols, lp.rank, lp.scale,
                static_cast<float*>(d_merged_), nullptr);
            if (mrc != 0) { err = "merge_lora_gpu failed for " + spec.gguf_name; return false; }
            quant_src_dev = d_merged_;
            quant_src_dtype = 0;  // F32
        }
    }

    int rc = 0;
    if (plan.mode == DeriveMode::kHeaderSidecar && moengine_gguf_quant::header_pack_supported(spec.ggml_type) &&
        spec.hdr_file_bytes != 0) {
        std::ifstream sf(plan.source_path, std::ios::binary);
        if (!sf) { err = "cannot reopen .gguf_hdrs " + plan.source_path; return false; }
        sf.seekg(static_cast<std::streamoff>(spec.hdr_file_offset), std::ios::beg);
        h_aux_.resize(static_cast<size_t>(spec.hdr_file_bytes));
        if (!sf.read(reinterpret_cast<char*>(h_aux_.data()), static_cast<std::streamsize>(spec.hdr_file_bytes))) {
            err = "truncated .gguf_hdrs read for " + spec.gguf_name;
            return false;
        }
        if (!ensure_buf(d_aux_, d_aux_cap_, h_aux_.size())) { err = "CUDA malloc failed for hdrs"; return false; }
        if (cudaMemcpy(d_aux_, h_aux_.data(), h_aux_.size(), cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: model load
            err = "CUDA H2D failed for hdrs";
            return false;
        }
        rc = moengine_gguf_quant::pack_from_headers_gpu(
            spec.ggml_type, quant_src_dev, quant_src_dtype, spec.rows, spec.cols, d_aux_, d_dst_, nullptr);
    } else {
        const float* d_im = nullptr;
        auto im_it = plan.imatrix.weights.find(spec.gguf_name);
        if (im_it != plan.imatrix.weights.end() && static_cast<int64_t>(im_it->second.size()) == spec.cols) {
            const size_t im_bytes = im_it->second.size() * sizeof(float);
            if (!ensure_buf(d_aux_, d_aux_cap_, im_bytes)) { err = "CUDA malloc failed for imatrix"; return false; }
            if (cudaMemcpy(d_aux_, im_it->second.data(), im_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {  // sync-ok: model load
                err = "CUDA H2D failed for imatrix";
                return false;
            }
            d_im = static_cast<const float*>(d_aux_);
        }
        rc = moengine_gguf_quant::quantize_matrix_gpu(
            spec.ggml_type, quant_src_dev, quant_src_dtype, spec.rows, spec.cols, d_im, d_dst_, nullptr);
    }
    if (rc != 0) {
        err = "GPU quantization kernel failed (rc=" + std::to_string(rc) + ") for " + spec.gguf_name;
        return false;
    }
    if (cudaMemcpy(dst, d_dst_, spec.quant_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {  // sync-ok: model load
        err = "CUDA D2H failed for " + spec.gguf_name;
        return false;
    }

    if (need_neox_post) {
        // Permute quantized blocks from interleaved back to NeoX (Bit-exact repack of intact rows).
        const size_t qrb = local_row_bytes(spec.ggml_type, spec.cols);
        const int64_t hd = spec.rows / spec.n_heads;
        const int64_t half = hd / 2;
        std::vector<uint8_t> tmp(static_cast<size_t>(spec.quant_bytes));
        const auto* src_u8 = static_cast<const uint8_t*>(dst);
        for (int32_t h = 0; h < spec.n_heads; ++h) {
            for (int64_t k = 0; k < half; ++k) {
                std::memcpy(tmp.data() + static_cast<size_t>(h * hd + k) * qrb,
                            src_u8 + static_cast<size_t>(h * hd + 2 * k) * qrb, qrb);
                std::memcpy(tmp.data() + static_cast<size_t>(h * hd + half + k) * qrb,
                            src_u8 + static_cast<size_t>(h * hd + 2 * k + 1) * qrb, qrb);
            }
        }
        std::memcpy(dst, tmp.data(), static_cast<size_t>(spec.quant_bytes));
    }
    return true;
#else
    err = "GGUF load-time derivation requires CUDA build";
    return false;
#endif
}

// ------------------------------------------------------------------ Offline extractor & exporter tools

bool extract_recipe_from_gguf(const std::string& gguf_path, const std::string& base_dir,
                              const std::string& imatrix_path, const std::string& out_json_path, std::string& err,
                              const std::string& lora_path, float lora_scale) {
    GgufScanResult scan;
    if (!scan_gguf_header(gguf_path, scan, err)) return false;

    std::ofstream out(out_json_path, std::ios::binary);
    if (!out) { err = "cannot create recipe file " + out_json_path; return false; }

    out << "{\n";
    out << "  \"format\": \"moengine.gguf_recipe.v1\",\n";
    out << "  \"mode\": \"imatrix\",\n";
    out << "  \"architecture\": \"" << json_escape(scan.arch.empty() ? "muse-glimmer" : scan.arch) << "\",\n";
    out << "  \"model_name\": \"" << json_escape(scan.name.empty() ? fs::path(gguf_path).stem().string() : scan.name) << "\",\n";
    out << "  \"base_dir\": \"" << json_escape(base_dir) << "\",\n";
    out << "  \"imatrix\": \"" << json_escape(imatrix_path) << "\",\n";
    if (!lora_path.empty()) {
        out << "  \"lora\": \"" << json_escape(lora_path) << "\",\n";
        out << "  \"lora_scale\": " << lora_scale << ",\n";
    }
    out << "  \"template_gguf\": \"" << json_escape(fs::absolute(gguf_path).string()) << "\",\n";
    out << "  \"tensor_order\": [\n";
    for (size_t i = 0; i < scan.tensors.size(); ++i) {
        out << "    \"" << json_escape(scan.tensors[i].name) << "\"" << (i + 1 < scan.tensors.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"tensor_types\": {\n";
    for (size_t i = 0; i < scan.tensors.size(); ++i) {
        out << "    \"" << json_escape(scan.tensors[i].name) << "\": \""
            << ggml_type_to_name(scan.tensors[i].ggml_type) << "\""
            << (i + 1 < scan.tensors.size() ? "," : "") << "\n";
    }
    out << "  }\n";
    out << "}\n";
    return static_cast<bool>(out);
}

bool extract_headers_from_gguf(const std::string& gguf_path, const std::string& base_dir,
                               const std::string& out_hdrs_path, std::string& err) {
#ifndef MOENGINE_GGUF_HAS_CUDA
    (void)gguf_path; (void)base_dir; (void)out_hdrs_path;
    err = "extract-headers requires CUDA-enabled plugins/gguf build";
    return false;
#else
    GgufScanResult scan;
    if (!scan_gguf_header(gguf_path, scan, err)) return false;
    std::ifstream in(gguf_path, std::ios::binary);
    if (!in) { err = "cannot open GGUF " + gguf_path; return false; }

    struct HdrRec {
        std::string name;
        uint32_t ggml_type = 0;
        uint64_t hdr_offset = 0;
        uint64_t hdr_bytes = 0;
    };
    std::vector<HdrRec> recs;
    recs.reserve(scan.tensors.size());
    std::vector<uint8_t> blob;
    std::vector<uint8_t> raw_buf;
    std::vector<uint8_t> hdr_buf;

    for (const auto& t : scan.tensors) {
        const int64_t cols = t.dims.empty() ? 1 : t.dims[0];
        const int64_t rows = (t.dims.size() >= 2) ? t.dims[1] : 1;
        const size_t rb = moengine_gguf_quant::row_bytes(t.ggml_type, cols);
        if (rb == 0) { err = "unsupported tensor type in " + t.name; return false; }
        const size_t tbytes = static_cast<size_t>(rows) * rb;
        HdrRec rec;
        rec.name = t.name;
        rec.ggml_type = t.ggml_type;
        rec.hdr_offset = blob.size();

        const size_t hb = moengine_gguf_quant::header_bytes_per_block(t.ggml_type);
        if (hb != 0) {
            const int64_t be = moengine_gguf_quant::block_elems(t.ggml_type);
            const size_t n_blk = static_cast<size_t>(rows) * static_cast<size_t>(cols / be);
            const size_t hbytes = n_blk * hb;
            raw_buf.resize(tbytes);
            in.seekg(static_cast<std::streamoff>(scan.data_start_offset + t.rel_offset), std::ios::beg);
            if (!in.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(tbytes))) {
                err = "truncated read for " + t.name;
                return false;
            }
            hdr_buf.resize(hbytes);
            if (!moengine_gguf_quant::extract_headers_cpu(t.ggml_type, raw_buf.data(), tbytes, rows, cols,
                                                          hdr_buf.data(), hbytes)) {
                err = "header extraction failed for " + t.name;
                return false;
            }
            rec.hdr_bytes = hbytes;
            blob.insert(blob.end(), hdr_buf.begin(), hdr_buf.end());
        } else {
            // Unquantized small tensor (F32/F16/BF16 norm): 0 bytes needed in sidecar (derived from BF16 base_dir).
            rec.hdr_bytes = 0;
        }
        recs.push_back(std::move(rec));
    }

    std::ostringstream mj;
    mj << "{\n";
    mj << "  \"format\": \"moengine.gguf_hdrs.v1\",\n";
    mj << "  \"architecture\": \"" << json_escape(scan.arch.empty() ? "muse-glimmer" : scan.arch) << "\",\n";
    mj << "  \"model_name\": \"" << json_escape(scan.name.empty() ? fs::path(gguf_path).stem().string() : scan.name) << "\",\n";
    mj << "  \"base_dir\": \"" << json_escape(base_dir) << "\",\n";
    mj << "  \"template_gguf\": \"" << json_escape(fs::absolute(gguf_path).string()) << "\",\n";
    mj << "  \"tensors\": [\n";
    for (size_t i = 0; i < recs.size(); ++i) {
        mj << "    {\"name\":\"" << json_escape(recs[i].name) << "\",\"ggml_type\":" << recs[i].ggml_type
           << ",\"hdr_offset\":" << recs[i].hdr_offset << ",\"hdr_bytes\":" << recs[i].hdr_bytes << "}"
           << (i + 1 < recs.size() ? "," : "") << "\n";
    }
    mj << "  ]\n}\n";
    const std::string meta_str = mj.str();

    std::ofstream out(out_hdrs_path, std::ios::binary);
    if (!out) { err = "cannot create .gguf_hdrs " + out_hdrs_path; return false; }
    write_u32(out, kGghdMagic);
    write_u32(out, 1u);
    write_u64(out, meta_str.size());
    out.write(meta_str.data(), static_cast<std::streamsize>(meta_str.size()));
    if (!blob.empty()) out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    return static_cast<bool>(out);
#endif
}

bool export_standalone_gguf(const std::string& recipe_or_hdrs_path, const std::string& out_gguf_path,
                            const std::string& template_gguf_override, std::string& err,
                            const std::string& lora_override, float lora_scale_override) {
    DerivedPlan plan;
    if (!load_derived_plan(recipe_or_hdrs_path, /*include_export_synth=*/true, plan, err)) return false;
    if (!lora_override.empty()) {
        plan.lora_path = lora_override;
        plan.lora_scale = lora_scale_override;
        if (!plan.lora.load(plan.lora_path, plan.lora_scale, plan.architecture, err)) return false;
    }

    const std::string tmpl_path = !template_gguf_override.empty() ? template_gguf_override : plan.template_gguf;
    if (tmpl_path.empty() || !fs::is_regular_file(tmpl_path)) {
        err = "export requires a GGUF KV/tokenizer template (--template-gguf or template_gguf field in recipe)";
        return false;
    }

    GgufScanResult tmpl_scan;
    if (!scan_gguf_header(tmpl_path, tmpl_scan, err)) return false;
    const size_t kv_bytes = static_cast<size_t>(tmpl_scan.kv_end_offset - tmpl_scan.kv_start_offset);
    std::vector<uint8_t> kv_blob(kv_bytes);
    {
        std::ifstream tf(tmpl_path, std::ios::binary);
        tf.seekg(static_cast<std::streamoff>(tmpl_scan.kv_start_offset), std::ios::beg);
        if (!tf.read(reinterpret_cast<char*>(kv_blob.data()), static_cast<std::streamsize>(kv_bytes))) {
            err = "failed reading KV header from template GGUF";
            return false;
        }
    }

    const uint32_t alignment = tmpl_scan.alignment ? tmpl_scan.alignment : kGgufAlign;
    // Compute relative offsets of all tensors in the data section
    std::vector<uint64_t> rel_offsets(plan.tensors.size(), 0);
    uint64_t cur_off = 0;
    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        cur_off = align_up(cur_off, alignment);
        rel_offsets[i] = cur_off;
        cur_off += plan.tensors[i].quant_bytes;
    }

    std::ofstream out(out_gguf_path, std::ios::binary);
    if (!out) { err = "cannot create output GGUF " + out_gguf_path; return false; }

    // 1. GGUF v3 header + verbatim KV metadata/tokenizer section
    write_u32(out, kGgufMagic);
    write_u32(out, 3u);
    write_u64(out, plan.tensors.size());
    write_u64(out, tmpl_scan.n_kv);
    out.write(reinterpret_cast<const char*>(kv_blob.data()), static_cast<std::streamsize>(kv_blob.size()));

    // 2. Tensor infos
    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        const auto& sp = plan.tensors[i];
        write_gguf_str(out, sp.gguf_name);
        write_u32(out, static_cast<uint32_t>(sp.gguf_dims.size()));
        for (int64_t d : sp.gguf_dims) write_u64(out, static_cast<uint64_t>(d));
        write_u32(out, sp.ggml_type);
        write_u64(out, rel_offsets[i]);
    }

    // 3. Pad to alignment boundary before tensor data section
    const uint64_t header_end = static_cast<uint64_t>(out.tellp());
    const uint64_t data_start = align_up(header_end, alignment);
    std::vector<uint8_t> zeros(alignment, 0);
    if (data_start > header_end) {
        out.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(data_start - header_end));
    }

    // 4. Stream one tensor at a time through GPU quantizer and write to output GGUF
    DeriveRunner runner;
    std::vector<uint8_t> qbuf;
    uint64_t written_rel = 0;
    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        const auto& sp = plan.tensors[i];
        if (rel_offsets[i] > written_rel) {
            const uint64_t pad = rel_offsets[i] - written_rel;
            out.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(pad));
            written_rel += pad;
        }
        qbuf.resize(static_cast<size_t>(sp.quant_bytes));
        if (!runner.materialize_tensor(plan, sp, qbuf.data(), qbuf.size(), /*for_gguf_export=*/true, err)) {
            return false;
        }
        out.write(reinterpret_cast<const char*>(qbuf.data()), static_cast<std::streamsize>(qbuf.size()));
        written_rel += sp.quant_bytes;
        if (!out) { err = "write error exporting " + sp.gguf_name; return false; }
    }
    runner.release_gpu();
    return static_cast<bool>(out);
}

}  // namespace moengine_gguf_derive
