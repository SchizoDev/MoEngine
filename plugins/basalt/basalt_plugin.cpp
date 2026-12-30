// plugins/basalt/basalt_plugin.cpp - self-contained .basalt quarantine plugin.
//
// The container reader uses plugins/basalt/basalt_format.hpp (magic BASALTMF, version 2, 64 KiB header,
// 128-byte section entries, sections aligned to 2 MiB) and uses only the public plugin ABI and standard C++.
// Native tensor types map to Core's EngineQuantFmt (ingestion role); legacy STQ-Trellis / dense_i8 sections stay
// ENGINE_FMT_OPAQUE.
#include "moengine/plugins/format_plugin.hpp"
#include "basalt_format.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using basalt_plugin_format::FileHeader;
using basalt_plugin_format::kHeaderBytes;
using basalt_plugin_format::kMaxSections;
using basalt_plugin_format::kModelMagic;
using basalt_plugin_format::kModelVersion;
using basalt_plugin_format::kSectionAlign;
using basalt_plugin_format::SectionEntry;

constexpr uint32_t kSlabAlign = 256;
constexpr uint32_t kSlabGuard = 4096;

void set_err(char* err, size_t err_len, const std::string& msg) {
    if (err == nullptr || err_len == 0) return;
    const size_t n = std::min(msg.size(), err_len - 1);
    if (n != 0) std::memcpy(err, msg.data(), n);
    err[n] = '\0';
}

// ---------------------------------------------------------------- little-endian helpers

uint32_t le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t le64(const uint8_t* p) {
    return static_cast<uint64_t>(le32(p)) | (static_cast<uint64_t>(le32(p + 4)) << 32);
}

// ---------------------------------------------------------------- minimal JSON reader

struct Json {
    enum class Type { Null, Bool, Int, Float, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    bool neg = false;
    uint64_t u = 0;
    double f = 0.0;
    std::string s;
    std::vector<Json> items;
    std::map<std::string, Json> members;

    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool is_number() const { return type == Type::Int || type == Type::Float; }
    const Json* get(const std::string& key) const {
        const auto it = members.find(key);
        return it == members.end() ? nullptr : &it->second;
    }
    bool is_nonneg_int() const { return type == Type::Int && !neg; }
    uint64_t u64() const { return type == Type::Int ? (neg ? 0 : u) : static_cast<uint64_t>(f); }
    int64_t i64() const { return type == Type::Int ? (neg ? -static_cast<int64_t>(u) : static_cast<int64_t>(u)) : static_cast<int64_t>(f); }
    double num() const {
        if (type == Type::Int) return neg ? -static_cast<double>(u) : static_cast<double>(u);
        if (type == Type::Float) return f;
        return 0.0;
    }
};

class JsonParser {
public:
    JsonParser(const char* text, size_t n) : p_(text), end_(text + n), begin_(text) {}

    bool parse(Json& out) {
        out = Json{};
        if (!value(out, 0)) return false;
        ws();
        if (p_ != end_) {
            err_ = "trailing data";
            return false;
        }
        return true;
    }
    const std::string& error() const { return err_; }

private:
    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    bool fail(const char* what) {
        if (err_.empty()) err_ = std::string(what) + " at byte " + std::to_string(static_cast<size_t>(p_ - begin_));
        return false;
    }
    static void utf8(std::string& s, uint32_t c) {
        if (c < 0x80) {
            s += static_cast<char>(c);
        } else if (c < 0x800) {
            s += static_cast<char>(0xC0 | (c >> 6));
            s += static_cast<char>(0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            s += static_cast<char>(0xE0 | (c >> 12));
            s += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (c & 0x3F));
        } else {
            s += static_cast<char>(0xF0 | (c >> 18));
            s += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
            s += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (c & 0x3F));
        }
    }
    bool hex4(uint32_t& v) {
        if (end_ - p_ < 4) return fail("bad unicode escape");
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("bad unicode escape");
        }
        return true;
    }
    bool string(std::string& out) {
        ++p_;   // opening quote
        out.clear();
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (p_ >= end_) break;
            const char e = *p_++;
            switch (e) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                uint32_t c1 = 0;
                if (!hex4(c1)) return false;
                if (c1 >= 0xD800 && c1 < 0xDC00 && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                    p_ += 2;
                    uint32_t c2 = 0;
                    if (!hex4(c2)) return false;
                    if (c2 >= 0xDC00 && c2 < 0xE000) c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                    else {
                        utf8(out, c1);
                        c1 = c2;
                    }
                }
                utf8(out, c1);
                break;
            }
            default:
                return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool number(Json& v) {
        const char* start = p_;
        bool neg = false;
        if (p_ < end_ && *p_ == '-') {
            neg = true;
            ++p_;
        }
        const char* digits = p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ == digits) return fail("bad number");
        bool is_float = false;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        const std::string token(start, static_cast<size_t>(p_ - start));
        if (!is_float) {
            uint64_t val = 0;
            bool fits = true;
            for (const char* q = digits; q < p_; ++q) {
                const uint64_t d = static_cast<uint64_t>(*q - '0');
                if (val > (std::numeric_limits<uint64_t>::max() - d) / 10) {
                    fits = false;
                    break;
                }
                val = val * 10 + d;
            }
            if (fits) {
                v.type = Json::Type::Int;
                v.neg = neg && val != 0;
                v.u = val;
                return true;
            }
        }
        v.type = Json::Type::Float;
        v.f = std::strtod(token.c_str(), nullptr);
        return true;
    }
    bool value(Json& v, int depth) {
        if (depth > 64) return fail("nesting too deep");
        ws();
        if (p_ >= end_) return fail("unexpected end");
        const char c = *p_;
        if (c == '{') {
            ++p_;
            v.type = Json::Type::Object;
            ws();
            if (p_ < end_ && *p_ == '}') {
                ++p_;
                return true;
            }
            for (;;) {
                ws();
                if (p_ >= end_ || *p_ != '"') return fail("expected key");
                std::string key;
                if (!string(key)) return false;
                ws();
                if (p_ >= end_ || *p_ != ':') return fail("expected ':'");
                ++p_;
                Json child;
                if (!value(child, depth + 1)) return false;
                v.members[std::move(key)] = std::move(child);
                ws();
                if (p_ < end_ && *p_ == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < end_ && *p_ == '}') {
                    ++p_;
                    return true;
                }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p_;
            v.type = Json::Type::Array;
            ws();
            if (p_ < end_ && *p_ == ']') {
                ++p_;
                return true;
            }
            for (;;) {
                Json child;
                if (!value(child, depth + 1)) return false;
                if (v.items.size() >= (1u << 20)) return fail("array too large");
                v.items.push_back(std::move(child));
                ws();
                if (p_ < end_ && *p_ == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < end_ && *p_ == ']') {
                    ++p_;
                    return true;
                }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            v.type = Json::Type::String;
            return string(v.s);
        }
        if (end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            v.type = Json::Type::Bool;
            v.b = true;
            return true;
        }
        if (end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            v.type = Json::Type::Bool;
            v.b = false;
            return true;
        }
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            v.type = Json::Type::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return number(v);
        return fail("unexpected character");
    }

    const char* p_;
    const char* end_;
    const char* begin_;
    std::string err_;
};

// ---------------------------------------------------------------- repository model

struct Section {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct TensorRec {
    std::string name;
    uint64_t abs_offset = 0;
    uint64_t bytes = 0;
    uint32_t engine_fmt = ENGINE_FMT_OPAQUE;
    bool section_fallback = false;
};

struct ExpertLayout {
    int32_t layer = 0;
    int32_t gu_type = 0;
    int32_t d_type = 0;
    uint64_t offset = 0;
    uint64_t blob_bytes = 0;
};

struct Repo {
    std::string path;
    uint64_t file_bytes = 0;
    std::map<std::string, Section> sections;
    std::map<std::string, TensorRec> tensors;
    std::map<int32_t, ExpertLayout> expert_layouts;
    int64_t n_experts = 0;
    std::atomic<uint64_t> epoch{1};
};

// ---------------------------------------------------------------- type and geometry helpers

std::string lower_ascii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

struct BlockGeom {
    uint64_t elems = 0;
    uint64_t bytes = 0;
};

bool block_geometry(uint32_t type, BlockGeom& g) {
    switch (type) {
    case 0: g = {1, 4}; return true;
    case 1: g = {1, 2}; return true;
    case 2: g = {32, 18}; return true;
    case 3: g = {32, 20}; return true;
    case 6: g = {32, 22}; return true;
    case 7: g = {32, 24}; return true;
    case 8: g = {32, 34}; return true;
    case 9: g = {32, 36}; return true;
    case 10: g = {256, 84}; return true;
    case 11: g = {256, 110}; return true;
    case 12: g = {256, 144}; return true;
    case 13: g = {256, 176}; return true;
    case 14: g = {256, 210}; return true;
    case 15: g = {256, 292}; return true;
    case 16: g = {256, 66}; return true;
    case 17: g = {256, 74}; return true;
    case 18: g = {256, 98}; return true;
    case 19: g = {256, 50}; return true;
    case 20: g = {32, 18}; return true;
    case 21: g = {256, 110}; return true;
    case 22: g = {256, 82}; return true;
    case 23: g = {256, 136}; return true;
    case 24: g = {1, 1}; return true;
    case 29: g = {256, 56}; return true;
    case 30: g = {1, 2}; return true;
    case 39: g = {32, 17}; return true;
    case 40: g = {64, 36}; return true;
    case 42: g = {64, 18}; return true;
    case 44: g = {1, 1}; return true;
    case 45: g = {64, 36}; return true;
    case 46: g = {128, 132}; return true;
    default: return false;
    }
}

uint32_t engine_fmt_of_type_id(uint32_t type) {
    switch (type) {
    case 0: return ENGINE_FMT_F32;
    case 30: return ENGINE_FMT_BF16;
    case 8: return ENGINE_FMT_Q8_0;
    case 40: return ENGINE_FMT_NVFP4_BLK;
    case 45: return ENGINE_FMT_NVFP4_PLANES;
    case 44: return ENGINE_FMT_F8_E4M3;
    case 46: return ENGINE_FMT_MXFP8;
    default: return ENGINE_FMT_OPAQUE;
    }
}

struct TypeInfo {
    uint32_t type_id = 0xffffffffu;
    uint32_t engine_fmt = ENGINE_FMT_OPAQUE;
    bool known_geometry = false;
};

TypeInfo type_info_of_string(const std::string& raw) {
    const std::string s = lower_ascii(raw);
    TypeInfo ti;
    if (s == "f32" || s == "fp32") {
        ti = {0, ENGINE_FMT_F32, true};
    } else if (s == "f16" || s == "fp16") {
        ti = {1, ENGINE_FMT_OPAQUE, true};
    } else if (s == "bf16") {
        ti = {30, ENGINE_FMT_BF16, true};
    } else if (s == "q8_0" || s == "q8") {
        ti = {8, ENGINE_FMT_Q8_0, true};
    } else if (s == "q4_k") {
        ti = {12, ENGINE_FMT_OPAQUE, true};
    } else if (s == "q6_k") {
        ti = {14, ENGINE_FMT_OPAQUE, true};
    } else if (s == "q5_k") {
        ti = {13, ENGINE_FMT_OPAQUE, true};
    } else if (s == "nvfp4" || s == "nvfp4_blk") {
        ti = {40, ENGINE_FMT_NVFP4_BLK, true};
    } else if (s == "nvfp4_planes") {
        ti = {45, ENGINE_FMT_NVFP4_PLANES, true};
    } else if (s == "f8_e4m3" || s == "fp8_e4m3") {
        ti = {44, ENGINE_FMT_F8_E4M3, true};
    } else if (s == "mxfp8") {
        ti = {46, ENGINE_FMT_MXFP8, true};
    } else if (s == "dense_i8" || s == "dense-i8" || s == "i8") {
        ti = {24, ENGINE_FMT_OPAQUE, true};
    } else if (s == "stq_trellis" || s == "stq-trellis" || s == "stqt" || s == "stq" || s == "exl3" ||
               s == "exl3_trellis") {
        ti = {0xfffffffeu, ENGINE_FMT_OPAQUE, false};
    }
    return ti;
}

// ---------------------------------------------------------------- open / parse

bool read_exact_at(const std::string& path, uint64_t offset, void* dst, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open " + path;
        return false;
    }
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in) {
        err = "cannot seek in " + path;
        return false;
    }
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    if (!in || in.gcount() != static_cast<std::streamsize>(bytes)) {
        err = "short read from " + path;
        return false;
    }
    return true;
}

bool read_section_text(const Repo& repo, const std::string& name, std::string& out, std::string& err) {
    const auto it = repo.sections.find(name);
    if (it == repo.sections.end()) {
        err = repo.path + ": no '" + name + "' section";
        return false;
    }
    if (it->second.bytes > (1ull << 30)) {
        err = repo.path + ": section '" + name + "' is too large";
        return false;
    }
    out.assign(static_cast<size_t>(it->second.bytes), '\0');
    return read_exact_at(repo.path, it->second.offset, out.data(), out.size(), err);
}

bool parse_meta_tensors(Repo& repo, const Json& meta, std::string& err) {
    const Json* tensors = meta.get("tensors");
    if (tensors == nullptr) return true;
    if (!tensors->is_object()) {
        err = repo.path + ": meta.tensors is not an object";
        return false;
    }
    for (const auto& [name, tj] : tensors->members) {
        if (!tj.is_object()) {
            err = repo.path + ": meta.tensors['" + name + "'] is not an object";
            return false;
        }
        TypeInfo ti;
        const Json* type_str = tj.get("type");
        const Json* type_id = tj.get("type_id");
        if (type_id != nullptr && type_id->is_nonneg_int() &&
            type_id->u64() <= std::numeric_limits<uint32_t>::max()) {
            ti.type_id = static_cast<uint32_t>(type_id->u64());
            ti.engine_fmt = engine_fmt_of_type_id(ti.type_id);
            BlockGeom g;
            ti.known_geometry = block_geometry(ti.type_id, g);
        }
        if (type_str != nullptr && type_str->is_string()) {
            const TypeInfo from_name = type_info_of_string(type_str->s);
            if (from_name.engine_fmt != ENGINE_FMT_OPAQUE || from_name.type_id != 0xffffffffu) ti = from_name;
        }
        uint64_t bytes = 0;
        bool have_bytes = false;
        if (const Json* bj = tj.get("bytes"); bj != nullptr) {
            if (!bj->is_nonneg_int()) {
                err = repo.path + ": meta.tensors['" + name + "'] has invalid bytes";
                return false;
            }
            bytes = bj->u64();
            have_bytes = true;
        }
        const Json* shape = tj.get("shape");
        uint64_t shape_elems = 0;
        if (shape != nullptr && shape->is_array()) {
            shape_elems = 1;
            for (const Json& d : shape->items) {
                if (!d.is_nonneg_int() || d.u64() == 0) {
                    err = repo.path + ": meta.tensors['" + name + "'] has invalid shape";
                    return false;
                }
                if (shape_elems > std::numeric_limits<uint64_t>::max() / d.u64()) {
                    err = repo.path + ": meta.tensors['" + name + "'] shape overflows";
                    return false;
                }
                shape_elems *= d.u64();
            }
        }
        if (!have_bytes) {
            if (ti.known_geometry) {
                BlockGeom g;
                block_geometry(ti.type_id, g);
                if (shape_elems == 0 || shape_elems % g.elems != 0 ||
                    shape_elems / g.elems > std::numeric_limits<uint64_t>::max() / g.bytes) {
                    err = repo.path + ": meta.tensors['" + name + "'] cannot derive its byte size";
                    return false;
                }
                bytes = shape_elems / g.elems * g.bytes;
            } else if (shape_elems != 0 && type_str != nullptr && type_str->is_string()) {
                const std::string lname = lower_ascii(type_str->s);
                if (lname == "stq_trellis" || lname == "stq-trellis" || lname == "stq" || lname == "exl3_trellis") {
                    bytes = shape_elems;   // opaque legacy representation: one stored byte per logical element
                } else {
                    err = repo.path + ": meta.tensors['" + name + "'] has no byte size";
                    return false;
                }
            } else {
                err = repo.path + ": meta.tensors['" + name + "'] has no byte size";
                return false;
            }
        }
        uint64_t offset = 0;
        if (const Json* oj = tj.get("offset"); oj != nullptr) {
            if (!oj->is_nonneg_int()) {
                err = repo.path + ": meta.tensors['" + name + "'] has invalid offset";
                return false;
            }
            offset = oj->u64();
        }
        std::string sec_name = "gguf";
        if (const Json* sj = tj.get("section"); sj != nullptr && sj->is_string()) sec_name = sj->s;
        const auto sec_it = repo.sections.find(sec_name);
        if (sec_it == repo.sections.end()) {
            err = repo.path + ": tensor '" + name + "' names a missing section '" + sec_name + "'";
            return false;
        }
        const Section& sec = sec_it->second;
        if (offset > sec.bytes || bytes > sec.bytes - offset) {
            err = repo.path + ": tensor '" + name + "' runs past the end of section '" + sec_name + "'";
            return false;
        }
        TensorRec rec;
        rec.name = name;
        rec.abs_offset = sec.offset + offset;
        rec.bytes = bytes;
        rec.engine_fmt = ti.engine_fmt;
        repo.tensors[name] = std::move(rec);
    }
    return true;
}

const Json* member_or_null(const Json* obj, const char* key) {
    return obj != nullptr && obj->is_object() ? obj->get(key) : nullptr;
}

bool try_meta_u64(const Json* j, uint64_t& out) {
    if (j == nullptr || !j->is_number()) return false;
    const double d = j->num();
    if (!(d >= 0.0) || d > static_cast<double>(std::numeric_limits<int64_t>::max())) return false;
    out = static_cast<uint64_t>(d);
    return true;
}

uint64_t meta_expert_count(const Json& meta) {
    uint64_t v = 0;
    const Json* geo = meta.get("geometry");
    if (try_meta_u64(member_or_null(geo, "expert_count"), v)) return v;
    if (try_meta_u64(meta.get("expert_count"), v)) return v;
    if (try_meta_u64(meta.get("n_expert"), v)) return v;
    if (try_meta_u64(meta.get("num_experts"), v)) return v;
    if (const Json* ex = meta.get("experts"); ex != nullptr) {
        if (try_meta_u64(ex, v)) return v;
        if (try_meta_u64(member_or_null(ex, "n_expert"), v)) return v;
        if (try_meta_u64(member_or_null(ex, "expert_count"), v)) return v;
        if (try_meta_u64(member_or_null(ex, "count"), v)) return v;
    }
    return 0;
}

bool parse_experts_layout(Repo& repo, std::string& err) {
    if (repo.sections.find("experts.layout") == repo.sections.end()) return true;
    std::string text;
    if (!read_section_text(repo, "experts.layout", text, err)) return false;
    if (repo.sections.find("experts") == repo.sections.end()) {
        err = repo.path + ": experts.layout exists without an experts section";
        return false;
    }
    const Section& sec = repo.sections["experts"];
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        ExpertLayout e;
        int64_t gu = 0, d = 0, up = 0;
        unsigned long long off = 0, blob = 0;
        if (!(ls >> e.layer >> gu >> d >> off >> blob)) {
            err = repo.path + ": malformed experts.layout line '" + line + "'";
            return false;
        }
        if (ls >> up) {
            // v6+ can name the up type separately; gate/up share the native mapping for our purposes.
            (void) up;
        }
        if (gu < 0 || d < 0 || gu > 0xffff || d > 0xffff) {
            err = repo.path + ": experts.layout has an invalid type id";
            return false;
        }
        e.gu_type = static_cast<int32_t>(gu);
        e.d_type = static_cast<int32_t>(d);
        e.offset = off;
        e.blob_bytes = blob;
        if (e.blob_bytes == 0 || e.offset > sec.bytes || e.blob_bytes > sec.bytes - e.offset) {
            err = repo.path + ": experts.layout layer " + std::to_string(e.layer) + " lies outside the experts section";
            return false;
        }
        if (repo.expert_layouts.find(e.layer) != repo.expert_layouts.end()) {
            err = repo.path + ": experts.layout names layer " + std::to_string(e.layer) + " twice";
            return false;
        }
        repo.expert_layouts[e.layer] = e;
    }
    return true;
}

bool open_repo(const std::string& path, Repo& repo, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open " + path;
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    if (end < 0 || static_cast<uint64_t>(end) < kHeaderBytes) {
        err = path + ": not a .basalt model file (too short)";
        return false;
    }
    const uint64_t actual = static_cast<uint64_t>(end);
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> head(static_cast<size_t>(kHeaderBytes));
    in.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
    if (!in || in.gcount() != static_cast<std::streamsize>(head.size())) {
        err = path + ": cannot read header";
        return false;
    }
    if (std::memcmp(head.data(), kModelMagic, 8) != 0) {
        err = path + ": not a .basalt model file (bad magic)";
        return false;
    }
    const uint32_t version = le32(head.data() + 8);
    if (version != kModelVersion) {
        err = path + ": .basalt version " + std::to_string(version) + ", this build reads version " +
              std::to_string(kModelVersion);
        return false;
    }
    const uint32_t n_sections = le32(head.data() + 12);
    if (n_sections > kMaxSections) {
        err = path + ": section table is too long";
        return false;
    }
    const uint64_t file_bytes = le64(head.data() + 16);
    if (file_bytes < kHeaderBytes || actual < file_bytes) {
        err = path + ": truncated (" + std::to_string(actual) + " of " + std::to_string(file_bytes) + " bytes)";
        return false;
    }
    repo.path = path;
    repo.file_bytes = file_bytes;
    for (uint32_t i = 0; i < n_sections; ++i) {
        const uint8_t* e = head.data() + 64 + static_cast<size_t>(i) * 128;
        char raw_name[65];
        std::memcpy(raw_name, e, 64);
        raw_name[64] = '\0';
        Section s;
        s.name = raw_name;
        s.offset = le64(e + 64);
        s.bytes = le64(e + 72);
        if (s.name.empty()) {
            err = path + ": section entry " + std::to_string(i) + " has an empty name";
            return false;
        }
        if (s.offset % kSectionAlign != 0 || s.offset < kHeaderBytes || s.offset > file_bytes ||
            s.bytes > file_bytes - s.offset) {
            err = path + ": section '" + s.name + "' lies outside the file or is misaligned";
            return false;
        }
        if (repo.sections.find(s.name) != repo.sections.end()) {
            err = path + ": duplicate section '" + s.name + "'";
            return false;
        }
        repo.sections[s.name] = std::move(s);
    }
    {
        std::vector<std::pair<uint64_t, uint64_t>> sranges;
        sranges.reserve(repo.sections.size());
        for (const auto& [sname, sec] : repo.sections) {
            (void) sname;
            if (sec.bytes > 0) sranges.emplace_back(sec.offset, sec.offset + sec.bytes);
        }
        std::sort(sranges.begin(), sranges.end());
        for (size_t i = 1; i < sranges.size(); ++i) {
            if (sranges[i - 1].second > sranges[i].first) {
                err = path + ": overlapping container sections";
                return false;
            }
        }
    }
    std::string meta_text;
    if (!read_section_text(repo, "meta", meta_text, err)) return false;
    Json meta;
    JsonParser parser(meta_text.data(), meta_text.size());
    if (!parser.parse(meta)) {
        err = path + ": meta: " + parser.error();
        return false;
    }
    if (!meta.is_object()) {
        err = path + ": meta is not a JSON object";
        return false;
    }
    if (!parse_meta_tensors(repo, meta, err)) return false;
    if (!parse_experts_layout(repo, err)) return false;
    repo.n_experts = static_cast<int64_t>(meta_expert_count(meta));
    if (repo.n_experts <= 0 && !repo.expert_layouts.empty()) {
        // Infer from the experts section when metadata omits the expert count.
        const auto first = repo.expert_layouts.begin();
        const auto next = std::next(first);
        const Section& sec = repo.sections["experts"];
        uint64_t region = 0;
        if (next != repo.expert_layouts.end()) {
            region = next->second.offset > first->second.offset ? next->second.offset - first->second.offset : 0;
        } else {
            region = sec.bytes > first->second.offset ? sec.bytes - first->second.offset : 0;
        }
        if (first->second.blob_bytes != 0 && region >= first->second.blob_bytes &&
            region % first->second.blob_bytes == 0) {
            repo.n_experts = static_cast<int64_t>(region / first->second.blob_bytes);
        }
    }
    return true;
}

// ---------------------------------------------------------------- vtable hooks

int plugin_probe(const char* path) {
    if (path == nullptr || path[0] == '\0') return 0;
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;
    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    if (end < static_cast<std::streamoff>(kHeaderBytes)) return 0;
    in.seekg(0, std::ios::beg);
    uint8_t head[24] = {};
    in.read(reinterpret_cast<char*>(head), sizeof head);
    if (!in || in.gcount() != static_cast<std::streamsize>(sizeof head)) return 0;
    if (std::memcmp(head, kModelMagic, 8) != 0) return 0;
    if (le32(head + 8) != kModelVersion) return 0;
    const uint32_t n_sections = le32(head + 12);
    if (n_sections > kMaxSections) return 0;
    const uint64_t file_bytes = le64(head + 16);
    return file_bytes >= kHeaderBytes && static_cast<uint64_t>(end) >= file_bytes ? 1 : 0;
}

int plugin_open(const char* path, const char* swizzle_cache_dir, PluginRepoHandle* out_repo, char* err,
                size_t err_len) {
    (void) swizzle_cache_dir;
    if (err != nullptr && err_len != 0) err[0] = '\0';
    if (path == nullptr || out_repo == nullptr) {
        set_err(err, err_len, "basalt plugin: null path or output repo");
        return 1;
    }
    *out_repo = nullptr;
    std::unique_ptr<Repo> repo(new Repo());
    std::string msg;
    if (!open_repo(path, *repo, msg)) {
        set_err(err, err_len, msg);
        return 1;
    }
    *out_repo = reinterpret_cast<PluginRepoHandle>(repo.release());
    return 0;
}

void plugin_close(PluginRepoHandle handle) {
    delete reinterpret_cast<Repo*>(handle);
}

size_t plugin_workspace_bytes(PluginRepoHandle handle, int32_t max_tokens) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || max_tokens <= 0) return 0;
    return static_cast<size_t>(max_tokens) * 4096u;
}

int plugin_warmup(PluginRepoHandle handle, cudaStream_t stream) {
    (void) handle;
    (void) stream;
    return 0;
}

uint64_t plugin_state_epoch(PluginRepoHandle handle) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    return repo != nullptr ? repo->epoch.load() : 0;
}

uint32_t guess_section_fmt(const std::string& name) {
    const std::string n = lower_ascii(name);
    if (n.find("nvfp4_planes") != std::string::npos) return ENGINE_FMT_NVFP4_PLANES;
    if (n.find("nvfp4") != std::string::npos) return ENGINE_FMT_NVFP4_BLK;
    if (n.find("mxfp8") != std::string::npos) return ENGINE_FMT_MXFP8;
    if (n.find("q8_0") != std::string::npos) return ENGINE_FMT_Q8_0;
    if (n.find("bf16") != std::string::npos) return ENGINE_FMT_BF16;
    if (n.find("f32") != std::string::npos) return ENGINE_FMT_F32;
    if (n.find("f8_e4m3") != std::string::npos) return ENGINE_FMT_F8_E4M3;
    return ENGINE_FMT_OPAQUE;
}

int plugin_describe_tensor(PluginRepoHandle handle, const char* name, WeightSlabDesc* out_desc) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || name == nullptr || out_desc == nullptr) return 1;
    const auto it = repo->tensors.find(name);
    if (it != repo->tensors.end()) {
        *out_desc = WeightSlabDesc{};
        out_desc->byte_size = it->second.bytes;
        out_desc->alignment = kSlabAlign;
        out_desc->guard_bytes = kSlabGuard;
        out_desc->engine_fmt = it->second.engine_fmt;
        out_desc->n_planes = 1;
        out_desc->plane_off[0] = 0;
        return 0;
    }
    const auto sec = repo->sections.find(name);
    if (sec != repo->sections.end()) {
        *out_desc = WeightSlabDesc{};
        out_desc->byte_size = sec->second.bytes;
        out_desc->alignment = kSlabAlign;
        out_desc->guard_bytes = kSlabGuard;
        out_desc->engine_fmt = guess_section_fmt(sec->second.name);
        out_desc->n_planes = 1;
        out_desc->plane_off[0] = 0;
        return 0;
    }
    return 1;
}

int plugin_describe_expert(PluginRepoHandle handle, int32_t layer, WeightSlabDesc* out_desc) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || out_desc == nullptr) return 1;
    const auto it = repo->expert_layouts.find(layer);
    if (it == repo->expert_layouts.end()) return 1;
    const ExpertLayout& e = it->second;
    uint32_t fmt = ENGINE_FMT_OPAQUE;
    if (e.gu_type == e.d_type && e.gu_type >= 0) {
        fmt = engine_fmt_of_type_id(static_cast<uint32_t>(e.gu_type));
    }
    *out_desc = WeightSlabDesc{};
    out_desc->byte_size = e.blob_bytes;
    out_desc->alignment = kSlabAlign;
    out_desc->guard_bytes = kSlabGuard;
    out_desc->engine_fmt = fmt;
    out_desc->n_planes = 1;
    out_desc->plane_off[0] = 0;
    return 0;
}

int plugin_read_tensor(PluginRepoHandle handle, const char* name, void* dst_host, size_t bytes, char* err,
                       size_t err_len) {
    if (err != nullptr && err_len != 0) err[0] = '\0';
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || name == nullptr) {
        set_err(err, err_len, "basalt plugin: invalid read_tensor arguments");
        return 1;
    }
    const auto it = repo->tensors.find(name);
    uint64_t abs_offset = 0, payload = 0;
    if (it != repo->tensors.end()) {
        abs_offset = it->second.abs_offset;
        payload = it->second.bytes;
    } else {
        const auto sec = repo->sections.find(name);
        if (sec == repo->sections.end()) {
            set_err(err, err_len, std::string("basalt plugin: no tensor named '") + name + "'");
            return 1;
        }
        abs_offset = sec->second.offset;
        payload = sec->second.bytes;
    }
    if (bytes > payload) {
        set_err(err, err_len, "basalt plugin: read request larger than tensor payload");
        return 1;
    }
    if (bytes == 0) return 0;
    if (dst_host == nullptr) {
        set_err(err, err_len, "basalt plugin: null destination buffer");
        return 1;
    }
    std::string msg;
    if (!read_exact_at(repo->path, abs_offset, dst_host, bytes, msg)) {
        set_err(err, err_len, "basalt plugin: " + msg);
        return 1;
    }
    return 0;
}

int plugin_read_expert(PluginRepoHandle handle, int32_t layer, int32_t expert, void* dst_host, size_t bytes,
                       char* err, size_t err_len) {
    if (err != nullptr && err_len != 0) err[0] = '\0';
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr) {
        set_err(err, err_len, "basalt plugin: invalid repo");
        return 1;
    }
    const auto it = repo->expert_layouts.find(layer);
    if (it == repo->expert_layouts.end()) {
        set_err(err, err_len, "basalt plugin: no expert layout for layer " + std::to_string(layer));
        return 1;
    }
    const ExpertLayout& e = it->second;
    if (expert < 0 || (repo->n_experts > 0 && expert >= repo->n_experts)) {
        set_err(err, err_len, "basalt plugin: expert index out of range");
        return 1;
    }
    if (bytes > e.blob_bytes) {
        set_err(err, err_len, "basalt plugin: read request larger than expert blob");
        return 1;
    }
    if (bytes == 0) return 0;
    if (dst_host == nullptr) {
        set_err(err, err_len, "basalt plugin: null destination buffer");
        return 1;
    }
    const Section& sec = repo->sections.at("experts");
    uint64_t rel = 0;
    if (static_cast<uint64_t>(expert) > std::numeric_limits<uint64_t>::max() / e.blob_bytes) {
        set_err(err, err_len, "basalt plugin: expert offset overflows");
        return 1;
    }
    rel = e.offset + static_cast<uint64_t>(expert) * e.blob_bytes;
    if (rel > sec.bytes || e.blob_bytes > sec.bytes - rel) {
        set_err(err, err_len, "basalt plugin: expert slice lies outside the experts section");
        return 1;
    }
    std::string msg;
    if (!read_exact_at(repo->path, sec.offset + rel, dst_host, bytes, msg)) {
        set_err(err, err_len, "basalt plugin: " + msg);
        return 1;
    }
    return 0;
}

int plugin_describe_container(PluginRepoHandle handle, PluginContainerInfo* out_info,
                              PluginSectionInfo* out_sections, uint32_t capacity, char* err, size_t err_len) {
    if (err != nullptr && err_len != 0) err[0] = '\0';
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || out_info == nullptr) {
        set_err(err, err_len, "basalt plugin: invalid describe_container arguments");
        return 1;
    }
    *out_info = PluginContainerInfo{};
    out_info->file_bytes = repo->file_bytes;
    out_info->section_count = static_cast<uint32_t>(repo->sections.size());
    if (out_sections == nullptr) return 0;
    if (capacity < repo->sections.size()) {
        set_err(err, err_len, "basalt plugin: section buffer capacity too small");
        return 1;
    }
    uint32_t i = 0;
    for (const auto& [name, sec] : repo->sections) {
        PluginSectionInfo& e = out_sections[i++];
        e = PluginSectionInfo{};
        const size_t n = std::min(name.size(), sizeof e.name - 1);
        if (n != 0) std::memcpy(e.name, name.data(), n);
        e.offset = sec.offset;
        e.bytes = sec.bytes;
    }
    return 0;
}

const FormatPluginVTable kBasaltPlugin = {
    "basalt",
    MOENGINE_FORMAT_PLUGIN_ABI_VERSION,
    plugin_probe,
    plugin_open,
    plugin_close,
    plugin_workspace_bytes,
    plugin_warmup,
    plugin_state_epoch,
    plugin_describe_tensor,
    plugin_describe_expert,
    plugin_read_tensor,
    plugin_read_expert,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    plugin_describe_container,
    nullptr,   // bind_tensor
    nullptr,   // read_metadata
};

}  // namespace

extern "C" const FormatPluginVTable* moengine_format_plugin_basalt(void) { return &kBasaltPlugin; }
