// src/safetensors/reader.cpp - Zero-dependency .safetensors header parser and page-cache-friendly chunked reader.
#include "moengine/safetensors/reader.hpp"

#include "moengine/platform/file.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <utility>

namespace moengine::safetensors {
namespace {

constexpr uint64_t kMaxHeaderBytes = 64ull << 20;  // 64 MiB safety cap against malformed headers

// Minimal strict JSON DOM used only for safetensors / HF index parsing (zero external deps).
struct JVal {
    enum class Type { Null, Bool, Int, Double, String, Array, Object } type = Type::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Type::Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}

    bool parse(JVal& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err, 0)) return false;
        skip_ws();
        if (p_ != end_) {
            err = "trailing characters after JSON root";
            return false;
        }
        return true;
    }

private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    bool parse_value(JVal& out, std::string& err, int depth) {
        if (depth > 64) { err = "JSON nesting too deep"; return false; }
        skip_ws();
        if (p_ >= end_) { err = "unexpected end of JSON"; return false; }
        const char c = *p_;
        if (c == '{') return parse_object(out, err, depth + 1);
        if (c == '[') return parse_array(out, err, depth + 1);
        if (c == '"') {
            out.type = JVal::Type::String;
            return parse_string(out.s, err);
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4; out.type = JVal::Type::Bool; out.b = true; return true;
        }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5; out.type = JVal::Type::Bool; out.b = false; return true;
        }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4; out.type = JVal::Type::Null; return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number(out, err);
        err = std::string("unexpected JSON token '") + c + "'";
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (p_ >= end_ || *p_ != '"') { err = "expected '\"'"; return false; }
        ++p_;
        out.clear();
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) { err = "unterminated escape"; return false; }
                const char e = *p_++;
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
                        if (end_ - p_ < 4) { err = "short \\u escape"; return false; }
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = p_[k];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else { err = "invalid \\u hex"; return false; }
                        }
                        p_ += 4;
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
                    default: err = "invalid JSON escape"; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_number(JVal& out, std::string& err) {
        const char* start = p_;
        if (*p_ == '-') ++p_;
        bool is_float = false;
        while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        if (!is_float) {
            int64_t v = 0;
            const auto res = std::from_chars(start, p_, v);
            if (res.ec == std::errc{} && res.ptr == p_) {
                out.type = JVal::Type::Int;
                out.i = v;
                out.d = static_cast<double>(v);
                return true;
            }
        }
        std::string tmp(start, p_);
        char* ep = nullptr;
        out.d = std::strtod(tmp.c_str(), &ep);
        if (ep != tmp.c_str() + tmp.size()) {
            err = "invalid JSON number";
            return false;
        }
        out.type = JVal::Type::Double;
        return true;
    }

    bool parse_array(JVal& out, std::string& err, int depth) {
        ++p_;
        out.type = JVal::Type::Array;
        skip_ws();
        if (p_ < end_ && *p_ == ']') { ++p_; return true; }
        for (;;) {
            JVal item;
            if (!parse_value(item, err, depth)) return false;
            out.arr.push_back(std::move(item));
            skip_ws();
            if (p_ >= end_) { err = "unterminated JSON array"; return false; }
            if (*p_ == ']') { ++p_; return true; }
            if (*p_ != ',') { err = "expected ',' or ']' in array"; return false; }
            ++p_;
        }
    }

    bool parse_object(JVal& out, std::string& err, int depth) {
        ++p_;
        out.type = JVal::Type::Object;
        skip_ws();
        if (p_ < end_ && *p_ == '}') { ++p_; return true; }
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (p_ >= end_ || *p_ != ':') { err = "expected ':' in object"; return false; }
            ++p_;
            JVal val;
            if (!parse_value(val, err, depth)) return false;
            if (!out.obj.emplace(std::move(key), std::move(val)).second) {
                err = "duplicate JSON object key";
                return false;
            }
            skip_ws();
            if (p_ >= end_) { err = "unterminated JSON object"; return false; }
            if (*p_ == '}') { ++p_; return true; }
            if (*p_ != ',') { err = "expected ',' or '}' in object"; return false; }
            ++p_;
        }
    }
};

}  // namespace

Dtype parse_dtype(const std::string& s) {
    if (s == "F32") return Dtype::F32;
    if (s == "F16") return Dtype::F16;
    if (s == "BF16") return Dtype::BF16;
    if (s == "F8_E4M3") return Dtype::F8_E4M3;
    if (s == "F8_E5M2") return Dtype::F8_E5M2;
    if (s == "F8_E8M0") return Dtype::F8_E8M0;
    if (s == "F4" || s == "F4_E2M1") return Dtype::F4_E2M1;
    if (s == "BOOL") return Dtype::BOOL;
    if (s == "U8") return Dtype::U8;
    if (s == "I8") return Dtype::I8;
    if (s == "U16") return Dtype::U16;
    if (s == "I16") return Dtype::I16;
    if (s == "U32") return Dtype::U32;
    if (s == "I32") return Dtype::I32;
    if (s == "U64") return Dtype::U64;
    if (s == "I64") return Dtype::I64;
    return Dtype::Unknown;
}

const char* dtype_name(Dtype d) {
    switch (d) {
        case Dtype::F32: return "F32";
        case Dtype::F16: return "F16";
        case Dtype::BF16: return "BF16";
        case Dtype::F8_E4M3: return "F8_E4M3";
        case Dtype::F8_E5M2: return "F8_E5M2";
        case Dtype::F8_E8M0: return "F8_E8M0";
        case Dtype::F4_E2M1: return "F4_E2M1";
        case Dtype::BOOL: return "BOOL";
        case Dtype::U8: return "U8";
        case Dtype::I8: return "I8";
        case Dtype::U16: return "U16";
        case Dtype::I16: return "I16";
        case Dtype::U32: return "U32";
        case Dtype::I32: return "I32";
        case Dtype::U64: return "U64";
        case Dtype::I64: return "I64";
        default: return "UNKNOWN";
    }
}

size_t dtype_element_bits(Dtype d) {
    switch (d) {
        case Dtype::F4_E2M1: return 4;
        case Dtype::BOOL:
        case Dtype::U8:
        case Dtype::I8:
        case Dtype::F8_E4M3:
        case Dtype::F8_E5M2:
        case Dtype::F8_E8M0: return 8;
        case Dtype::F16:
        case Dtype::BF16:
        case Dtype::U16:
        case Dtype::I16: return 16;
        case Dtype::F32:
        case Dtype::U32:
        case Dtype::I32: return 32;
        case Dtype::U64:
        case Dtype::I64: return 64;
        default: return 0;
    }
}

size_t dtype_element_bytes(Dtype d) {
    const size_t bits = dtype_element_bits(d);
    return bits >= 8 ? bits / 8 : 0;
}

const TensorEntry* ShardHeader::find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

bool parse_shard_header(const std::string& path, ShardHeader& out, std::string& err) {
    out = ShardHeader{};
    out.path = path;

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "safetensors: cannot open " + path;
        return false;
    }
    const std::streamoff fsize = in.tellg();
    if (fsize < 8) {
        err = "safetensors: file too small (< 8 bytes): " + path;
        return false;
    }
    out.file_size = static_cast<uint64_t>(fsize);
    in.seekg(0, std::ios::beg);

    uint8_t len_buf[8] = {};
    if (!in.read(reinterpret_cast<char*>(len_buf), 8)) {
        err = "safetensors: failed reading header length: " + path;
        return false;
    }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= static_cast<uint64_t>(len_buf[i]) << (8 * i);
    if (hlen == 0 || hlen > kMaxHeaderBytes || hlen > out.file_size - 8) {
        err = "safetensors: invalid header length (" + std::to_string(hlen) + ") in " + path;
        return false;
    }
    out.header_bytes = hlen;
    out.data_base_offset = 8 + hlen;

    std::string header_json(static_cast<size_t>(hlen), '\0');
    if (!in.read(header_json.data(), static_cast<std::streamsize>(hlen))) {
        err = "safetensors: truncated header in " + path;
        return false;
    }

    JVal root;
    JsonParser parser(header_json.data(), header_json.size());
    if (!parser.parse(root, err) || root.type != JVal::Type::Object) {
        err = "safetensors: malformed header JSON in " + path + ": " + err;
        return false;
    }

    const uint64_t payload_bytes = out.file_size - out.data_base_offset;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") {
            if (val.type == JVal::Type::Object) {
                for (const auto& [mk, mv] : val.obj) {
                    if (mv.type == JVal::Type::String) out.metadata[mk] = mv.s;
                }
            }
            continue;
        }
        if (val.type != JVal::Type::Object) {
            err = "safetensors: entry '" + name + "' is not an object";
            return false;
        }
        const JVal* jdt = val.get("dtype");
        const JVal* jsh = val.get("shape");
        const JVal* joff = val.get("data_offsets");
        if (!jdt || jdt->type != JVal::Type::String || !jsh || jsh->type != JVal::Type::Array ||
            !joff || joff->type != JVal::Type::Array || joff->arr.size() != 2) {
            err = "safetensors: missing dtype/shape/data_offsets on tensor '" + name + "'";
            return false;
        }
        TensorEntry e;
        e.name = name;
        e.dtype = parse_dtype(jdt->s);
        if (e.dtype == Dtype::Unknown) {
            err = "safetensors: unsupported dtype '" + jdt->s + "' on tensor '" + name + "'";
            return false;
        }
        for (const JVal& dim : jsh->arr) {
            if (dim.type != JVal::Type::Int || dim.i < 0) {
                err = "safetensors: negative or non-integer shape on tensor '" + name + "'";
                return false;
            }
            e.shape.push_back(dim.i);
        }
        if (joff->arr[0].type != JVal::Type::Int || joff->arr[1].type != JVal::Type::Int ||
            joff->arr[0].i < 0 || joff->arr[1].i < joff->arr[0].i) {
            err = "safetensors: invalid data_offsets on tensor '" + name + "'";
            return false;
        }
        e.data_begin = static_cast<uint64_t>(joff->arr[0].i);
        e.data_end = static_cast<uint64_t>(joff->arr[1].i);
        if (e.data_end > payload_bytes) {
            err = "safetensors: tensor '" + name + "' data_offsets exceed shard size";
            return false;
        }
        // Strict byte-size validation against shape * dtype_element_bits (#64)
        uint64_t nelems = 1;
        for (int64_t d : e.shape) {
            const uint64_t ud = static_cast<uint64_t>(d);
            if (ud != 0 && nelems > std::numeric_limits<uint64_t>::max() / ud) {
                err = "safetensors: tensor '" + name + "' shape overflows element count";
                return false;
            }
            nelems *= ud;
        }
        const size_t bits = dtype_element_bits(e.dtype);
        if (bits == 0) {
            err = "safetensors: tensor '" + name + "' has zero bit-width dtype";
            return false;
        }
        if (bits == 4 && (nelems & 1ull) != 0) {
            err = "safetensors: tensor '" + name + "' has odd element count for 4-bit dtype";
            return false;
        }
        if (bits >= 8 && nelems > std::numeric_limits<uint64_t>::max() / (bits / 8)) {
            err = "safetensors: tensor '" + name + "' byte size overflow";
            return false;
        }
        const uint64_t expected_bytes = bits == 4 ? (nelems / 2) : (nelems * (bits / 8));
        if (e.data_end - e.data_begin != expected_bytes) {
            err = "safetensors: tensor '" + name + "' byte length " +
                  std::to_string(e.data_end - e.data_begin) + " does not match shape*dtype (" +
                  std::to_string(expected_bytes) + ")";
            return false;
        }
        e.file_offset = out.data_base_offset + e.data_begin;
        if (!out.tensors.emplace(name, std::move(e)).second) {
            err = "safetensors: duplicate tensor '" + name + "' in shard";
            return false;
        }
    }
    // Reject overlapping [data_begin, data_end) intervals across non-empty tensors (R4-31).
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(out.tensors.size());
    for (const auto& [name, e] : out.tensors) {
        (void) name;
        if (e.data_end > e.data_begin) ranges.emplace_back(e.data_begin, e.data_end);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i - 1].second > ranges[i].first) {
            err = "safetensors: overlapping tensor data_offsets in " + path;
            return false;
        }
    }
    return true;
}

bool ShardIndex::open(const std::string& dir_or_file, std::string& err) {
    checkpoint_dir.clear();
    shards.clear();
    tensor_to_shard.clear();

    namespace fs = std::filesystem;
    const fs::path p(dir_or_file);
    std::vector<std::string> shard_paths;

    std::error_code fs_ec;
    if (fs::is_regular_file(p, fs_ec)) {
        checkpoint_dir = p.parent_path().string();
        shard_paths.push_back(p.string());
    } else if (!fs_ec && fs::is_directory(p, fs_ec)) {
        checkpoint_dir = p.string();
        fs::path idx_path = p / "model.safetensors.index.json";
        if (!fs::is_regular_file(idx_path, fs_ec)) { fs_ec.clear(); idx_path = p / "consolidated.safetensors.index.json"; }
        const fs::path single_path = p / "model.safetensors";
        if (fs::is_regular_file(idx_path, fs_ec)) {
            const std::string idx_name = idx_path.filename().string();
            std::error_code ec;
            const uintmax_t idx_size = fs::file_size(idx_path, ec);
            if (ec) {
                err = "safetensors: cannot stat " + idx_name + ": " + ec.message();
                return false;
            }
            if (idx_size > kMaxHeaderBytes) {
                err = "safetensors: " + idx_name + " exceeds maximum allowed index size";
                return false;
            }
            std::ifstream in(idx_path, std::ios::binary);
            if (!in) {
                err = "safetensors: cannot open " + idx_name;
                return false;
            }
            std::string body;
            body.reserve(static_cast<size_t>(idx_size));
            char chunk[16384];
            while (in) {
                in.read(chunk, sizeof(chunk));
                const std::streamsize got = in.gcount();
                if (got <= 0) break;
                if (body.size() + static_cast<size_t>(got) > kMaxHeaderBytes) {
                    err = "safetensors: " + idx_name + " exceeds maximum allowed index size";
                    return false;
                }
                body.append(chunk, static_cast<size_t>(got));
            }
            if (in.bad()) {
                err = "safetensors: read error while reading " + idx_name;
                return false;
            }
            JVal root;
            JsonParser parser(body.data(), body.size());
            if (!parser.parse(root, err)) {
                err = "safetensors: malformed " + idx_name + ": " + err;
                return false;
            }
            const JVal* wmap = root.get("weight_map");
            if (!wmap || wmap->type != JVal::Type::Object) {
                err = "safetensors: " + idx_name + " missing weight_map";
                return false;
            }
            const fs::path canon_dir = fs::canonical(p, ec);
            if (ec) {
                err = "safetensors: cannot resolve checkpoint directory: " + ec.message();
                return false;
            }
            const std::string canon_dir_s = canon_dir.string();
            std::set<std::string> unique_files;
            for (const auto& [tname, fname] : wmap->obj) {
                (void) tname;
                if (fname.type != JVal::Type::String || fname.s.empty()) {
                    err = "safetensors: invalid shard filename in weight_map";
                    return false;
                }
                const fs::path rel(fname.s);
                if (rel.is_absolute() || rel.has_root_name() || rel.has_root_directory()) {
                    err = "safetensors: shard path '" + fname.s + "' in " + idx_name + " must be relative";
                    return false;
                }
                for (const auto& comp : rel) {
                    if (comp == "..") {
                        err = "safetensors: shard path '" + fname.s + "' in " + idx_name + " escapes checkpoint directory";
                        return false;
                    }
                }
                unique_files.insert(fname.s);
            }
            for (const std::string& f : unique_files) {
                const fs::path joined = p / f;
                const fs::path canon_shard = fs::canonical(joined, ec);
                if (ec) {
                    err = "safetensors: cannot resolve shard '" + f + "' from " + idx_name + ": " + ec.message();
                    return false;
                }
                const std::string cs = canon_shard.string();
                const bool inside = cs.size() > canon_dir_s.size() &&
                                    cs.rfind(canon_dir_s, 0) == 0 &&
                                    (canon_dir_s.back() == '/' || cs[canon_dir_s.size()] == '/');
                if (!inside) {
                    err = "safetensors: shard path '" + f + "' in " + idx_name + " escapes checkpoint directory";
                    return false;
                }
                shard_paths.push_back(canon_shard.string());
            }
        } else if (fs::is_regular_file(single_path, fs_ec)) {
            shard_paths.push_back(single_path.string());
        } else {
            fs_ec.clear();
            for (const auto& ent : fs::directory_iterator(p, fs_ec)) {
                std::error_code entry_ec;
                if (ent.is_regular_file(entry_ec) && ent.path().extension() == ".safetensors") {
                    shard_paths.push_back(ent.path().string());
                }
            }
            if (fs_ec) {
                err = "safetensors: cannot list directory " + dir_or_file + ": " + fs_ec.message();
                return false;
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        }
    } else {
        err = "safetensors: path does not exist: " + dir_or_file;
        return false;
    }

    if (shard_paths.empty()) {
        err = "safetensors: no .safetensors shards found in " + dir_or_file;
        return false;
    }

    shards.reserve(shard_paths.size());
    for (const std::string& sp : shard_paths) {
        ShardHeader hdr;
        if (!parse_shard_header(sp, hdr, err)) return false;
        const size_t idx = shards.size();
        for (const auto& [tname, entry] : hdr.tensors) {
            (void) entry;
            if (!tensor_to_shard.emplace(tname, idx).second) {
                err = "safetensors: duplicate tensor '" + tname + "' across shards";
                return false;
            }
        }
        shards.push_back(std::move(hdr));
    }
    return true;
}

const TensorEntry* ShardIndex::find(const std::string& name, std::string* shard_path) const {
    auto it = tensor_to_shard.find(name);
    if (it == tensor_to_shard.end()) return nullptr;
    const ShardHeader& hdr = shards[it->second];
    if (shard_path != nullptr) *shard_path = hdr.path;
    return hdr.find(name);
}

namespace {

constexpr uint64_t kPageAlign = 4096;

// The page-cache drop behind a read: every page the read touched is handed back to the kernel, so a boot that streams a
// 30 GiB checkpoint into pinned host RAM does not also cost 30 GiB of page cache.
void drop_pages(int fd, uint64_t begin, uint64_t bytes) {
    if (bytes == 0) return;
    const uint64_t start_off = (begin / kPageAlign) * kPageAlign;
    if (bytes > std::numeric_limits<uint64_t>::max() - begin) return;
    const uint64_t raw_end = begin + bytes;
    if (raw_end > std::numeric_limits<uint64_t>::max() - (kPageAlign - 1)) return;
    const uint64_t end_off = ((raw_end + kPageAlign - 1) / kPageAlign) * kPageAlign;
    moengine::platform::advise_dontneed(fd, start_off, end_off - start_off);
}

}  // namespace

bool stream_tensor_dontneed(const std::string& shard_path, uint64_t file_offset, uint64_t nbytes,
                            void* dst, std::string& err, size_t chunk_bytes) {
    return stream_range_dontneed(shard_path, file_offset, nbytes, dst, err, chunk_bytes);
}

bool stream_range_dontneed(const std::string& shard_path, uint64_t file_offset, uint64_t nbytes,
                           void* dst, std::string& err, size_t chunk_bytes) {
    if (nbytes == 0) return true;
    if (dst == nullptr) {
        err = "safetensors: null destination buffer";
        return false;
    }
    if (chunk_bytes == 0) chunk_bytes = 16ull << 20;

    const int fd = moengine::platform::open_fd_utf8(shard_path);
    if (fd < 0) {
        err = "safetensors: open failed for " + shard_path + ": " + std::strerror(errno);
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < nbytes) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, nbytes - done));
        if (!moengine::platform::pread_all(fd, out + done, want, file_offset + done)) {
            err = "safetensors: pread failed or unexpected EOF on " + shard_path;
            moengine::platform::close_fd(fd);
            return false;
        }
        drop_pages(fd, file_offset + done, want);
        done += want;
    }
    moengine::platform::close_fd(fd);
    return true;
}

bool stream_rows_dontneed(const std::string& shard_path, uint64_t file_offset, uint64_t file_stride, uint64_t row_bytes,
                          uint64_t rows, void* dst, std::string& err, size_t chunk_bytes) {
    if (rows == 0 || row_bytes == 0) return true;
    if (dst == nullptr) {
        err = "safetensors: null destination buffer";
        return false;
    }
    if (file_stride < row_bytes) {
        err = "safetensors: a row window whose stride is shorter than its rows";
        return false;
    }
    if (chunk_bytes == 0) chunk_bytes = 16ull << 20;

    const int fd = moengine::platform::open_fd_utf8(shard_path);
    if (fd < 0) {
        err = "safetensors: open failed for " + shard_path + ": " + std::strerror(errno);
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    std::vector<uint8_t> window;
    uint64_t row = 0;
    while (row < rows) {
        // whole rows per window, so the read is one span from the window's first row to its last
        uint64_t span = row_bytes, n = 1;
        while (n < rows - row && span <= chunk_bytes && file_stride <= chunk_bytes - span) {
            span += file_stride;
            ++n;
        }
        if (row > std::numeric_limits<uint64_t>::max() / file_stride ||
            row * file_stride > std::numeric_limits<uint64_t>::max() - file_offset) {
            err = "safetensors: row offset overflow on " + shard_path;
            moengine::platform::close_fd(fd);
            return false;
        }
        window.resize(static_cast<size_t>(span));
        const uint64_t begin = file_offset + row * file_stride;
        if (!moengine::platform::pread_all(fd, window.data(), window.size(), begin)) {
            err = "safetensors: pread failed or unexpected EOF on " + shard_path;
            moengine::platform::close_fd(fd);
            return false;
        }
        drop_pages(fd, begin, window.size());
        for (uint64_t i = 0; i < n; ++i)
            std::memcpy(out + (row + i) * row_bytes, window.data() + i * file_stride, static_cast<size_t>(row_bytes));
        row += n;
    }
    moengine::platform::close_fd(fd);
    return true;
}

}  // namespace moengine::safetensors
