// plugins/exl3/exl3_plugin.cpp - self-contained EXL3 quarantine plugin behind FormatPluginVTable.
//
// Strictly isolated from internal engine headers: includes only moengine/plugins/format_plugin.hpp,
// plugin-local exl3_kernels.cuh, and STL.
#include "moengine/plugins/format_plugin.hpp"
#include "exl3_kernels.cuh"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <new>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kExl3Alignment = 256;
constexpr uint32_t kExl3GuardBytes = 65536;
constexpr int kExl3TypeBase = 160;

bool exl3_k2_valid(int k2) {
    if (k2 < 2 || k2 > 16) return false;
    return (k2 % 2 == 0) || k2 <= 7;
}

void write_err(char* err, size_t err_len, const std::string& msg) {
    if (err == nullptr || err_len == 0) return;
    const size_t n = std::min(msg.size(), err_len - 1);
    if (n > 0) std::memcpy(err, msg.data(), n);
    err[n] = '\0';
}

bool read_file_text(const fs::path& p, size_t max_bytes, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff sz = f.tellg();
    if (sz < 0 || static_cast<size_t>(sz) > max_bytes) return false;
    f.seekg(0, std::ios::beg);
    out.assign(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !f.read(out.data(), sz)) return false;
    return true;
}

std::string lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

// Minimal whitespace-tolerant JSON scalar lookup for flat or nested keys in EXL3 metadata/index files.
bool json_find_string(const std::string& src, const std::string& key, std::string& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = src.find(needle);
    if (pos == std::string::npos) return false;
    pos = src.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != '"') return false;
    ++pos;
    size_t end = pos;
    while (end < src.size() && src[end] != '"') {
        if (src[end] == '\\' && end + 1 < src.size()) ++end;
        ++end;
    }
    if (end >= src.size()) return false;
    out = src.substr(pos, end - pos);
    return true;
}

// Top-level (brace depth == 1) string lookup so nested vision_config.model_type cannot shadow top-level model_type.
bool json_find_top_string(const std::string& src, const std::string& key, std::string& out) {
    int depth = 0;
    size_t i = 0;
    while (i < src.size()) {
        const char c = src[i];
        if (c == '"') {
            size_t j = i + 1;
            while (j < src.size() && src[j] != '"') {
                if (src[j] == '\\' && j + 1 < src.size()) ++j;
                ++j;
            }
            if (j >= src.size()) break;
            const std::string tok = src.substr(i + 1, j - (i + 1));
            i = j + 1;
            if (depth == 1 && tok == key) {
                while (i < src.size() && std::isspace(static_cast<unsigned char>(src[i]))) ++i;
                if (i < src.size() && src[i] == ':') {
                    ++i;
                    while (i < src.size() && std::isspace(static_cast<unsigned char>(src[i]))) ++i;
                    if (i < src.size() && src[i] == '"') {
                        size_t v = i + 1;
                        while (v < src.size() && src[v] != '"') {
                            if (src[v] == '\\' && v + 1 < src.size()) ++v;
                            ++v;
                        }
                        if (v < src.size()) {
                            out = src.substr(i + 1, v - (i + 1));
                            return true;
                        }
                    }
                }
            }
            continue;
        }
        if (c == '{') ++depth;
        else if (c == '}') --depth;
        ++i;
    }
    return false;
}

bool json_find_number(const std::string& src, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = src.find(needle);
    if (pos == std::string::npos) return false;
    pos = src.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size()) return false;
    char* endp = nullptr;
    const double v = std::strtod(src.c_str() + pos, &endp);
    if (endp == src.c_str() + pos || !std::isfinite(v)) return false;
    out = v;
    return true;
}

// ---------------------------------------------------------------------------
// Self-contained Safetensors shard header scanner (no Core headers)
// ---------------------------------------------------------------------------

struct RawStEntry {
    fs::path file;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t abs_offset = 0;
    uint64_t byte_size = 0;
};

struct JsonCursor {
    const std::string& s;
    size_t p = 0;

    void skip_ws() {
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    }

    bool consume(char c) {
        skip_ws();
        if (p < s.size() && s[p] == c) {
            ++p;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                ++p;
                out.push_back(s[p++]);
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p >= s.size()) return false;
        ++p;
        return true;
    }

    bool parse_u64(uint64_t& out) {
        skip_ws();
        if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) return false;
        uint64_t v = 0;
        while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
            const uint64_t d = static_cast<uint64_t>(s[p++] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
            v = v * 10u + d;
        }
        out = v;
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (p >= s.size()) return false;
        const char c = s[p];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++p;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume(',')) continue;
                return consume('}');
            }
        }
        if (c == '[') {
            ++p;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value()) return false;
                if (consume(',')) continue;
                return consume(']');
            }
        }
        while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
               !std::isspace(static_cast<unsigned char>(s[p]))) {
            ++p;
        }
        return true;
    }
};

bool scan_safetensors_shard(const fs::path& shard_path, std::map<std::string, RawStEntry>& out, std::string& err) {
    std::error_code ec;
    const uint64_t file_size = fs::file_size(shard_path, ec);
    if (ec || file_size < 8ull) {
        err = "exl3: invalid safetensors shard size in " + shard_path.string();
        return false;
    }
    std::ifstream f(shard_path, std::ios::binary);
    if (!f) {
        err = "exl3: cannot open safetensors shard " + shard_path.string();
        return false;
    }
    uint64_t hdr_len = 0;
    if (!f.read(reinterpret_cast<char*>(&hdr_len), 8) || hdr_len == 0 ||
        hdr_len > (256ull << 20) || hdr_len > file_size - 8ull) {
        err = "exl3: invalid safetensors header length in " + shard_path.string();
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    if (!f.read(hdr.data(), static_cast<std::streamsize>(hdr_len))) {
        err = "exl3: truncated safetensors header in " + shard_path.string();
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    JsonCursor cur{hdr, 0};
    if (!cur.consume('{')) {
        err = "exl3: malformed safetensors JSON in " + shard_path.string();
        return false;
    }
    if (cur.consume('}')) return true;
    for (;;) {
        std::string name;
        if (!cur.parse_string(name) || !cur.consume(':')) {
            err = "exl3: malformed safetensors entry key in " + shard_path.string();
            return false;
        }
        if (name == "__metadata__") {
            if (!cur.skip_value()) return false;
        } else {
            if (!cur.consume('{')) return false;
            RawStEntry e;
            e.file = shard_path;
            uint64_t off_beg = 0, off_end = 0;
            bool got_offsets = false;
            if (!cur.consume('}')) {
                for (;;) {
                    std::string field;
                    if (!cur.parse_string(field) || !cur.consume(':')) return false;
                    if (field == "dtype") {
                        if (!cur.parse_string(e.dtype)) return false;
                    } else if (field == "shape") {
                        if (!cur.consume('[')) return false;
                        if (!cur.consume(']')) {
                            for (;;) {
                                uint64_t d = 0;
                                if (!cur.parse_u64(d)) return false;
                                e.shape.push_back(static_cast<int64_t>(d));
                                if (cur.consume(',')) continue;
                                if (!cur.consume(']')) return false;
                                break;
                            }
                        }
                    } else if (field == "data_offsets") {
                        if (!cur.consume('[') || !cur.parse_u64(off_beg) || !cur.consume(',') ||
                            !cur.parse_u64(off_end) || !cur.consume(']'))
                            return false;
                        got_offsets = true;
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                    if (cur.consume(',')) continue;
                    if (!cur.consume('}')) return false;
                    break;
                }
            }
            if (!got_offsets || off_end < off_beg ||
                off_beg > file_size - data_base ||
                off_end - off_beg > (file_size - data_base) - off_beg) {
                err = "exl3: invalid data_offsets for " + name;
                return false;
            }
            e.abs_offset = data_base + off_beg;
            e.byte_size = off_end - off_beg;
            out[name] = std::move(e);
        }
        if (cur.consume(',')) continue;
        if (!cur.consume('}')) {
            err = "exl3: expected '}' in safetensors header of " + shard_path.string();
            return false;
        }
        break;
    }
    return true;
}

uint32_t map_st_dtype(const std::string& dt) {
    if (dt == "BF16") return ENGINE_FMT_BF16;
    if (dt == "F32")  return ENGINE_FMT_F32;
    return ENGINE_FMT_OPAQUE;
}

struct Exl3TensorEntry {
    std::string name;
    bool is_exl3_packed = false;
    uint32_t engine_fmt = ENGINE_FMT_OPAQUE;

    // Raw single-file span (used for exl3_index.txt, .exl3 files, and unquantized safetensors like norms/embed_tokens)
    fs::path file;
    uint64_t offset = 0;
    uint64_t byte_size = 0;
    int32_t k2 = 4;
    int32_t in_dim = 0;
    int32_t out_dim = 0;

    // Packed EXL3 projection components (used when is_exl3_packed == true)
    moengine_exl3_gpu::Exl3BlobHeader hdr{};
    RawStEntry trellis_src;
    RawStEntry suh_src;
    RawStEntry svh_src;
};

struct Exl3Repo {
    fs::path root;
    int32_t default_k2 = 4;
    int32_t n_embd = 0;
    int32_t n_ff = 0;
    int32_t max_k_pad = 0;
    uint64_t epoch = 1;
    std::map<std::string, Exl3TensorEntry> tensors;
    std::map<std::pair<int32_t, int32_t>, std::string> experts;
    std::map<int32_t, uint64_t> layer_expert_bytes;
    std::map<std::string, std::string> metadata;
    std::unordered_map<const void*, moengine_exl3_gpu::BoundExl3Mat> bound;
#ifdef MOENGINE_EXL3_HAS_CUDA
    moengine_exl3_gpu::GpuContext* gpu = nullptr;
#endif

    ~Exl3Repo() {
#ifdef MOENGINE_EXL3_HAS_CUDA
        if (gpu != nullptr) {
            moengine_exl3_gpu::destroy_context(gpu);
            gpu = nullptr;
        }
#endif
    }
};

bool parse_manifest_line(const std::string& line, const fs::path& root, int32_t default_k2,
                         Exl3TensorEntry& out, int32_t& layer, int32_t& expert) {
    layer = -1;
    expert = -1;
    if (line.empty() || line[0] == '#') return false;
    std::vector<std::string> tok;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        if (i >= line.size()) break;
        size_t j = i;
        while (j < line.size() && !std::isspace(static_cast<unsigned char>(line[j]))) ++j;
        tok.push_back(line.substr(i, j - i));
        i = j;
    }
    if (tok.empty()) return false;
    auto safe_rel = [&](const std::string& rel, fs::path& dst) -> bool {
        fs::path p(rel);
        if (rel.empty() || p.is_absolute()) return false;
        for (const auto& part : p) {
            if (part == "..") return false;
        }
        dst = (root / p).lexically_normal();
        return true;
    };
    auto parse_u64_strict = [](const std::string& s, uint64_t& dst) -> bool {
        if (s.empty() || s[0] == '-' || s[0] == '+') return false;
        errno = 0;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (errno != 0 || end == s.c_str() || *end != '\0') return false;
        dst = static_cast<uint64_t>(v);
        return true;
    };
    auto parse_i32_strict = [](const std::string& s, int32_t& dst) -> bool {
        if (s.empty()) return false;
        errno = 0;
        char* end = nullptr;
        long v = std::strtol(s.c_str(), &end, 10);
        if (errno != 0 || end == s.c_str() || *end != '\0' ||
            v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) return false;
        dst = static_cast<int32_t>(v);
        return true;
    };
    if (tok[0] == "tensor" && tok.size() >= 5) {
        out.name = tok[1];
        if (!safe_rel(tok[2], out.file)) return false;
        if (!parse_u64_strict(tok[3], out.offset) || !parse_u64_strict(tok[4], out.byte_size)) return false;
        out.k2 = default_k2;
        if (tok.size() >= 6 && !parse_i32_strict(tok[5], out.k2)) return false;
        out.in_dim = 0;
        if (tok.size() >= 7 && !parse_i32_strict(tok[6], out.in_dim)) return false;
        out.out_dim = 0;
        if (tok.size() >= 8 && !parse_i32_strict(tok[7], out.out_dim)) return false;
        out.engine_fmt = ENGINE_FMT_OPAQUE;
        return exl3_k2_valid(out.k2);
    }
    if (tok[0] == "expert" && tok.size() >= 6) {
        if (!parse_i32_strict(tok[1], layer) || !parse_i32_strict(tok[2], expert)) return false;
        out.name = "layers." + std::to_string(layer) + ".experts." + std::to_string(expert);
        if (!safe_rel(tok[3], out.file)) return false;
        if (!parse_u64_strict(tok[4], out.offset) || !parse_u64_strict(tok[5], out.byte_size)) return false;
        out.k2 = default_k2;
        if (tok.size() >= 7 && !parse_i32_strict(tok[6], out.k2)) return false;
        out.in_dim = 0;
        if (tok.size() >= 8 && !parse_i32_strict(tok[7], out.in_dim)) return false;
        out.out_dim = 0;
        if (tok.size() >= 9 && !parse_i32_strict(tok[8], out.out_dim)) return false;
        out.engine_fmt = ENGINE_FMT_OPAQUE;
        return layer >= 0 && expert >= 0 && exl3_k2_valid(out.k2);
    }
    return false;
}

bool read_file_span(const fs::path& file, uint64_t offset, uint64_t byte_size, void* dst, std::string& err) {
    std::ifstream f(file, std::ios::binary);
    if (!f) {
        err = "exl3: cannot open shard " + file.string();
        return false;
    }
    f.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (byte_size > 0 && !f.read(static_cast<char*>(dst), static_cast<std::streamsize>(byte_size))) {
        err = "exl3: short read in " + file.string();
        return false;
    }
    return true;
}

bool load_safetensors_dir(const fs::path& dir, Exl3Repo& repo, std::string& err) {
    std::vector<fs::path> shards;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (lower_ascii(entry.path().extension().string()) == ".safetensors") {
            shards.push_back(entry.path());
        }
    }
    if (shards.empty()) return true;
    std::sort(shards.begin(), shards.end());

    std::map<std::string, RawStEntry> raw;
    for (const fs::path& sp : shards) {
        if (!scan_safetensors_shard(sp, raw, err)) return false;
    }

    std::set<std::string> consumed;
    for (const auto& [name, st] : raw) {
        if (!ends_with(name, ".trellis")) continue;
        const std::string prefix = name.substr(0, name.size() - 8);
        auto suh_it = raw.find(prefix + ".suh");
        auto svh_it = raw.find(prefix + ".svh");
        if (suh_it == raw.end() || svh_it == raw.end()) {
            err = "exl3: missing .suh or .svh for " + name;
            return false;
        }
        if (st.shape.size() != 3 || st.shape[0] <= 0 || st.shape[1] <= 0 || st.shape[2] <= 0) {
            err = "exl3: unexpected .trellis shape for " + name;
            return false;
        }
        if (st.shape[0] > (std::numeric_limits<int32_t>::max() / 16) ||
            st.shape[1] > (std::numeric_limits<int32_t>::max() / 16)) {
            err = "exl3: trellis dimensions overflow for " + name;
            return false;
        }
        const int32_t k_pad = static_cast<int32_t>(st.shape[0] * 16);
        const int32_t n_pad = static_cast<int32_t>(st.shape[1] * 16);
        const uint32_t tile_u16 = static_cast<uint32_t>(st.shape[2]);
        uint32_t k_bits = 0, half_k = 0;
        if (tile_u16 % 16u == 0u) {
            k_bits = tile_u16 / 16u;
            half_k = 0u;
        } else if (tile_u16 % 16u == 8u) {
            k_bits = tile_u16 / 16u;
            half_k = 1u;
        } else {
            err = "exl3: unsupported trellis tile_u16=" + std::to_string(tile_u16) + " for " + name;
            return false;
        }
        if (!moengine_exl3_gpu::valid_bitrate(k_bits, half_k)) {
            err = "exl3: unsupported bitrate (" + std::to_string(k_bits) + (half_k ? ".5" : ".0") + ") for " + name;
            return false;
        }

        uint32_t cb = moengine_exl3_gpu::kCodebook3Inst;
        if (raw.find(prefix + ".mul1") != raw.end()) {
            cb = moengine_exl3_gpu::kCodebookMul1;
            consumed.insert(prefix + ".mul1");
        } else if (raw.find(prefix + ".mcg") != raw.end()) {
            cb = moengine_exl3_gpu::kCodebookMcg;
            consumed.insert(prefix + ".mcg");
        }
        consumed.insert(name);
        consumed.insert(prefix + ".suh");
        consumed.insert(prefix + ".svh");

        const auto hdr = moengine_exl3_gpu::make_blob_header(k_bits, half_k, cb, k_pad, k_pad, n_pad, n_pad);
        const uint64_t s0 = static_cast<uint64_t>(st.shape[0]);
        const uint64_t s1 = static_cast<uint64_t>(st.shape[1]);
        const uint64_t tu = static_cast<uint64_t>(tile_u16);
        if (s0 > std::numeric_limits<uint64_t>::max() / s1 ||
            (s0 * s1) > std::numeric_limits<uint64_t>::max() / tu ||
            (s0 * s1 * tu) > std::numeric_limits<uint64_t>::max() / sizeof(uint16_t)) {
            err = "exl3: trellis byte size overflow for " + prefix;
            return false;
        }
        const uint64_t expected_trellis = s0 * s1 * tu * sizeof(uint16_t);
        if (st.byte_size != expected_trellis ||
            suh_it->second.byte_size != static_cast<uint64_t>(k_pad) * sizeof(uint16_t) ||
            svh_it->second.byte_size != static_cast<uint64_t>(n_pad) * sizeof(uint16_t)) {
            err = "exl3: byte size mismatch for " + prefix;
            return false;
        }

        Exl3TensorEntry e;
        e.name = prefix + ".weight";
        e.is_exl3_packed = true;
        e.engine_fmt = ENGINE_FMT_OPAQUE;
        e.hdr = hdr;
        e.byte_size = moengine_exl3_gpu::blob_total_bytes(hdr);
        e.k2 = static_cast<int32_t>(k_bits * 2u + half_k);
        e.in_dim = k_pad;
        e.out_dim = n_pad;
        e.trellis_src = st;
        e.suh_src = suh_it->second;
        e.svh_src = svh_it->second;
        if (k_pad > repo.max_k_pad) repo.max_k_pad = k_pad;
        repo.tensors[e.name] = std::move(e);
    }

    // Expose unquantized tensors (embed_tokens.weight, layernorms, norm.weight, etc.) verbatim.
    for (const auto& [name, st] : raw) {
        if (consumed.count(name) != 0) continue;
        if (repo.tensors.find(name) != repo.tensors.end()) continue;
        Exl3TensorEntry e;
        e.name = name;
        e.is_exl3_packed = false;
        e.engine_fmt = map_st_dtype(st.dtype);
        e.file = st.file;
        e.offset = st.abs_offset;
        e.byte_size = st.byte_size;
        repo.tensors[e.name] = std::move(e);
    }
    return true;
}

bool is_exl3_dir(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return false;
    if (fs::is_regular_file(dir / "exl3_index.txt", ec)) return true;
    std::string cfg;
    if (read_file_text(dir / "config.json", 4 * 1024 * 1024, cfg)) {
        std::string qm;
        if (json_find_string(cfg, "quant_method", qm) && lower_ascii(qm) == "exl3") return true;
        const std::string lc = lower_ascii(cfg);
        if (lc.find("exllamav3") != std::string::npos) return true;
    }
    return false;
}

int exl3_probe(const char* path) {
    if (path == nullptr || path[0] == '\0') return 0;
    const fs::path p(path);
    std::error_code ec;
    if (fs::is_regular_file(p, ec)) {
        const std::string ext = lower_ascii(p.extension().string());
        if (ext == ".exl3") return 1;
        return 0;
    }
    return is_exl3_dir(p) ? 1 : 0;
}

int exl3_open(const char* path, const char* /*swizzle_cache_dir*/,
              PluginRepoHandle* out_repo, char* err, size_t err_len) {
    if (out_repo == nullptr) {
        write_err(err, err_len, "exl3: out_repo is null");
        return -1;
    }
    *out_repo = nullptr;
    if (!exl3_probe(path)) {
        write_err(err, err_len, "exl3: path is not an EXL3 checkpoint or file");
        return -1;
    }

    auto* repo = new (std::nothrow) Exl3Repo();
    if (repo == nullptr) {
        write_err(err, err_len, "exl3: out of memory");
        return -1;
    }

    const fs::path p(path);
    std::error_code ec;
    if (fs::is_regular_file(p, ec)) {
        repo->root = p.parent_path();
        const uint64_t sz = fs::file_size(p, ec);
        Exl3TensorEntry e;
        e.name = p.stem().string();
        e.file = p;
        e.offset = 0;
        e.byte_size = ec ? 0 : sz;
        e.k2 = repo->default_k2;
        e.engine_fmt = ENGINE_FMT_OPAQUE;
        repo->tensors.emplace(e.name, std::move(e));
        *out_repo = reinterpret_cast<PluginRepoHandle>(repo);
        return 0;
    }

    repo->root = p;
    std::string cfg;
    if (read_file_text(p / "config.json", 4 * 1024 * 1024, cfg)) {
        double bpw = 0.0;
        if (json_find_number(cfg, "bits_per_weight", bpw) ||
            json_find_number(cfg, "bpw", bpw) ||
            json_find_number(cfg, "bits", bpw)) {
            const int k2 = static_cast<int>(std::llround(bpw * 2.0));
            if (!exl3_k2_valid(k2)) {
                delete repo;
                write_err(err, err_len, "exl3: unsupported bits_per_weight (k2=" + std::to_string(k2) + ")");
                return -1;
            }
            repo->default_k2 = k2;
        }
        double h = 0.0;
        if (json_find_number(cfg, "hidden_size", h) && h > 0) repo->n_embd = static_cast<int32_t>(h);
        double ff = 0.0;
        if (json_find_number(cfg, "moe_intermediate_size", ff) || json_find_number(cfg, "intermediate_size", ff)) {
            if (ff > 0) repo->n_ff = static_cast<int32_t>(ff);
        }
        std::string qm;
        if (json_find_string(cfg, "quant_method", qm) && lower_ascii(qm) != "exl3") {
            delete repo;
            write_err(err, err_len, "exl3: quant_method is '" + qm + "', expected 'exl3'");
            return -1;
        }

        std::string arch;
        if (json_find_top_string(cfg, "model_type", arch) || json_find_string(cfg, "model_type", arch)) {
            repo->metadata["general.architecture"] = arch;
        }
        std::string cb_name = "3inst";
        (void) json_find_string(cfg, "codebook", cb_name);
        repo->metadata["moengine.config_json"] = cfg;
        repo->metadata["moengine.base_dir"] = p.string();
        repo->metadata["moengine.norms_centered"] = "1";
        char eff_buf[256];
        std::snprintf(eff_buf, sizeof(eff_buf),
                      "format plugin 'exl3': Lossy / approximate (ExLlamaV3 trellis quantization, %.1f bpw, codebook=%s)",
                      static_cast<double>(repo->default_k2) * 0.5, cb_name.c_str());
        repo->metadata["moengine.effect_summary"] = eff_buf;
    }

    // Optional manifest (`exl3_index.txt`) mapping tensors and routed experts into shard blobs.
    std::string index_txt;
    if (read_file_text(p / "exl3_index.txt", 16 * 1024 * 1024, index_txt)) {
        size_t pos = 0;
        while (pos < index_txt.size()) {
            size_t nl = index_txt.find('\n', pos);
            if (nl == std::string::npos) nl = index_txt.size();
            std::string line = index_txt.substr(pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            pos = nl + 1;
            Exl3TensorEntry entry;
            int32_t layer = -1, expert = -1;
            if (!parse_manifest_line(line, p, repo->default_k2, entry, layer, expert)) continue;
            if (layer >= 0 && expert >= 0) {
                repo->experts[{layer, expert}] = entry.name;
                auto it = repo->layer_expert_bytes.find(layer);
                if (it == repo->layer_expert_bytes.end() || entry.byte_size > it->second)
                    repo->layer_expert_bytes[layer] = entry.byte_size;
            }
            repo->tensors[entry.name] = std::move(entry);
        }
    }

    // Real ExLlamaV3 .safetensors shards in the directory.
    std::string serr;
    if (!load_safetensors_dir(p, *repo, serr)) {
        delete repo;
        write_err(err, err_len, serr);
        return -1;
    }

    *out_repo = reinterpret_cast<PluginRepoHandle>(repo);
    return 0;
}

void exl3_close(PluginRepoHandle handle) {
    delete reinterpret_cast<Exl3Repo*>(handle);
}

size_t exl3_workspace_bytes(PluginRepoHandle handle, int32_t max_tokens) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    if (repo == nullptr || max_tokens <= 0) return 0;
#ifdef MOENGINE_EXL3_HAS_CUDA
    const int32_t max_k = std::max<int32_t>({repo->max_k_pad, repo->n_embd, repo->n_ff, 256});
    return moengine_exl3_gpu::workspace_bytes(max_tokens, max_k);
#else
    const size_t dim = static_cast<size_t>(std::max<int32_t>(repo->n_embd, 256));
    return static_cast<size_t>(max_tokens) * dim * sizeof(float);
#endif
}

int exl3_warmup(PluginRepoHandle handle, cudaStream_t stream) {
    auto* repo = reinterpret_cast<Exl3Repo*>(handle);
    if (repo == nullptr) return -1;
#ifdef MOENGINE_EXL3_HAS_CUDA
    // Ensure GPU context exists before any potential CUDA graph capture (R4-04).
    if (repo->gpu == nullptr) {
        repo->gpu = moengine_exl3_gpu::create_context();
        if (repo->gpu == nullptr) return -1;
    }
    return moengine_exl3_gpu::warmup_context(repo->gpu, stream);
#else
    (void) stream;
    return 0;
#endif
}

uint64_t exl3_state_epoch(PluginRepoHandle handle) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    return repo != nullptr ? repo->epoch : 0;
}

void fill_slab_desc(const Exl3TensorEntry& e, WeightSlabDesc* out_desc) {
    std::memset(out_desc, 0, sizeof(*out_desc));
    out_desc->byte_size = e.byte_size;
    out_desc->alignment = kExl3Alignment;
    out_desc->guard_bytes = e.engine_fmt == ENGINE_FMT_OPAQUE ? kExl3GuardBytes : 0u;
    out_desc->engine_fmt = e.engine_fmt;
    out_desc->n_planes = 1;
    out_desc->plane_off[0] = 0;
}

int exl3_describe_tensor(PluginRepoHandle handle, const char* name, WeightSlabDesc* out_desc) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    if (repo == nullptr || name == nullptr || out_desc == nullptr) return -1;
    auto it = repo->tensors.find(name);
    if (it == repo->tensors.end()) return -1;
    fill_slab_desc(it->second, out_desc);
    return 0;
}

int exl3_describe_expert(PluginRepoHandle handle, int32_t layer, WeightSlabDesc* out_desc) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    if (repo == nullptr || out_desc == nullptr) return -1;
    auto it = repo->layer_expert_bytes.find(layer);
    if (it == repo->layer_expert_bytes.end()) return -1;
    std::memset(out_desc, 0, sizeof(*out_desc));
    out_desc->byte_size = it->second;
    out_desc->alignment = kExl3Alignment;
    out_desc->guard_bytes = kExl3GuardBytes;
    out_desc->engine_fmt = ENGINE_FMT_OPAQUE;
    out_desc->n_planes = 1;
    out_desc->plane_off[0] = 0;
    return 0;
}

int read_entry(const Exl3TensorEntry& e, void* dst_host, size_t bytes, char* err, size_t err_len) {
    if (dst_host == nullptr || bytes < e.byte_size) {
        write_err(err, err_len, "exl3: destination buffer too small for " + e.name);
        return -1;
    }
    if (e.is_exl3_packed) {
        auto* dst = static_cast<uint8_t*>(dst_host);
        std::memset(dst, 0, static_cast<size_t>(e.byte_size));
        std::memcpy(dst, &e.hdr, sizeof(e.hdr));
        std::string rerr;
        if (!read_file_span(e.trellis_src.file, e.trellis_src.abs_offset, e.trellis_src.byte_size,
                            dst + e.hdr.trellis_off, rerr) ||
            !read_file_span(e.suh_src.file, e.suh_src.abs_offset, e.suh_src.byte_size,
                            dst + e.hdr.suh_off, rerr) ||
            !read_file_span(e.svh_src.file, e.svh_src.abs_offset, e.svh_src.byte_size,
                            dst + e.hdr.svh_off, rerr)) {
            write_err(err, err_len, rerr);
            return -1;
        }
        return 0;
    }
    std::string rerr;
    if (!read_file_span(e.file, e.offset, e.byte_size, dst_host, rerr)) {
        write_err(err, err_len, rerr);
        return -1;
    }
    return 0;
}

int exl3_read_tensor(PluginRepoHandle handle, const char* name,
                     void* dst_host, size_t bytes, char* err, size_t err_len) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    if (repo == nullptr || name == nullptr) {
        write_err(err, err_len, "exl3: invalid handle or tensor name");
        return -1;
    }
    auto it = repo->tensors.find(name);
    if (it == repo->tensors.end()) {
        write_err(err, err_len, std::string("exl3: tensor not found: ") + name);
        return -1;
    }
    return read_entry(it->second, dst_host, bytes, err, err_len);
}

int exl3_read_expert(PluginRepoHandle handle, int32_t layer, int32_t expert,
                     void* dst_host, size_t bytes, char* err, size_t err_len) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    if (repo == nullptr) {
        write_err(err, err_len, "exl3: invalid handle");
        return -1;
    }
    auto key = repo->experts.find({layer, expert});
    if (key == repo->experts.end()) {
        write_err(err, err_len, "exl3: expert (" + std::to_string(layer) + "," + std::to_string(expert) + ") not found");
        return -1;
    }
    auto it = repo->tensors.find(key->second);
    if (it == repo->tensors.end()) {
        write_err(err, err_len, "exl3: missing expert entry " + key->second);
        return -1;
    }
    return read_entry(it->second, dst_host, bytes, err, err_len);
}

int exl3_bind_tensor(PluginRepoHandle handle, const char* name, const void* dev_ptr,
                     int64_t rows, int64_t cols, char* err, size_t err_len) {
    auto* repo = reinterpret_cast<Exl3Repo*>(handle);
    if (repo == nullptr || name == nullptr || dev_ptr == nullptr) {
        write_err(err, err_len, "exl3: invalid bind_tensor arguments");
        return -1;
    }
    auto it = repo->tensors.find(name);
    if (it == repo->tensors.end() || !it->second.is_exl3_packed) {
        write_err(err, err_len, std::string("exl3: bind_tensor unknown or non-EXL3 tensor: ") + name);
        return -1;
    }
    moengine_exl3_gpu::BoundExl3Mat bm;
    bm.hdr = it->second.hdr;
    if (rows <= 0 || cols <= 0 || rows > bm.hdr.n_pad || cols > bm.hdr.k_pad) {
        write_err(err, err_len, "exl3: bind_tensor shape mismatch for " + std::string(name));
        return -1;
    }
    bm.hdr.n_out = static_cast<int32_t>(rows);
    bm.hdr.k_in  = static_cast<int32_t>(cols);
    bm.dev_base  = dev_ptr;
    repo->bound[dev_ptr] = bm;
    ++repo->epoch;
    return 0;
}

int exl3_read_metadata(PluginRepoHandle handle, const char* key,
                       void* dst, size_t* in_out_bytes, char* err, size_t err_len) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    if (repo == nullptr || key == nullptr || in_out_bytes == nullptr) {
        write_err(err, err_len, "exl3: invalid read_metadata arguments");
        return -1;
    }
    auto it = repo->metadata.find(key);
    if (it == repo->metadata.end()) {
        write_err(err, err_len, std::string("exl3: metadata key not found: ") + key);
        return -1;
    }
    const std::string& val = it->second;
    if (dst == nullptr) {
        *in_out_bytes = val.size();
        return 0;
    }
    const size_t n = std::min(*in_out_bytes, val.size());
    if (n > 0) std::memcpy(dst, val.data(), n);
    *in_out_bytes = n;
    return 0;
}

int exl3_linear_group(PluginRepoHandle handle, const void* const* weight_ptrs, int32_t n_mats,
                      const ActView* in_act, ActView* out_act, int32_t n_tokens, uint32_t epilogue,
                      void* workspace, size_t workspace_sz, uint32_t pdl_flags, cudaStream_t stream) {
    (void) epilogue;
    (void) pdl_flags;
#ifdef MOENGINE_EXL3_HAS_CUDA
    auto* repo = reinterpret_cast<Exl3Repo*>(handle);
    if (repo == nullptr || weight_ptrs == nullptr || n_mats != 1 || in_act == nullptr || out_act == nullptr ||
        in_act->dtype != ACT_F32 || out_act->dtype != ACT_F32 || n_tokens <= 0) {
        return -1;
    }
    auto it = repo->bound.find(weight_ptrs[0]);
    if (it == repo->bound.end()) return -1;
    if (repo->gpu == nullptr) {
        repo->gpu = moengine_exl3_gpu::create_context();
        if (repo->gpu == nullptr) return -1;
    }
    return moengine_exl3_gpu::linear_f32(repo->gpu, it->second,
                                         static_cast<const float*>(in_act->ptr), in_act->ld,
                                         static_cast<float*>(out_act->ptr), out_act->ld,
                                         n_tokens, workspace, workspace_sz, stream);
#else
    (void) handle; (void) weight_ptrs; (void) n_mats; (void) in_act; (void) out_act;
    (void) n_tokens; (void) workspace; (void) workspace_sz; (void) stream;
    return -1;
#endif
}

// CPU expert fallback for EXL3 slabs in ExpertTier.
size_t exl3_cpu_act_stride(PluginRepoHandle handle, int32_t /*layer*/) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    if (repo == nullptr || repo->n_embd <= 0) return 0;
    return static_cast<size_t>(repo->n_embd) * sizeof(float);
}

void exl3_cpu_quant_act(PluginRepoHandle handle, int32_t /*layer*/,
                        const float* in_f32, void* act_scratch) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    if (repo == nullptr || repo->n_embd <= 0 || in_f32 == nullptr || act_scratch == nullptr) return;
    std::memcpy(act_scratch, in_f32, static_cast<size_t>(repo->n_embd) * sizeof(float));
}

void exl3_moe_cpu(PluginRepoHandle handle, int32_t /*layer*/,
                  const void* act_scratch, const uint8_t* const* host_blobs,
                  const float* weights, int32_t n_experts, float* out_f32) {
    const auto* repo = reinterpret_cast<const Exl3Repo*>(handle);
    if (repo == nullptr || repo->n_embd <= 0 || act_scratch == nullptr || host_blobs == nullptr ||
        weights == nullptr || out_f32 == nullptr || n_experts <= 0) {
        return;
    }
    (void) weights;
    bool warned = false;
    for (int32_t e = 0; e < n_experts; ++e) {
        const uint8_t* blob = host_blobs[e];
        if (blob == nullptr) continue;
        uint32_t magic = 0;
        int32_t tid = 0;
        std::memcpy(&magic, blob, 4);
        std::memcpy(&tid, blob + 4, 4);
        if (magic != 0x43335845u || !exl3_k2_valid(tid - kExl3TypeBase)) continue;
        if (!warned) {
            std::fprintf(stderr, "exl3: CPU MoE reference path is not implemented; refusing placeholder diagonal multiply\n");
            warned = true;
        }
    }
}

const FormatPluginVTable kExl3PluginVTable = {
    "exl3",
    MOENGINE_FORMAT_PLUGIN_ABI_VERSION,
    &exl3_probe,
    &exl3_open,
    &exl3_close,
    &exl3_workspace_bytes,
    &exl3_warmup,
    &exl3_state_epoch,
    &exl3_describe_tensor,
    &exl3_describe_expert,
    &exl3_read_tensor,
    &exl3_read_expert,
    &exl3_linear_group,
    nullptr,   // moe_gpu
    &exl3_cpu_act_stride,
    &exl3_cpu_quant_act,
    &exl3_moe_cpu,
    nullptr,   // describe_container
    &exl3_bind_tensor,
    &exl3_read_metadata,
};

}  // namespace

extern "C" const FormatPluginVTable* moengine_format_plugin_exl3(void) {
    return &kExl3PluginVTable;
}
