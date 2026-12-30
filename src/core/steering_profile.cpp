// src/core/steering_profile.cpp - the steering profile files a start loads into its SteeringBank: the raw Hy4 direction
// table (`--ablate`'s .bin), a llama.cpp control-vector GGUF and the extractor's `moengine-steering-bank` .safetensors.
//
// All three end in the bank's one layout ([n_layers, n_streams, n_points, hidden]) and the same registration, so a model
// only ever reads a SteeringVectorSet: a single-hook set is byte-identical to the [n_layers, hidden] table it always was,
// and a model with hyper-connected streams and two residual hooks reads one direction per stream per hook.
//
// The loaders are strict on purpose: a file that does not fit the model, a truncated table or a non-finite value is a
// start-time failure (nothing is registered) rather than a model that silently serves the stock weights.
#include "moengine/core/slot_modifiers.hpp"

#include "moengine/platform/file.hpp"
#include "moengine/safetensors/reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace moengine::core {
namespace {

constexpr uint32_t kSteerModeMask = kSteerProjectOut | kSteerAdditive;
/// The largest steering file this reads: a 62-layer, 8-stream, 2-point, 8192-wide table is ~32 MiB.
constexpr uint64_t kMaxProfileBytes = 256ull << 20;

std::string num(long long v) { return std::to_string(v); }

bool all_zero(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (v[i] != 0.0f) return false;
    return true;
}

bool finite(const std::vector<float>& v) {
    for (const float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

/// The mode a name stands for: `project`/`project_out` and `add`/`additive`; false for anything else.
bool mode_of(const std::string& text, uint32_t& mode) {
    if (text == "project" || text == "project_out") {
        mode = kSteerProjectOut;
        return true;
    }
    if (text == "add" || text == "additive") {
        mode = kSteerAdditive;
        return true;
    }
    return false;
}

/// The first `n` bytes of `path` (a format sniff, not the file).
bool read_head(const std::string& path, size_t n, std::vector<uint8_t>& out, std::string& err) {
    uint64_t size = 0;
    if (!platform::file_size(path, size)) {
        err = path + ": cannot be read";
        return false;
    }
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) {
        err = path + ": cannot be opened";
        return false;
    }
    out.assign(std::min<uint64_t>(size, n), 0);
    const bool ok = out.empty() || platform::pread_all(fd, out.data(), out.size(), 0);
    platform::close_fd(fd);
    if (!ok) err = path + ": cannot be read";
    return ok;
}

/// Reads the whole of a small file (a direction table).
bool read_whole(const std::string& path, uint64_t limit, std::vector<uint8_t>& out, std::string& err) {
    uint64_t size = 0;
    if (!platform::file_size(path, size) || size < 16) {
        err = path + ": cannot be read or is too short for a steering table";
        return false;
    }
    if (size > limit) {
        err = path + ": " + num((long long) size) + " bytes is larger than a steering table can be (" + num((long long) limit) + ")";
        return false;
    }
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) {
        err = path + ": cannot be opened";
        return false;
    }
    out.assign((size_t) size, 0);
    const bool ok = platform::pread_all(fd, out.data(), out.size(), 0);
    platform::close_fd(fd);
    if (!ok) err = path + ": cannot be read";
    return ok;
}

int32_t i32_at(const uint8_t* p) {   // little-endian
    const uint32_t u = (uint32_t) p[0] | (uint32_t) p[1] << 8 | (uint32_t) p[2] << 16 | (uint32_t) p[3] << 24;
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof v);
    return v;
}

float bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t bits = sign;
    if (e == 0) {
        if (m == 0) return sign != 0 ? -0.0f : 0.0f;
        // subnormal: normalize
        uint32_t shift = 0;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            ++shift;
        }
        bits |= (127u - 15u + 1u - shift) << 23 | (m & 0x3ffu) << 13;
    } else if (e == 31u) {
        bits |= 0x7f800000u | m << 13;
    } else {
        bits |= (e - 15u + 127u) << 23 | m << 13;
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

/// One `.safetensors` slice of `n` values of `dtype` as float32.
bool to_floats(const std::string& path, const safetensors::TensorEntry& e, size_t n, std::vector<float>& out, std::string& err) {
    out.assign(n, 0.0f);
    if (n == 0) return true;
    const size_t elem = e.dtype == safetensors::Dtype::F32 ? 4 : 2;
    if (e.dtype != safetensors::Dtype::F32 && e.dtype != safetensors::Dtype::BF16 && e.dtype != safetensors::Dtype::F16) {
        err = path + ": " + e.name + " must be float32, bfloat16 or float16, not " + safetensors::dtype_name(e.dtype);
        return false;
    }
    if (e.nbytes() != n * elem) {
        err = path + ": " + e.name + " holds " + num((long long) e.nbytes()) + " bytes, not " + num((long long) (n * elem));
        return false;
    }
    if (e.dtype == safetensors::Dtype::F32)
        return safetensors::stream_tensor_dontneed(path, e.file_offset, n * 4, out.data(), err);
    std::vector<uint16_t> raw(n, 0);
    if (!safetensors::stream_tensor_dontneed(path, e.file_offset, n * 2, raw.data(), err)) return false;
    for (size_t i = 0; i < n; ++i) out[i] = e.dtype == safetensors::Dtype::BF16 ? bf16_to_f32(raw[i]) : f16_to_f32(raw[i]);
    return true;
}

/// A table of `layers` layers checked against the model's own layer count, with a leading all-zero slice (a 1-based layer
/// index) shifted down onto the model's layers 0..n-1.  False with `err` for a table of another depth.
bool fit_layers(const std::string& path, int32_t table_layers, bool slice0_zero, int32_t model_layers, int32_t& src0,
                int32_t& layers, std::string& err) {
    if (model_layers <= 0) {   // no model geometry to check against: take the file as it is
        src0 = 0;
        layers = table_layers;
        return true;
    }
    if (table_layers == model_layers + 1) {
        if (!slice0_zero) {
            err = path + ": " + num(table_layers) + " layers for a model of " + num(model_layers) +
                  " is 1-based, but its layer 0 is not zero";
            return false;
        }
        src0 = 1;
        layers = model_layers;
        return true;
    }
    if (table_layers != model_layers) {
        err = path + ": the table holds " + num(table_layers) + " layers, the model " + num(model_layers);
        return false;
    }
    src0 = 0;
    layers = table_layers;
    return true;
}

/// The raw Hy4 direction table: int32 L, S, P, D then L * S * P * D float32.
bool load_hy4_bin(const std::string& path, const std::vector<uint8_t>& bytes, int32_t model_layers, int32_t model_hidden,
                  const std::string& name, uint32_t mode, SteeringVectorSet& out, std::string& err) {
    const int32_t L = i32_at(bytes.data()), S = i32_at(bytes.data() + 4), P = i32_at(bytes.data() + 8), D = i32_at(bytes.data() + 12);
    if (L <= 0 || S <= 0 || P <= 0 || D <= 0) {
        err = path + ": the header states " + num(L) + " layers, " + num(S) + " streams, " + num(P) + " points and width " +
              num(D) + " (all must be positive)";
        return false;
    }
    if (P > 2) {
        err = path + ": " + num(P) + " points (a layer has at most two: post-attention and post-FFN)";
        return false;
    }
    if (model_hidden > 0 && D != model_hidden) {
        err = path + ": the vectors are " + num(D) + " wide, the model's hidden size is " + num(model_hidden);
        return false;
    }
    const uint64_t values = (uint64_t) L * (uint64_t) S * (uint64_t) P * (uint64_t) D;
    if ((uint64_t) bytes.size() != 16 + values * 4) {
        err = path + ": " + num((long long) bytes.size()) + " bytes, but " + num(L) + "x" + num(S) + "x" + num(P) + "x" + num(D) +
              " vectors need " + num((long long) (16 + values * 4));
        return false;
    }
    const size_t layer_floats = (size_t) S * (size_t) P * (size_t) D;
    const float* data = reinterpret_cast<const float*>(bytes.data() + 16);
    int32_t src0 = 0, layers = L;
    if (!fit_layers(path, L, all_zero(data, layer_floats), model_layers, src0, layers, err)) return false;

    std::vector<float> vectors((size_t) layers * layer_floats);
    std::memcpy(vectors.data(), data + (size_t) src0 * layer_floats, vectors.size() * sizeof(float));
    if (!finite(vectors)) {
        err = path + ": a vector holds a non-finite value";
        return false;
    }
    out = SteeringVectorSet{};
    out.name = name;
    out.mode = mode;
    out.n_layers = layers;
    out.n_streams = S;
    out.n_points = P;
    out.hidden_size = D;
    out.vectors = std::move(vectors);
    return true;
}

/// OpenUncensored's `abliteration_edit.safetensors`: per-block `B.<b>` [D, R] orthonormal refusal bases with optional
/// `s.<b>` [R] per-vector strengths.  Packed as one [n_layers, 1, R, D] set; column k is stored as sqrt(s[k]) * B[:, k].
bool load_abliteration_bank_safetensors(const std::string& path, int32_t model_layers, int32_t model_hidden,
                                        const std::string& name, uint32_t mode, const safetensors::ShardHeader& header,
                                        SteeringVectorSet& out, std::string& err) {
    if (model_layers <= 0) {
        err = path + ": an abliteration file needs the model's layer count";
        return false;
    }
    struct BlockRef {
        int32_t layer = 0;
        const safetensors::TensorEntry* b = nullptr;
    };
    std::vector<BlockRef> blocks;
    for (const auto& [tname, entry] : header.tensors) {
        if (tname.size() < 3 || tname.compare(0, 2, "B.") != 0) continue;
        const std::string suffix = tname.substr(2);
        bool digits = true;
        int64_t layer = 0;
        for (const char ch : suffix) {
            if (ch < '0' || ch > '9') {
                digits = false;
                break;
            }
            layer = layer * 10 + (ch - '0');
            if (layer > std::numeric_limits<int32_t>::max()) {
                digits = false;
                break;
            }
        }
        if (!digits || layer < 0 || layer >= model_layers) continue;
        blocks.push_back({static_cast<int32_t>(layer), &entry});
    }
    if (blocks.empty()) {
        err = path + ": no 'steer." + name + ".vectors' tensor and no abliteration B.<block> tensor for this model";
        return false;
    }
    std::sort(blocks.begin(), blocks.end(), [](const BlockRef& a, const BlockRef& b) { return a.layer < b.layer; });

    int32_t D = 0, R = 0;
    for (const BlockRef& br : blocks) {
        const safetensors::TensorEntry& e = *br.b;
        if (e.shape.size() != 2 || e.shape[0] <= 0 || e.shape[1] <= 0) {
            err = path + ": " + e.name + " must be [D, R]";
            return false;
        }
        if (e.shape[1] > 16) {
            err = path + ": " + e.name + " has rank " + num((long long) e.shape[1]) + " (at most 16)";
            return false;
        }
        if (e.shape[0] > std::numeric_limits<int32_t>::max()) {
            err = path + ": " + e.name + " is too wide";
            return false;
        }
        const int32_t ed = static_cast<int32_t>(e.shape[0]);
        const int32_t er = static_cast<int32_t>(e.shape[1]);
        if (model_hidden > 0 && ed != model_hidden) {
            err = path + ": " + e.name + " is " + num(ed) + " wide, the model's hidden size is " + num(model_hidden);
            return false;
        }
        if (D == 0) {
            D = ed;
            R = er;
        } else if (ed != D || er != R) {
            err = path + ": " + e.name + " shape does not match the other B.<block> tensors";
            return false;
        }
    }

    out = SteeringVectorSet{};
    out.name = name;
    out.mode = mode;
    out.n_layers = model_layers;
    out.n_streams = 1;
    out.n_points = R;
    out.hidden_size = D;
    out.keep_scale = true;
    const size_t per_layer = static_cast<size_t>(R) * static_cast<size_t>(D);
    out.vectors.assign(static_cast<size_t>(model_layers) * per_layer, 0.0f);

    std::vector<float> b_vals, s_vals;
    for (const BlockRef& br : blocks) {
        if (!to_floats(path, *br.b, per_layer, b_vals, err)) return false;
        for (const float x : b_vals) {
            if (!std::isfinite(x)) {
                err = path + ": " + br.b->name + " holds a non-finite value";
                return false;
            }
        }
        s_vals.assign(static_cast<size_t>(R), 1.0f);
        const std::string s_name = "s." + std::to_string(br.layer);
        if (const safetensors::TensorEntry* s_entry = header.find(s_name); s_entry != nullptr) {
            if (s_entry->shape.size() != 1 || s_entry->shape[0] != R) {
                err = path + ": " + s_name + " must be [" + num(R) + "]";
                return false;
            }
            if (!to_floats(path, *s_entry, static_cast<size_t>(R), s_vals, err)) return false;
            for (const float x : s_vals) {
                if (!std::isfinite(x)) {
                    err = path + ": " + s_name + " holds a non-finite value";
                    return false;
                }
                if (x < 0.0f) {
                    err = path + ": " + s_name + " holds a negative strength";
                    return false;
                }
            }
        }
        float* dst = out.vectors.data() + static_cast<size_t>(br.layer) * per_layer;
        for (int32_t c = 0; c < D; ++c) {
            for (int32_t k = 0; k < R; ++k) {
                dst[static_cast<size_t>(k) * static_cast<size_t>(D) + static_cast<size_t>(c)] =
                    b_vals[static_cast<size_t>(c) * static_cast<size_t>(R) + static_cast<size_t>(k)] * std::sqrt(s_vals[k]);
            }
        }
    }
    if (!finite(out.vectors)) {
        err = path + ": the abliteration basis holds a non-finite value";
        return false;
    }
    return true;
}

/// The extractor's `moengine-steering-bank` file: one `steer.<name>.vectors` [n_layers, hidden] tensor (BF16 by default)
/// with `name`, `mode`, `n_layers`, `hidden_size` and `format` metadata (tools/extract_modifiers.py).
bool load_steering_bank_safetensors(const std::string& path, int32_t model_layers, int32_t model_hidden, const std::string& name,
                                    uint32_t default_mode, SteeringVectorSet& out, std::string& err) {
    safetensors::ShardHeader header;
    if (!safetensors::parse_shard_header(path, header, err)) return false;
    auto meta = [&](const char* key) -> const std::string* {
        const auto it = header.metadata.find(key);
        return it == header.metadata.end() ? nullptr : &it->second;
    };
    const safetensors::TensorEntry* tensor = header.find("steer." + name + ".vectors");
    if (tensor == nullptr) {   // the extractor names its one tensor after the adapter; another name is taken when it is alone
        for (const auto& [tname, entry] : header.tensors) {
            if (tname.size() < 8 || tname.compare(tname.size() - 8, 8, ".vectors") != 0) continue;
            if (tensor != nullptr) {
                err = path + ": holds more than one steering set, and none is named 'steer." + name + ".vectors'";
                return false;
            }
            tensor = &entry;
        }
    }
    if (tensor == nullptr) {
        return load_abliteration_bank_safetensors(path, model_layers, model_hidden, name, default_mode, header, out, err);
    }
    if (const std::string* format = meta("format"); format != nullptr && *format != "moengine-steering-bank") {
        err = path + ": format '" + *format + "' is not a moengine-steering-bank";
        return false;
    }
    if (tensor->shape.size() != 2 || tensor->shape[0] <= 0 || tensor->shape[1] <= 0) {
        err = path + ": " + tensor->name + " must be [n_layers, hidden_size]";
        return false;
    }
    const int32_t L = (int32_t) tensor->shape[0], D = (int32_t) tensor->shape[1];
    if (model_hidden > 0 && D != model_hidden) {
        err = path + ": " + tensor->name + " is " + num(D) + " wide, the model's hidden size is " + num(model_hidden);
        return false;
    }
    auto parse_pos_int = [](const std::string& s, int32_t expected) {
        if (s.empty()) return false;
        char* end = nullptr;
        const long v = std::strtol(s.c_str(), &end, 10);
        return end == s.c_str() + s.size() && v == (long) expected;
    };
    if (const std::string* depth = meta("n_layers"); depth != nullptr && !parse_pos_int(*depth, L)) {
        err = path + ": metadata says " + *depth + " layers, the tensor holds " + num(L);
        return false;
    }
    if (const std::string* width = meta("hidden_size"); width != nullptr && !parse_pos_int(*width, D)) {
        err = path + ": metadata says hidden_size " + *width + ", the tensor is " + num(D) + " wide";
        return false;
    }
    uint32_t mode = default_mode;
    if (const std::string* text = meta("mode"); text != nullptr && !text->empty() && !mode_of(*text, mode)) {
        err = path + ": mode '" + *text + "' is not project or add";
        return false;
    }
    std::vector<float> flat;
    if (!to_floats(path, *tensor, (size_t) L * (size_t) D, flat, err)) return false;
    int32_t src0 = 0, layers = L;
    if (!fit_layers(path, L, all_zero(flat.data(), (size_t) D), model_layers, src0, layers, err)) return false;
    std::vector<float> vectors(flat.begin() + (size_t) src0 * (size_t) D, flat.begin() + (size_t) (src0 + layers) * (size_t) D);
    if (!finite(vectors)) {
        err = path + ": a vector holds a non-finite value";
        return false;
    }
    out = SteeringVectorSet{};
    out.name = name;
    out.mode = mode;
    out.n_layers = layers;
    out.n_streams = 1;
    out.n_points = 1;
    out.hidden_size = D;
    out.vectors = std::move(vectors);
    return true;
}

}  // namespace

bool parse_steering_profile_specs(const std::string& text, std::vector<SteeringProfileSpec>& out, std::string& err) {
    std::vector<std::string> pieces;
    bool split = text.find(',') != std::string::npos;
    if (split) {   // a comma-separated list only when every piece names its file: a path with a comma stays one entry
        size_t at = 0;
        while (at <= text.size()) {
            const size_t comma = text.find(',', at);
            const std::string piece = text.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            if (piece.find('=') == std::string::npos) {
                split = false;
                break;
            }
            pieces.push_back(piece);
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    if (!split) pieces.assign(1, text);
    for (const std::string& piece : pieces) {
        const size_t eq = piece.find('=');
        if (eq == std::string::npos) {
            err = "--steering-profile '" + piece + "': expected NAME=PATH[:project|add]";
            return false;
        }
        SteeringProfileSpec spec;
        spec.name = piece.substr(0, eq);
        spec.path = piece.substr(eq + 1);
        // a trailing :project / :add is the mode; anything else after the last colon belongs to the path
        const size_t colon = spec.path.rfind(':');
        if (colon != std::string::npos) {
            const std::string tail = spec.path.substr(colon + 1);
            if (tail == "project" || tail == "add") {
                if (!mode_of(tail, spec.mode)) {
                    err = "--steering-profile '" + piece + "': unknown mode '" + tail + "'";
                    return false;
                }
                spec.path.erase(colon);
            }
        }
        if (spec.name.empty()) {
            err = "--steering-profile '" + piece + "': the profile needs a name";
            return false;
        }
        if (spec.path.empty()) {
            err = "--steering-profile '" + piece + "': the profile needs a file";
            return false;
        }
        out.push_back(std::move(spec));
    }
    return true;
}

bool load_steering_profile_file(const std::string& path, const std::string& name, uint32_t default_mode,
                                int32_t model_n_layers, int32_t model_hidden, SteeringVectorSet& out, std::string& err) {
    if (name.empty()) {
        err = "a steering profile needs a name";
        return false;
    }
    if (path.empty()) {
        err = "steering profile '" + name + "' names no file";
        return false;
    }
    if ((default_mode & kSteerModeMask) == 0) {
        err = "steering profile '" + name + "': the mode must be project or add";
        return false;
    }
    std::vector<uint8_t> head;
    if (!read_head(path, 64, head, err)) return false;
    const auto suffix = [&](const char* ext) {
        const size_t n = std::strlen(ext);
        return path.size() > n && path.compare(path.size() - n, n, ext) == 0;
    };
    bool gguf = head.size() >= 4 && std::memcmp(head.data(), "GGUF", 4) == 0;
    bool bank = false;
    if (!gguf && head.size() >= 9) {
        uint64_t hlen = 0;
        std::memcpy(&hlen, head.data(), 8);   // little-endian on both hosts this engine runs on
        bank = hlen >= 2 && hlen <= (64ull << 20) && head[8] == '{';
    }
    if (!gguf && !bank) {
        if (suffix(".gguf")) gguf = true;
        else if (suffix(".safetensors")) bank = true;
    }
    if (gguf) {
        const SteeringProfileGgufLoader loader = steering_profile_gguf_loader();
        if (loader == nullptr) {
            err = path + ": a control-vector GGUF needs the artifact GGUF reader (artifact is not linked)";
            return false;
        }
        return loader(path, model_n_layers, model_hidden, name, default_mode, out, err);
    }
    if (bank) return load_steering_bank_safetensors(path, model_n_layers, model_hidden, name, default_mode, out, err);
    std::vector<uint8_t> bytes;
    if (!read_whole(path, kMaxProfileBytes, bytes, err)) return false;
    return load_hy4_bin(path, bytes, model_n_layers, model_hidden, name, default_mode, out, err);
}

}  // namespace moengine::core
