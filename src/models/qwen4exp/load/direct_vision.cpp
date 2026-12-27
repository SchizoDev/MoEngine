// src/models/qwen4exp/load/direct_vision.cpp - a Qwen4/Qwen3.5 checkpoint's vision tower as the in-memory
// `vision/mmproj` clip GGUF.  See the header.
//
// The bytes use the same clip KV keys in the same order, the same
// qwen3vl_merger tensor names (v.patch_embd.*, v.position_embd.weight, v.post_ln.*, mm.0/mm.2 and v.blk.<L>.*), the
// same F32/BF16 forms and the same F32->BF16 truncation.  Everything stays in host memory: nothing is written to disk.
#include "moengine/models/qwen4exp/load/direct_vision.hpp"

#include "moengine/core/fp8_bits.hpp"
#include "moengine/core/model_file.hpp"
#include "moengine/kernels/f16_bits.hpp"
#include "moengine/safetensors/mmproj_builder.hpp"
#include "moengine/safetensors/quant_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace moengine::models::qwen4exp::load {
namespace {

namespace st = moengine::safetensors;
using core::Json;
using Binding = moengine::models::qwen4exp::load::TensorBinding;

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

bool read_text(const std::string& path, std::string& out) {
    std::vector<uint8_t> raw;
    std::string err;
    if (!core::read_range(core::FileRange(path), raw, err)) return false;
    out.assign(raw.begin(), raw.end());
    return true;
}

bool parse_json_file(const std::string& path, const std::string& what, Json& out, std::string& err) {
    std::string text;
    if (!read_text(path, text)) {
        err = what + ": cannot be read";
        return false;
    }
    if (!core::parse_json(text.data(), text.size(), out, err)) {
        err = what + ": " + err;
        return false;
    }
    if (!out.is_object()) {
        err = what + ": not an object";
        return false;
    }
    return true;
}

int64_t int_of(const Json* j, int64_t fallback) { return j != nullptr && j->is_number() ? j->i64() : fallback; }
std::string str_of(const Json* j, const std::string& fallback) {
    return j != nullptr && j->is_string() ? j->s : fallback;
}

bool truthy(const Json* j) {
    if (j == nullptr || j->type == Json::Type::Null) return false;
    switch (j->type) {
        case Json::Type::Bool: return j->b;
        case Json::Type::Int: return j->u != 0;
        case Json::Type::Float: return j->f != 0.0;
        case Json::Type::String: return !j->s.empty();
        case Json::Type::Array: return j->count != 0;
        case Json::Type::Object: return !j->members.empty();
        default: return false;
    }
}

bool float_triple(const Json* j, const std::string& key, float out[3], std::string& err) {
    if (j == nullptr) {
        err = "preprocessor_config.json: missing " + key;
        return false;
    }
    if (!j->is_array() || j->count != 3 || j->items.size() != 3) {
        err = "preprocessor_config.json: " + key + " is not three numbers";
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!j->items[(size_t) i].is_number() || !std::isfinite(j->items[(size_t) i].num())) {
            err = "preprocessor_config.json: " + key + " is not three finite numbers";
            return false;
        }
        out[i] = (float) j->items[(size_t) i].num();
    }
    return true;
}

uint16_t load_u16(const uint8_t* p) { return (uint16_t) (p[0] | (uint16_t) (p[1] << 8)); }
uint32_t load_u32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
void store_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xFFu);
    p[1] = (uint8_t) ((v >> 8) & 0xFFu);
}
void store_u32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t) (v & 0xFFu);
    p[1] = (uint8_t) ((v >> 8) & 0xFFu);
    p[2] = (uint8_t) ((v >> 16) & 0xFFu);
    p[3] = (uint8_t) ((v >> 24) & 0xFFu);
}
float bits_to_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t float_to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

bool is_qwen_vision_type(const std::string& t) {
    return t.rfind("qwen4", 0) == 0 || t.rfind("qwen3_5", 0) == 0;
}

bool find_vision_prefix(const st::ShardIndex& index, std::string& prefix) {
    static constexpr const char* kPrefixes[] = {"model.visual.", "model.vision.", "visual.", "vision."};
    for (const char* candidate : kPrefixes) {
        for (const auto& [name, _] : index.tensor_to_shard)
            if (starts_with(name, candidate)) {
                prefix = candidate;
                return true;
            }
    }
    return false;
}

std::string shape_text(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(shape[i]);
    }
    return s + "]";
}

struct Ctx {
    const SafetensorsSource& src;
    std::map<std::string, const Binding*> vision;

    const Binding* find(const std::string& name) const {
        if (const auto it = vision.find(name); it != vision.end()) return it->second;
        // compressed-tensors NVFP4 stores a module's weight as `.weight_packed`
        constexpr const char* kWeight = ".weight";
        const size_t wn = std::strlen(kWeight);
        if (name.size() > wn && name.compare(name.size() - wn, wn, kWeight) == 0) {
            const std::string packed = name.substr(0, name.size() - wn) + ".weight_packed";
            if (const auto it = vision.find(packed); it != vision.end()) return it->second;
        }
        return nullptr;
    }
};

/// The logical shape of a tensor: an NVFP4 packed weight's last dimension is its stored code columns; its logical
/// width is `weight_cols` (two values a U8 byte, eight an I32).
std::vector<int64_t> logical_shape(const SafetensorsSource& src, const Binding& b) {
    if (b.kind == st::ModuleWeightKind::Nvfp4 && b.shape.size() >= 2) {
        std::vector<int64_t> s = b.shape;
        s.back() = src.weight_cols(b);
        return s;
    }
    return b.shape;
}

/// A dense scale/value tensor (F32, F16 or BF16) as floats, independent of its module binding kind (a quantized
/// module's `weight_scale` binding carries the module's kind but its own storage dtype is a float).
bool read_dense_floats(const SafetensorsSource& src, const Binding& b, std::vector<float>& out, std::string& err) {
    const size_t width = b.dtype == st::Dtype::F32 ? 4 : (b.dtype == st::Dtype::BF16 || b.dtype == st::Dtype::F16) ? 2 : 0;
    if (width == 0) {
        err = b.name + " is stored as " + st::dtype_name(b.dtype) + ", not F32, BF16 or F16";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!src.stream(b, raw, err)) return false;
    if (raw.size() % width != 0) {
        err = b.name + ": byte count disagrees with its dtype";
        return false;
    }
    const size_t n = raw.size() / width;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (width == 4) {
            out[i] = bits_to_float(load_u32(raw.data() + i * 4));
        } else {
            const uint16_t h = load_u16(raw.data() + i * 2);
            out[i] = b.dtype == st::Dtype::BF16 ? st::bf16_to_f32(h) : moengine::kernels::f32_from_f16(h);
        }
    }
    return true;
}

/// One source tensor's logical values as F32, decoding BF16/F16/F32 or any quantized storage the checkpoint binder
/// resolved for it (per-tensor or block FP8, MXFP8, NVFP4).
bool decode_to_f32(const Ctx& ctx, const Binding& b, std::vector<float>& out, std::string& err) {
    const SafetensorsSource& src = ctx.src;
    const std::vector<int64_t> shape = logical_shape(src, b);
    if (shape.empty()) {
        err = b.name + ": no dimensions";
        return false;
    }
    uint64_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0 || (uint64_t) d > (uint64_t) std::numeric_limits<size_t>::max() / n ||
            n * (uint64_t) d > (uint64_t) std::numeric_limits<size_t>::max() / 4) {
            err = b.name + ": invalid dimensions " + shape_text(shape);
            return false;
        }
        n *= (uint64_t) d;
    }
    switch (b.kind) {
        case st::ModuleWeightKind::DenseBF16:
        case st::ModuleWeightKind::DenseF16:
        case st::ModuleWeightKind::DenseF32:
            if (!read_dense_floats(src, b, out, err)) return false;
            if (out.size() != (size_t) n) {
                err = b.name + ": byte count disagrees with its shape";
                return false;
            }
            return true;

        case st::ModuleWeightKind::Fp8PerTensor: {
            if (b.dtype != st::Dtype::F8_E4M3) {
                err = b.name + ": per-tensor FP8 weight is stored as " + st::dtype_name(b.dtype);
                return false;
            }
            const Binding* sb = ctx.find(b.weight_scale);
            if (sb == nullptr) {
                err = b.name + ": a per-tensor FP8 weight without its scale";
                return false;
            }
            std::vector<uint8_t> codes;
            if (!src.stream(b, codes, err)) return false;
            if ((uint64_t) codes.size() != n) {
                err = b.name + ": FP8 payload has " + std::to_string(codes.size()) + " bytes for " +
                      std::to_string(n) + " values";
                return false;
            }
            std::vector<float> scale;
            if (!read_dense_floats(src, *sb, scale, err)) return false;
            if (scale.empty()) {
                err = b.name + ": its FP8 scale is empty";
                return false;
            }
            out.resize((size_t) n);
            for (uint64_t i = 0; i < n; ++i)
                out[(size_t) i] = moengine::e4m3_to_fp32(codes[(size_t) i]) * scale[0];
            return true;
        }

        case st::ModuleWeightKind::Fp8Block128: {
            if (shape.size() != 2) {
                err = b.name + ": block FP8 weight is not 2-D";
                return false;
            }
            const Binding* sb = ctx.find(b.weight_scale);
            if (sb == nullptr) {
                err = b.name + ": a block FP8 weight without its scale";
                return false;
            }
            const int64_t rows = shape[0], cols = shape[1];
            std::vector<uint8_t> codes;
            if (!src.stream(b, codes, err)) return false;
            if ((int64_t) codes.size() != rows * cols) {
                err = b.name + ": block FP8 payload has the wrong size";
                return false;
            }
            std::vector<float> scales;
            if (!read_dense_floats(src, *sb, scales, err)) return false;
            const int64_t bm = (rows + 127) / 128, bn = (cols + 127) / 128;
            if ((int64_t) scales.size() != bm * bn) {
                err = b.name + ": block FP8 scale is not one a 128 x 128 block";
                return false;
            }
            out.resize((size_t) n);
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t c = 0; c < cols; ++c)
                    out[(size_t) (r * cols + c)] = moengine::e4m3_to_fp32(codes[(size_t) (r * cols + c)]) *
                                                   scales[(size_t) ((r / 128) * bn + c / 128)];
            return true;
        }

        case st::ModuleWeightKind::Mxfp8: {
            if (shape.size() != 2) {
                err = b.name + ": MXFP8 weight is not 2-D";
                return false;
            }
            if (b.dtype != st::Dtype::F8_E4M3) {
                err = b.name + ": MXFP8 weight is stored as " + st::dtype_name(b.dtype);
                return false;
            }
            const Binding* sb = ctx.find(b.weight_scale);
            if (sb == nullptr) {
                err = b.name + ": an MXFP8 weight without its scale";
                return false;
            }
            const int64_t rows = shape[0], cols = shape[1], groups = (cols + 31) / 32;
            std::vector<uint8_t> codes, exps;
            if (!src.stream(b, codes, err) || !src.stream(*sb, exps, err)) return false;
            if ((int64_t) codes.size() != rows * cols || (int64_t) exps.size() != rows * groups) {
                err = b.name + ": MXFP8 payload or scale has the wrong size";
                return false;
            }
            out.resize((size_t) n);
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t c = 0; c < cols; ++c)
                    out[(size_t) (r * cols + c)] = moengine::e4m3_to_fp32(codes[(size_t) (r * cols + c)]) *
                                                   std::exp2((float) exps[(size_t) (r * groups + c / 32)] - 127.0f);
            return true;
        }

        case st::ModuleWeightKind::Nvfp4: {
            if (shape.size() != 2) {
                err = b.name + ": NVFP4 weight is not 2-D";
                return false;
            }
            const int64_t rows = shape[0], cols = shape[1], groups = cols / 16;
            if (cols % 16 != 0) {
                err = b.name + ": NVFP4 columns " + std::to_string(cols) + " are not whole 16-value groups";
                return false;
            }
            const Binding* sb = ctx.find(b.weight_scale);
            const Binding* gb = ctx.find(b.global_scale);
            if (sb == nullptr || gb == nullptr) {
                err = b.name + ": an NVFP4 weight without its scales";
                return false;
            }
            std::vector<uint8_t> codes, sc;
            if (!src.stream(b, codes, err) || !src.stream(*sb, sc, err)) return false;
            if ((int64_t) codes.size() != rows * cols / 2 || (int64_t) sc.size() != rows * groups) {
                err = b.name + ": NVFP4 payload or scale has the wrong size";
                return false;
            }
            std::vector<float> g;
            if (!read_dense_floats(src, *gb, g, err)) return false;
            if (g.empty()) {
                err = b.name + ": its NVFP4 global scale is empty";
                return false;
            }
            float global = 0.0f;
            if (!st::canonicalize_global_scale(g[0], b.global_scale_is_inverted, global, err)) return false;
            static const float kE2M1[16] = {0.f,  .5f,  1.f,  1.5f, 2.f,  3.f,  4.f,  6.f,
                                            -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
            out.resize((size_t) n);
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t c = 0; c < cols; ++c) {
                    const uint8_t byte = codes[(size_t) (r * cols / 2 + c / 2)];
                    const uint8_t nib = (c & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0xF);
                    const float sub = moengine::ue4m3_to_fp32_half(sc[(size_t) (r * groups + c / 16)]) * 2.0f;
                    out[(size_t) (r * cols + c)] = kE2M1[nib] * sub * global;
                }
            return true;
        }

        default:
            err = b.name + ": stored as " + st::module_weight_kind_name(b.kind) +
                  ", which the vision projector reader cannot decode";
            return false;
    }
}

enum class Form : uint8_t { F32, BF16 };

/// The converter's `put`: values in checkpoint row-major order, GGUF shape reversed, F32 widened or BF16 narrowed by
/// dropping the low 16 significant bits (exactly Python's `view(uint32) >> 16`).
bool encode_tensor(st::MmprojBuilder& builder, const Ctx& ctx, const Binding& binding, const std::string& dst_name,
                   Form form, const std::vector<int64_t>& shape, std::string& err) {
    std::vector<float> values;
    if (!decode_to_f32(ctx, binding, values, err)) return false;
    uint64_t elems = 1;
    for (int64_t d : shape) {
        if (d <= 0 || (uint64_t) d > std::numeric_limits<uint64_t>::max() / elems) {
            err = binding.name + ": invalid dimensions " + shape_text(shape);
            return false;
        }
        elems *= (uint64_t) d;
    }
    if ((uint64_t) values.size() != elems) {
        err = binding.name + ": decoded " + std::to_string(values.size()) + " values, expected " +
              std::to_string(elems);
        return false;
    }
    std::vector<int64_t> ne(shape.rbegin(), shape.rend());
    if (form == Form::F32) {
        std::vector<uint8_t> bytes((size_t) elems * 4);
        for (uint64_t i = 0; i < elems; ++i) store_u32(bytes.data() + (size_t) (i * 4), float_to_bits(values[(size_t) i]));
        if (!builder.add_tensor(dst_name, ne, st::MmprojTensorType::F32, std::move(bytes))) {
            err = builder.error();
            return false;
        }
    } else {
        std::vector<uint8_t> bytes((size_t) elems * 2);
        for (uint64_t i = 0; i < elems; ++i)
            store_u16(bytes.data() + (size_t) (i * 2), st::f32_to_bf16(values[(size_t) i]));
        if (!builder.add_tensor(dst_name, ne, st::MmprojTensorType::BF16, std::move(bytes))) {
            err = builder.error();
            return false;
        }
    }
    return true;
}

bool put_tensor(st::MmprojBuilder& builder, const Ctx& ctx, const std::string& src_name,
                const std::string& dst_name, Form form, const std::vector<int64_t>& expected, std::string& err) {
    const Binding* b = ctx.find(src_name);
    if (b == nullptr) {
        err = "the checkpoint lacks " + src_name;
        return false;
    }
    const std::vector<int64_t> shape = logical_shape(ctx.src, *b);
    if (shape != expected) {
        err = src_name + " has shape " + shape_text(shape) + ", expected " + shape_text(expected);
        return false;
    }
    return encode_tensor(builder, ctx, *b, dst_name, form, shape, err);
}

// The patch embedding: checkpoint [out][3][t=2][patch][patch] -> two F32 GGUF tensors [out][3][patch][patch] with
// ne = {patch, patch, 3, out} (t = 0 and t = 1), exactly as the converter slices and writes them.
bool put_patch_embedding(st::MmprojBuilder& builder, const Ctx& ctx, const std::string& src_name, int64_t h,
                         int64_t patch, int64_t temporal, std::string& err) {
    const Binding* b = ctx.find(src_name);
    if (b == nullptr) {
        err = "the checkpoint lacks " + src_name;
        return false;
    }
    if (b->kind != st::ModuleWeightKind::DenseBF16 && b->kind != st::ModuleWeightKind::DenseF16 &&
        b->kind != st::ModuleWeightKind::DenseF32) {
        err = src_name + " is " + st::module_weight_kind_name(b->kind) +
              "; the patch embedding must be BF16, F16 or F32";
        return false;
    }
    const std::vector<int64_t> shape = logical_shape(ctx.src, *b);
    const bool shape_ok = shape.size() == 5 && shape[0] == h && shape[1] == 3 && shape[2] == temporal &&
                          shape[3] == patch && shape[4] == patch;
    if (!shape_ok) {
        err = src_name + " has shape " + shape_text(shape) + ", expected [" + std::to_string(h) + ", 3, " +
              std::to_string(temporal) + ", " + std::to_string(patch) + ", " + std::to_string(patch) + "]";
        return false;
    }
    std::vector<float> values;
    if (!decode_to_f32(ctx, *b, values, err)) return false;
    const int64_t PP = patch * patch;
    const uint64_t per_tap = (uint64_t) h * 3 * (uint64_t) PP;
    if (values.size() != (size_t) (per_tap * (uint64_t) temporal)) {
        err = src_name + ": decoded value count disagrees with its shape";
        return false;
    }
    for (int64_t t = 0; t < 2; ++t) {
        std::vector<uint8_t> bytes((size_t) per_tap * 4);
        for (int64_t o = 0; o < h; ++o)
            for (int64_t c = 0; c < 3; ++c) {
                const size_t src_base = (size_t) (((o * 3 + c) * temporal + t) * PP);
                const size_t dst_base = (size_t) ((o * 3 + c) * PP);
                for (int64_t k = 0; k < PP; ++k)
                    store_u32(bytes.data() + (dst_base + (size_t) k) * 4,
                              float_to_bits(values[src_base + (size_t) k]));
            }
        const char* dst_name = t == 0 ? "v.patch_embd.weight" : "v.patch_embd.weight.1";
        if (!builder.add_tensor(dst_name, {patch, patch, 3, h}, st::MmprojTensorType::F32, std::move(bytes))) {
            err = builder.error();
            return false;
        }
    }
    return true;
}

bool add_kv(st::MmprojBuilder& builder, bool ok, std::string& err) {
    if (!ok && err.empty()) err = builder.error();
    return ok;
}

}  // namespace

bool has_direct_vision(const st::ShardIndex& index) {
    std::string prefix;
    return find_vision_prefix(index, prefix);
}

bool build_direct_vision(const std::string& dir, const SafetensorsSource& source, const std::string& name,
                         std::vector<uint8_t>& out, bool& found, std::string& err) {
    out.clear();
    std::string prefix;
    found = find_vision_prefix(source.index(), prefix);
    if (!found) return true;
    err.clear();

    Ctx ctx{source, {}};
    for (const Binding& b : source.bindings())
        if (b.hf.role == TensorRole::Vision) ctx.vision.emplace(b.name, &b);

    const std::string ckpt = source.index().checkpoint_dir.empty() ? dir : source.index().checkpoint_dir;
    Json root;
    if (!parse_json_file(ckpt + "/config.json", "config.json", root, err)) return false;
    const Json* vc = root.get("vision_config");
    if (vc == nullptr || !vc->is_object()) {
        err = "config.json: no vision_config (the checkpoint carries vision tensors)";
        return false;
    }
    if (const Json* mt = vc->get("model_type"); mt != nullptr && mt->type != Json::Type::Null) {
        const std::string vt = str_of(mt, {});
        if (!is_qwen_vision_type(vt)) {
            err = "config.json: vision_config.model_type = '" + vt +
                  "'; the engine runs the Qwen3.5/Qwen4 vision tower";
            return false;
        }
    }
    if (truthy(vc->get("deepstack_visual_indexes"))) {
        err = "config.json: vision_config.deepstack_visual_indexes is not empty; the engine runs the Qwen3.5/Qwen4 "
              "vision tower without deepstack layers";
        return false;
    }
    if (const Json* act = vc->get("hidden_act"); act != nullptr && act->type != Json::Type::Null &&
        (!act->is_string() || act->s != "gelu_pytorch_tanh")) {
        err = "config.json: vision_config.hidden_act = '" + str_of(act, "?") +
              "'; the engine runs gelu_pytorch_tanh";
        return false;
    }
    const int64_t temporal = int_of(vc->get("temporal_patch_size"), 2);
    if (temporal != 2) {
        err = "config.json: vision_config.temporal_patch_size = " + std::to_string(temporal) +
              "; the engine runs temporal_patch_size 2";
        return false;
    }

    Json pp;
    std::string pp_err;
    if (!parse_json_file(ckpt + "/preprocessor_config.json", "preprocessor_config.json", pp, pp_err)) {
        if (!parse_json_file(ckpt + "/processor_config.json", "processor_config.json", pp, pp_err)) {
            err = pp_err;
            return false;
        }
    }
    const Json* ip = pp.get("image_processor");
    if (ip != nullptr && !ip->is_object()) ip = nullptr;
    const Json* mean_j = pp.get("image_mean");
    if (mean_j == nullptr && ip != nullptr) mean_j = ip->get("image_mean");
    const Json* std_j = pp.get("image_std");
    if (std_j == nullptr && ip != nullptr) std_j = ip->get("image_std");
    float mean[3], std3[3];
    if (!float_triple(mean_j, "image_mean", mean, err) || !float_triple(std_j, "image_std", std3, err)) return false;
    for (int i = 0; i < 3; ++i) {
        if (!(std3[i] > 0.0f)) {
            err = "preprocessor_config.json: image_std must be positive";
            return false;
        }
    }

    const int64_t h = int_of(vc->get("hidden_size"), 0);
    int64_t patch = int_of(vc->get("patch_size"), 0);
    if (patch <= 0) patch = int_of(pp.get("patch_size"), 0);
    int64_t ffn = int_of(vc->get("intermediate_size"), 0);
    int64_t layers = int_of(vc->get("depth"), 0);
    if (layers <= 0) layers = int_of(vc->get("num_hidden_layers"), 0);
    int64_t heads = int_of(vc->get("num_heads"), 0);
    if (heads <= 0) heads = int_of(vc->get("num_attention_heads"), 0);
    int64_t merge = int_of(vc->get("spatial_merge_size"), 0);
    if (merge <= 0) merge = int_of(vc->get("merge_size"), 0);
    if (merge <= 0) merge = int_of(pp.get("merge_size"), 0);
    const Json* text_cfg = root.get("text_config");
    const Json& text = text_cfg != nullptr && text_cfg->is_object() ? *text_cfg : root;
    int64_t proj = int_of(vc->get("out_hidden_size"), 0);
    if (proj <= 0) proj = int_of(text.get("hidden_size"), 0);
    if (h <= 0 || patch <= 0 || ffn <= 0 || layers <= 0 || heads <= 0 || merge <= 0 || proj <= 0 ||
        h % heads != 0) {
        err = "config.json: the vision tower's geometry is incomplete (hidden_size, patch_size, intermediate_size, "
              "depth, num_heads, spatial_merge_size, out_hidden_size)";
        return false;
    }

    st::MmprojBuilder b;
    if (!add_kv(b, b.add_string("general.architecture", "clip"), err)) return false;
    if (!add_kv(b, b.add_string("general.type", "mmproj"), err)) return false;
    if (!add_kv(b, b.add_string("general.name", name + " (mmproj)"), err)) return false;
    if (!add_kv(b, b.add_bool("clip.has_vision_encoder", true), err)) return false;
    if (!add_kv(b, b.add_string("clip.projector_type", "qwen3vl_merger"), err)) return false;
    if (!add_kv(b, b.add_bool("clip.use_gelu", true), err)) return false;
    if (!add_kv(b, b.add_u32("clip.vision.projection_dim", (uint32_t) proj), err)) return false;
    if (!add_kv(b, b.add_u32("clip.vision.image_size", 768), err)) return false;
    if (!add_kv(b, b.add_u32("clip.vision.patch_size", (uint32_t) patch), err)) return false;
    if (!add_kv(b, b.add_u32("clip.vision.embedding_length", (uint32_t) h), err)) return false;
    if (!add_kv(b, b.add_u32("clip.vision.feed_forward_length", (uint32_t) ffn), err)) return false;
    if (!add_kv(b, b.add_u32("clip.vision.block_count", (uint32_t) layers), err)) return false;
    if (!add_kv(b, b.add_u32("clip.vision.attention.head_count", (uint32_t) heads), err)) return false;
    if (!add_kv(b, b.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f), err)) return false;
    if (!add_kv(b, b.add_u32("clip.vision.spatial_merge_size", (uint32_t) merge), err)) return false;
    if (!add_kv(b, b.add_f32_array("clip.vision.image_mean", {mean[0], mean[1], mean[2]}), err)) return false;
    if (!add_kv(b, b.add_f32_array("clip.vision.image_std", {std3[0], std3[1], std3[2]}), err)) return false;

    struct Rule {
        const char* src;
        const char* dst;
        Form form;
        std::vector<int64_t> shape;
    };
    const std::vector<Rule> block = {
        {"attn.qkv.weight", "attn_qkv.weight", Form::BF16, {3 * h, h}},
        {"attn.qkv.bias", "attn_qkv.bias", Form::F32, {3 * h}},
        {"attn.proj.weight", "attn_out.weight", Form::BF16, {h, h}},
        {"attn.proj.bias", "attn_out.bias", Form::F32, {h}},
        {"mlp.linear_fc1.weight", "ffn_up.weight", Form::BF16, {ffn, h}},
        {"mlp.linear_fc1.bias", "ffn_up.bias", Form::F32, {ffn}},
        {"mlp.linear_fc2.weight", "ffn_down.weight", Form::BF16, {h, ffn}},
        {"mlp.linear_fc2.bias", "ffn_down.bias", Form::F32, {h}},
        {"norm1.weight", "ln1.weight", Form::F32, {h}},
        {"norm1.bias", "ln1.bias", Form::F32, {h}},
        {"norm2.weight", "ln2.weight", Form::F32, {h}},
        {"norm2.bias", "ln2.bias", Form::F32, {h}},
    };
    for (int64_t l = 0; l < layers; ++l) {
        const std::string sp = prefix + "blocks." + std::to_string(l) + ".";
        const std::string dp = "v.blk." + std::to_string(l) + ".";
        for (const Rule& r : block)
            if (!put_tensor(b, ctx, sp + r.src, dp + r.dst, r.form, r.shape, err)) return false;
    }
    const std::vector<Rule> global = {
        {"merger.norm.weight", "v.post_ln.weight", Form::F32, {h}},
        {"merger.norm.bias", "v.post_ln.bias", Form::F32, {h}},
        {"merger.linear_fc1.weight", "mm.0.weight", Form::BF16, {4 * h, 4 * h}},
        {"merger.linear_fc1.bias", "mm.0.bias", Form::F32, {4 * h}},
        {"merger.linear_fc2.weight", "mm.2.weight", Form::BF16, {proj, 4 * h}},
        {"merger.linear_fc2.bias", "mm.2.bias", Form::F32, {proj}},
        {"patch_embed.proj.bias", "v.patch_embd.bias", Form::F32, {h}},
    };
    for (const Rule& r : global)
        if (!put_tensor(b, ctx, prefix + r.src, r.dst, r.form, r.shape, err)) return false;

    // the position table: checkpoint [rows, hidden] -> GGUF [hidden, rows], F32
    {
        const Binding* pos = ctx.find(prefix + "pos_embed.weight");
        if (pos == nullptr) {
            err = "the checkpoint lacks " + prefix + "pos_embed.weight";
            return false;
        }
        const std::vector<int64_t> shape = logical_shape(ctx.src, *pos);
        if (shape.size() != 2 || shape[0] <= 0 || shape[1] != h) {
            err = prefix + "pos_embed.weight has shape " + shape_text(shape) + ", expected [rows, " +
                  std::to_string(h) + "]";
            return false;
        }
        if (!encode_tensor(b, ctx, *pos, "v.position_embd.weight", Form::F32, shape, err)) return false;
    }
    if (!put_patch_embedding(b, ctx, prefix + "patch_embed.proj.weight", h, patch, temporal, err)) return false;

    out = b.build();
    if (out.empty()) {
        err = b.error().empty() ? "the vision projector could not be serialized" : b.error();
        return false;
    }
    return true;
}

}  // namespace moengine::models::qwen4exp::load
