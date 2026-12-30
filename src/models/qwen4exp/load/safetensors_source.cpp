// src/models/qwen4exp/load/safetensors_source.cpp - a Hugging Face Qwen4 checkpoint read as this model's weight source.
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"

#include "moengine/safetensors/checkpoint_probe.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <string_view>

namespace moengine::models::qwen4exp::load {
namespace {

namespace st = moengine::safetensors;

// The suffixes a module's tensors carry in a transformers checkpoint, longest first: stripping one names the module
// whose quantization contract the tensor belongs to (`resolve_module_quant` takes that prefix).
constexpr std::string_view kModuleSuffixes[] = {
    ".weight_global_scale", ".weight_scale_inv", ".weight_scale_2", ".weight_scale", ".weight_shape",
    ".weight_packed",       ".input_global_scale", ".input_scale",   ".weight",
};
// The suffixes that only a quantized checkpoint has, and that must therefore never appear under an unquantized schema.
constexpr std::string_view kScaleSuffixes[] = {
    ".weight_global_scale", ".weight_scale_inv", ".weight_scale_2", ".weight_scale",
    ".input_global_scale",  ".input_scale", ".weight_shape",
};

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// The module prefix of a weight-family tensor, or false when the name is not part of a module (an `A_log`, a bias,
/// a PLE multiplier): those are stored as they are and no quantization contract applies to them.
bool module_of(std::string_view name, std::string& module) {
    for (const std::string_view suffix : kModuleSuffixes) {
        if (ends_with(name, suffix)) {
            module.assign(name.substr(0, name.size() - suffix.size()));
            return !module.empty();
        }
    }
    return false;
}

bool is_scale_name(std::string_view name) {
    for (const std::string_view suffix : kScaleSuffixes) {
        if (ends_with(name, suffix)) return true;
    }
    return false;
}

/// The kind of a tensor the schema does not quantize: its stored float width, never a conversion of it.
st::ModuleWeightKind dense_kind(st::Dtype d) {
    switch (d) {
        case st::Dtype::BF16: return st::ModuleWeightKind::DenseBF16;
        case st::Dtype::F16: return st::ModuleWeightKind::DenseF16;
        case st::Dtype::F32: return st::ModuleWeightKind::DenseF32;
        default: return st::ModuleWeightKind::Invalid;
    }
}

/// `layers.<i>.` -> i, and the rest after it.
bool split_layer(std::string_view rest, int64_t& layer, std::string& tail) {
    if (!rest.starts_with("layers.")) return false;
    rest.remove_prefix(7);
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) return false;
    int64_t v = 0;
    const auto res = std::from_chars(rest.data(), rest.data() + dot, v);
    if (res.ec != std::errc{} || res.ptr != rest.data() + dot || v < 0) return false;
    layer = v;
    tail.assign(rest.substr(dot + 1));
    return true;
}

/// `experts.<e>.` -> e; false for the packed `experts.gate_up_proj` form.
bool split_expert(std::string_view rest, int64_t& expert) {
    if (!rest.starts_with("experts.")) return false;
    rest.remove_prefix(8);
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) return false;
    int64_t v = 0;
    const auto res = std::from_chars(rest.data(), rest.data() + dot, v);
    if (res.ec != std::errc{} || res.ptr != rest.data() + dot || v < 0) return false;
    expert = v;
    return true;
}

}  // namespace

const char* tensor_role_name(TensorRole r) {
    switch (r) {
        case TensorRole::Embedding: return "embedding";
        case TensorRole::Head: return "head";
        case TensorRole::LayerMixer: return "mixer";
        case TensorRole::LayerRouter: return "router";
        case TensorRole::LayerSharedExpert: return "shared_expert";
        case TensorRole::LayerExpert: return "expert";
        case TensorRole::LayerExpertFused: return "expert_fused";
        case TensorRole::LayerDense: return "dense";
        case TensorRole::HyperConnection: return "hyper_connection";
        case TensorRole::Ple: return "ple";
        case TensorRole::Mtp: return "mtp";
        case TensorRole::Vision: return "vision";
        default: return "unknown";
    }
}

HfTensor map_hf_name(const std::string& hf_name) {
    HfTensor out;
    std::string_view rest(hf_name);
    // transformers' Qwen4 checkpoints keep the language model under model.language_model. (a VLM config nests its text
    // tower there); older single-tower exports drop the segment, and the MTP may hang off model.mtp.
    if (rest.starts_with("model.language_model.")) rest.remove_prefix(21);
    else if (rest.starts_with("model.")) rest.remove_prefix(6);

    if (rest == "lm_head.weight") {
        out.role = TensorRole::Head;
        out.local = "lm_head.weight";
        return out;
    }
    if (rest.starts_with("mtp.")) {
        out.role = TensorRole::Mtp;
        std::string_view m(rest);
        m.remove_prefix(4);
        if (m.starts_with("layers.")) {
            m.remove_prefix(7);
            const size_t dot = m.find('.');
            int64_t v = 0;
            if (dot != std::string_view::npos && std::from_chars(m.data(), m.data() + dot, v).ec == std::errc{})
                out.layer = v;
        }
        out.local = std::string(rest);
        return out;
    }
    if (rest.starts_with("visual.") || rest.starts_with("vision.")) {
        out.role = TensorRole::Vision;
        out.local = std::string(rest);
        return out;
    }
    if (rest.starts_with("embed_tokens.")) {
        out.role = TensorRole::Embedding;
        out.local = std::string(rest);
        return out;
    }
    if (rest.starts_with("hyper_connection_mixer.")) {
        out.role = TensorRole::HyperConnection;
        out.local = std::string(rest);
        return out;
    }

    int64_t layer = -1;
    std::string tail;
    if (!split_layer(rest, layer, tail)) {
        out.local = std::string(rest);
        return out;
    }
    out.layer = layer;
    out.local = tail;
    const std::string_view t(tail);
    if (t.starts_with("mlp.experts.")) {
        // the released checkpoints index the experts (`mlp.experts.7.gate_proj.weight`); a packed 3-D export does not
        out.role = split_expert(t.substr(4), out.expert) ? TensorRole::LayerExpert : TensorRole::LayerExpertFused;
    } else if (t.starts_with("mlp.shared_expert")) {
        out.role = TensorRole::LayerSharedExpert;   // both mlp.shared_expert.* and mlp.shared_expert_gate.weight
    } else if (t == "mlp.gate.weight") {
        out.role = TensorRole::LayerRouter;
    } else if (t.starts_with("mlp.")) {
        out.role = TensorRole::LayerDense;
    } else if (t.starts_with("self_attn.") || t.starts_with("linear_attn.")) {
        out.role = TensorRole::LayerMixer;
    } else if (t.starts_with("attn_hyper_connection.") || t.starts_with("mlp_hyper_connection.")) {
        out.role = TensorRole::HyperConnection;
    } else if (t.starts_with("ple.")) {
        out.role = TensorRole::Ple;
    }
    return out;
}

bool is_qwen4_checkpoint(const std::string& path) {
    if (!st::is_safetensors_checkpoint(path)) return false;
    std::string type, err;
    if (!st::read_hf_model_type(path, type, err)) return false;
    return type.rfind("qwen4", 0) == 0;
}

std::string logical_weight_local(const std::string& local) {
    constexpr std::string_view kPacked = ".weight_packed";
    if (ends_with(local, kPacked)) return local.substr(0, local.size() - kPacked.size()) + ".weight";
    return local;
}

const char* pack_section_for(const HfTensor& h) {
    switch (h.role) {
        case TensorRole::Embedding:
        case TensorRole::Head: return "gguf";   // the pack serves the source tensors through its GGUF view
        case TensorRole::LayerMixer:
        case TensorRole::LayerRouter:
        case TensorRole::LayerSharedExpert:
        case TensorRole::LayerDense:
        case TensorRole::HyperConnection:
        case TensorRole::Ple: return "dense";
        case TensorRole::LayerExpert:
        case TensorRole::LayerExpertFused: return "experts";
        case TensorRole::Mtp:
            return h.local.starts_with("mtp.layers.0.mlp.experts.") ? "mtp/experts" : "mtp/dense";
        case TensorRole::Vision: return "vision";
        default: return "";
    }
}

bool SafetensorsSource::open(const std::string& dir_or_file, std::string& err) {
    index_ = st::ShardIndex{};
    cfg_ = st::ModelConfig{};
    bindings_.clear();
    unmapped_.clear();
    if (!index_.open(dir_or_file, err)) return false;
    if (!st::load_model_config(index_.checkpoint_dir, cfg_, err)) return false;
    return true;
}

bool SafetensorsSource::bind(std::string& err) {
    bindings_.clear();
    unmapped_.clear();
    if (index_.shards.empty()) {
        err = "safetensors source: no shards were opened";
        return false;
    }
    if (cfg_.quant_schema == st::QuantSchema::Unsupported) {
        err = "safetensors source: unsupported quantization method '" + cfg_.quant_method_raw +
              "' (the engine reads ModelOpt/compressed-tensors NVFP4, MXFP8, FP8 and BF16 checkpoints)";
        return false;
    }

    // one resolution per module: a module's weight, its scale and its inverse-scale are the same contract
    std::map<std::string, st::ResolvedModule> resolved;
    for (const auto& [name, shard_index] : index_.tensor_to_shard) {
        std::string shard_path;
        const st::TensorEntry* entry = index_.find(name, &shard_path);
        if (entry == nullptr || shard_index >= index_.shards.size()) {
            err = "safetensors source: " + name + " has no header entry";
            return false;
        }
        TensorBinding b;
        b.name = name;
        b.shard_path = shard_path;
        b.file_offset = entry->file_offset;
        b.nbytes = entry->nbytes();
        b.dtype = entry->dtype;
        b.shape = entry->shape;
        b.hf = map_hf_name(name);
        b.pack_section = pack_section_for(b.hf);
        b.is_scale = is_scale_name(name);

        std::string module;
        if (module_of(name, module)) {
            b.module = module;
            auto it = resolved.find(module);
            if (it == resolved.end()) {
                st::ResolvedModule m;
                if (!st::resolve_module_quant(cfg_, index_, module, m, err)) {
                    err = "safetensors source: '" + name + "' (" + tensor_role_name(b.hf.role) + "): " + err;
                    return false;
                }
                it = resolved.emplace(module, std::move(m)).first;
            }
            const st::ResolvedModule& m = it->second;
            b.kind = m.kind;
            b.weight_scale = m.weight_scale_tensor;
            b.global_scale = m.global_scale_tensor;
            b.input_scale = m.input_scale_tensor;
            b.weight_shape = m.weight_shape_tensor;
            b.global_scale_is_inverted = m.global_scale_is_inverted;
            b.input_scale_is_inverted = m.input_scale_is_inverted;
            b.group_size = m.group_size;
        } else {
            b.kind = dense_kind(entry->dtype);   // a norm, a bias, a PLE multiplier: stored as it is
        }

        if (b.hf.role == TensorRole::Unknown) {
            // an unattributable *scale* means the schema mapping is incomplete, and reading on would quantize something
            // the engine did not resolve: refuse instead of guessing a role for it
            if (b.is_scale) {
                err = "safetensors source: the scale tensor '" + name + "' belongs to a module this model has no role for";
                return false;
            }
            unmapped_.push_back(name);
        } else if (b.kind == st::ModuleWeightKind::Invalid &&
                   !(b.hf.role == TensorRole::Ple && entry->dtype == st::Dtype::I64)) {
            err = "safetensors source: '" + name + "' (" + tensor_role_name(b.hf.role) + ") is stored as " +
                  st::dtype_name(entry->dtype) + ", which this engine has no role storage for";
            return false;
        }
        bindings_.push_back(std::move(b));
    }

    // Zero silent re-quantization, the other way round: an unquantized checkpoint that carries scale tensors is a
    // quantized one whose config did not resolve, and reading its codes as floats would corrupt every weight.
    if (cfg_.quant_schema == st::QuantSchema::None) {
        for (const TensorBinding& b : bindings_) {
            if (!b.is_scale) continue;
            err = "safetensors source: '" + b.name + "' is a quantization scale, but the checkpoint declares no " +
                  "quantization (config.json quant_method/quant_algo)";
            return false;
        }
    }
    return true;
}

const TensorBinding* SafetensorsSource::find(const std::string& name) const {
    for (const TensorBinding& b : bindings_)
        if (b.name == name) return &b;
    return nullptr;
}

const TensorBinding* SafetensorsSource::find_module_weight(const std::string& module_prefix) const {
    if (const TensorBinding* packed = find(module_prefix + ".weight_packed")) return packed;
    return find(module_prefix + ".weight");
}

int64_t SafetensorsSource::weight_cols(const TensorBinding& b) const {
    if (b.shape.empty()) return 0;
    if (b.shape.size() < 2) return (int64_t) b.shape[0];
    if (b.kind == st::ModuleWeightKind::Nvfp4) {
        if (b.dtype == st::Dtype::U8) return (int64_t) b.shape[1] * 2;
        if (b.dtype == st::Dtype::I32) return (int64_t) b.shape[1] * 8;
    }
    return (int64_t) b.shape[1];
}

size_t SafetensorsSource::count(TensorRole role) const {
    size_t n = 0;
    for (const TensorBinding& b : bindings_) n += b.hf.role == role ? 1 : 0;
    return n;
}

uint64_t SafetensorsSource::bytes(TensorRole role) const {
    uint64_t n = 0;
    for (const TensorBinding& b : bindings_) n += b.hf.role == role ? b.nbytes : 0;
    return n;
}

uint64_t SafetensorsSource::total_bytes() const {
    uint64_t n = 0;
    for (const TensorBinding& b : bindings_) n += b.nbytes;
    return n;
}

bool SafetensorsSource::stream(const TensorBinding& b, void* dst, uint64_t nbytes, std::string& err) const {
    if (nbytes != b.nbytes) {
        err = "safetensors source: '" + b.name + "' holds " + std::to_string(b.nbytes) + " bytes, not " +
              std::to_string(nbytes);
        return false;
    }
    return st::stream_tensor_dontneed(b.shard_path, b.file_offset, b.nbytes, dst, err);
}

bool SafetensorsSource::stream(const TensorBinding& b, std::vector<uint8_t>& out, std::string& err) const {
    out.assign(static_cast<size_t>(b.nbytes), 0);
    return stream(b, out.data(), b.nbytes, err);
}

bool SafetensorsSource::stream_rows(const TensorBinding& b, int64_t row0, int64_t rows, void* dst,
                                    std::string& err) const {
    if (rows <= 0) return true;
    if (b.shape.empty() || b.shape[0] < row0 + rows || row0 < 0) {
        err = "safetensors source: '" + b.name + "' has no rows [" + std::to_string(row0) + ", " +
              std::to_string(row0 + rows) + ")";
        return false;
    }
    if (b.nbytes % (uint64_t) b.shape[0] != 0) {
        err = "safetensors source: '" + b.name + "' does not divide into whole rows";
        return false;
    }
    const uint64_t row_bytes = b.nbytes / (uint64_t) b.shape[0];
    const uint64_t from = b.file_offset + (uint64_t) row0 * row_bytes;
    return st::stream_rows_dontneed(b.shard_path, from, row_bytes, row_bytes, (uint64_t) rows, dst, err);
}

bool SafetensorsSource::stream_slice(const TensorBinding& b, uint64_t byte_offset, uint64_t nbytes, void* dst,
                                     std::string& err) const {
    if (nbytes == 0) return true;
    if (byte_offset > b.nbytes || nbytes > b.nbytes - byte_offset) {
        err = "safetensors source: '" + b.name + "' slice [" + std::to_string(byte_offset) + ", +" +
              std::to_string(nbytes) + ") exceeds tensor size " + std::to_string(b.nbytes);
        return false;
    }
    return st::stream_tensor_dontneed(b.shard_path, b.file_offset + byte_offset, nbytes, dst, err);
}

std::string SafetensorsSource::summary() const {
    std::string s = "schema ";
    s += schema_name();
    if (cfg_.quant_schema != st::QuantSchema::None) {
        s += " (group ";
        s += std::to_string(cfg_.group_size);
        s += ")";
    }
    s += ", ";
    s += std::to_string(index_.shards.size());
    s += index_.shards.size() == 1 ? " shard, " : " shards, ";
    s += std::to_string(bindings_.size());
    s += " tensors, ";
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2f GiB", static_cast<double>(total_bytes()) / 1073741824.0);
    s += buf;
    for (const TensorRole role : {TensorRole::Embedding, TensorRole::Head, TensorRole::LayerMixer,
                                 TensorRole::LayerRouter, TensorRole::LayerSharedExpert, TensorRole::LayerExpert,
                                 TensorRole::LayerExpertFused, TensorRole::LayerDense, TensorRole::HyperConnection,
                                 TensorRole::Ple, TensorRole::Mtp, TensorRole::Vision}) {
        const size_t n = count(role);
        if (n == 0) continue;
        std::snprintf(buf, sizeof buf, "%.1f GiB", static_cast<double>(bytes(role)) / 1073741824.0);
        s += ", ";
        s += tensor_role_name(role);
        s += " ";
        s += std::to_string(n);
        s += " (";
        s += buf;
        s += ")";
    }
    if (!unmapped_.empty()) s += ", " + std::to_string(unmapped_.size()) + " unmapped";
    return s;
}

}  // namespace moengine::models::qwen4exp::load
