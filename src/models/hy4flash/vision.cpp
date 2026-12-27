// src/models/hy4flash/vision.cpp - direct `.safetensors` SigLIP2 vision tower for Hy4.1-flash: the checkpoint's
// `vit.*` tensors become the in-memory `hy_v4_flash` clip projector the shared CPU/GPU vision encoders read
// (patch weight/bias, 128x128 interpolated position grid rows 1.., 27 pre-norm GELU blocks, RMSNorm + 2x2 merge +
// 1x1 projector + per-row image_newline); preprocessing matches HYV4VLImageProcessor (smart_resize factor 32,
// bicubic stretch, mean/std 0.5, 16x16 patches in merge order).
#include "moengine/models/hy4flash/vision.hpp"

#include "moengine/core/model_file.hpp"
#include "moengine/log.hpp"
#include "moengine/safetensors/mmproj_builder.hpp"
#include "moengine/safetensors/quant_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace moengine::models::hy4flash {
namespace {

namespace st = moengine::safetensors;

int64_t ne_elems(const std::vector<int64_t>& ne) {
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    return n;
}

bool read_tensor(const st::ShardIndex& index, const std::string& name, std::vector<uint8_t>& raw,
                 const st::TensorEntry*& te, std::string& err) {
    std::string shard;
    te = index.find(name, &shard);
    if (!te) {
        err = "hy4flash vision: checkpoint lacks '" + name + "'";
        return false;
    }
    raw.resize(static_cast<size_t>(te->nbytes()));
    if (!st::stream_tensor_dontneed(shard, te->file_offset, te->nbytes(), raw.data(), err)) {
        err = "hy4flash vision: read '" + name + "': " + err;
        return false;
    }
    return true;
}

// Adds an F32 GGUF tensor from a BF16 or F32 checkpoint tensor, skipping `skip` leading elements (position table row 0).
bool put_f32(st::MmprojBuilder& b, const st::ShardIndex& index, const std::string& src, const std::string& dst,
             std::vector<int64_t> ne, int64_t skip, std::string& err) {
    std::vector<uint8_t> raw;
    const st::TensorEntry* te = nullptr;
    if (!read_tensor(index, src, raw, te, err)) return false;
    const int64_t count = ne_elems(ne);
    if (count <= 0 || te->numel() < skip + count) {
        err = "hy4flash vision: '" + src + "' has " + std::to_string(te->numel()) + " elements, expected " +
              std::to_string(skip + count);
        return false;
    }
    std::vector<float> vals(static_cast<size_t>(count));
    if (te->dtype == st::Dtype::BF16) {
        if (raw.size() < static_cast<size_t>(skip + count) * 2u) {
            err = "hy4flash vision: '" + src + "' payload is short";
            return false;
        }
        const auto* p = reinterpret_cast<const uint16_t*>(raw.data()) + skip;
        for (int64_t i = 0; i < count; ++i) vals[static_cast<size_t>(i)] = st::bf16_to_f32(p[i]);
    } else if (te->dtype == st::Dtype::F32) {
        if (raw.size() < static_cast<size_t>(skip + count) * 4u) {
            err = "hy4flash vision: '" + src + "' payload is short";
            return false;
        }
        std::memcpy(vals.data(), reinterpret_cast<const float*>(raw.data()) + skip,
                    static_cast<size_t>(count) * 4u);
    } else {
        err = "hy4flash vision: '" + src + "' is " + st::dtype_name(te->dtype) + ", expected BF16 or F32";
        return false;
    }
    if (!b.add_tensor(dst, ne, st::MmprojTensorType::F32, vals.data(), vals.size() * 4u)) {
        err = b.error();
        return false;
    }
    return true;
}

// Adds a BF16 GGUF tensor copied verbatim from a BF16 checkpoint matrix.
bool put_bf16(st::MmprojBuilder& b, const st::ShardIndex& index, const std::string& src, const std::string& dst,
              std::vector<int64_t> ne, std::string& err) {
    std::vector<uint8_t> raw;
    const st::TensorEntry* te = nullptr;
    if (!read_tensor(index, src, raw, te, err)) return false;
    const int64_t count = ne_elems(ne);
    if (te->dtype != st::Dtype::BF16 || te->numel() != count) {
        err = "hy4flash vision: '" + src + "' has " + std::to_string(te->numel()) + " " +
              st::dtype_name(te->dtype) + " elements, expected " + std::to_string(count) + " BF16";
        return false;
    }
    if (!b.add_tensor(dst, ne, st::MmprojTensorType::BF16, raw.data(), raw.size())) {
        err = b.error();
        return false;
    }
    return true;
}

bool kv(st::MmprojBuilder& b, bool ok, std::string& err) {
    if (!ok && err.empty()) err = b.error();
    return ok;
}

}  // namespace

bool build_vision_mmproj(const Hy4Meta& meta, const st::ShardIndex& index, std::vector<uint8_t>& out,
                         std::string& err) {
    err.clear();
    out.clear();
    if (!meta.vision.present) {
        err = "hy4flash vision: config.json carries no vision_config";
        return false;
    }
    const Hy4VisionConfig& vc = meta.vision;
    const int64_t E = vc.hidden_size;
    const int64_t F = vc.intermediate_size;
    const int64_t layers = vc.num_hidden_layers;
    const int64_t heads = vc.num_attention_heads;
    const int64_t patch = vc.patch_size;
    const int64_t merge = vc.spatial_merge_size;
    const int64_t proj = vc.out_hidden_size;
    const int64_t edge = patch > 0 ? vc.max_image_size / patch : 0;
    if (E != 1152 || F != 4304 || heads != 16 || patch != 16 || merge != 2 || proj <= 0 || layers < 1 ||
        edge < 2) {
        err = "hy4flash vision: unsupported vision_config geometry (expected SigLIP2 1152/4304/27 layers, patch 16, "
              "merge 2, out_hidden_size)";
        return false;
    }

    st::MmprojBuilder b;
    if (!kv(b, b.add_string("general.architecture", "clip"), err) ||
        !kv(b, b.add_string("general.type", "mmproj"), err) ||
        !kv(b, b.add_string("general.name", "Hy4.1-flash (mmproj)"), err) ||
        !kv(b, b.add_bool("clip.has_vision_encoder", true), err) ||
        !kv(b, b.add_string("clip.projector_type", "hy_v4_flash"), err) ||
        !kv(b, b.add_u32("clip.vision.image_size", static_cast<uint32_t>(vc.max_image_size)), err) ||
        !kv(b, b.add_u32("clip.vision.patch_size", static_cast<uint32_t>(patch)), err) ||
        !kv(b, b.add_u32("clip.vision.embedding_length", static_cast<uint32_t>(E)), err) ||
        !kv(b, b.add_u32("clip.vision.feed_forward_length", static_cast<uint32_t>(F)), err) ||
        !kv(b, b.add_u32("clip.vision.block_count", static_cast<uint32_t>(layers)), err) ||
        !kv(b, b.add_u32("clip.vision.attention.head_count", static_cast<uint32_t>(heads)), err) ||
        !kv(b, b.add_u32("clip.vision.spatial_merge_size", static_cast<uint32_t>(merge)), err) ||
        !kv(b, b.add_u32("clip.vision.projection_dim", static_cast<uint32_t>(proj)), err) ||
        !kv(b, b.add_f32("clip.vision.attention.layer_norm_epsilon", vc.rms_norm_eps), err) ||
        !kv(b, b.add_f32_array("clip.vision.image_mean", {0.5f, 0.5f, 0.5f}), err) ||
        !kv(b, b.add_f32_array("clip.vision.image_std", {0.5f, 0.5f, 0.5f}), err) ||
        !kv(b, b.add_u32("clip.vision.image_min_pixels", 4096), err)) {
        return false;
    }

    // Patch embedding: checkpoint [E][3][16][16] BF16 -> F32 [E][768] (the encoder's F32 conv product).
    if (!put_f32(b, index, "vit.embeddings.patch_embedding.weight", "v.patch_embd.weight", {patch, patch, 3, E}, 0, err))
        return false;
    if (!put_f32(b, index, "vit.embeddings.patch_embedding.bias", "v.patch_embd.bias", {E}, 0, err)) return false;
    // Position grid: row 0 of the checkpoint table is a never-used class slot; rows 1.. form the edge x edge grid.
    if (!put_f32(b, index, "vit.embeddings.position_embedding.weight", "v.position_embd.weight", {E, edge * edge}, E,
                 err))
        return false;

    // Perceive projector: RMSNorm, erf-GELU 2x2 merge conv (F32 [4E][E][2][2]), 1x1 conv, newline embedding.
    if (!put_f32(b, index, "vit.perceive.norm.weight", "mm.pre_norm.weight", {E}, 0, err)) return false;
    if (!put_f32(b, index, "vit.perceive.proj.0.weight", "mm.0.weight", {2, 2, E, 4 * E}, 0, err)) return false;
    if (!put_f32(b, index, "vit.perceive.proj.0.bias", "mm.0.bias", {4 * E}, 0, err)) return false;
    if (!put_f32(b, index, "vit.perceive.proj.2.weight", "mm.2.weight", {4 * E, proj}, 0, err)) return false;
    if (!put_f32(b, index, "vit.perceive.proj.2.bias", "mm.2.bias", {proj}, 0, err)) return false;
    if (!put_f32(b, index, "vit.perceive.image_newline", "v.image_newline", {proj}, 0, err)) return false;

    for (int64_t l = 0; l < layers; ++l) {
        const std::string sp = "vit.layers." + std::to_string(l) + ".";
        const std::string dp = "v.blk." + std::to_string(l) + ".";
        if (!put_f32(b, index, sp + "input_layernorm.weight", dp + "ln1.weight", {E}, 0, err) ||
            !put_f32(b, index, sp + "input_layernorm.bias", dp + "ln1.bias", {E}, 0, err) ||
            !put_f32(b, index, sp + "post_attention_layernorm.weight", dp + "ln2.weight", {E}, 0, err) ||
            !put_f32(b, index, sp + "post_attention_layernorm.bias", dp + "ln2.bias", {E}, 0, err) ||
            !put_bf16(b, index, sp + "self_attn.q_proj.weight", dp + "attn_q.weight", {E, E}, err) ||
            !put_f32(b, index, sp + "self_attn.q_proj.bias", dp + "attn_q.bias", {E}, 0, err) ||
            !put_bf16(b, index, sp + "self_attn.k_proj.weight", dp + "attn_k.weight", {E, E}, err) ||
            !put_f32(b, index, sp + "self_attn.k_proj.bias", dp + "attn_k.bias", {E}, 0, err) ||
            !put_bf16(b, index, sp + "self_attn.v_proj.weight", dp + "attn_v.weight", {E, E}, err) ||
            !put_f32(b, index, sp + "self_attn.v_proj.bias", dp + "attn_v.bias", {E}, 0, err) ||
            !put_bf16(b, index, sp + "self_attn.o_proj.weight", dp + "attn_out.weight", {E, E}, err) ||
            !put_f32(b, index, sp + "self_attn.o_proj.bias", dp + "attn_out.bias", {E}, 0, err) ||
            !put_bf16(b, index, sp + "mlp.dense_h_to_4h.weight", dp + "ffn_up.weight", {E, F}, err) ||
            !put_f32(b, index, sp + "mlp.dense_h_to_4h.bias", dp + "ffn_up.bias", {F}, 0, err) ||
            !put_bf16(b, index, sp + "mlp.dense_4h_to_h.weight", dp + "ffn_down.weight", {F, E}, err) ||
            !put_f32(b, index, sp + "mlp.dense_4h_to_h.bias", dp + "ffn_down.bias", {E}, 0, err)) {
            return false;
        }
    }
    out = b.build();
    if (out.empty()) {
        err = b.error().empty() ? "hy4flash vision: projector serialization failed" : b.error();
        return false;
    }
    return true;
}

}  // namespace moengine::models::hy4flash
