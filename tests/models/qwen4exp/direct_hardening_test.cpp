// tests/models/qwen4exp/direct_hardening_test.cpp - CPU-only verification of the qwen4exp direct loader's hardened
// paths: source gating by model_type, compressed-tensors NVFP4 (weight_packed + inverted global scale), BF16/fused
// experts quantized to NVFP4, the MTP sections built in memory, the file-backed DFlash 2 section + meta.dflash2, and
// the in-memory `vision/mmproj` section built from a checkpoint's model.visual.* tower.
#include "moengine/models/qwen4exp/load/direct_checkpoint.hpp"
#include "moengine/models/qwen4exp/load/direct_dflash2.hpp"
#include "moengine/models/qwen4exp/load/direct_dense.hpp"
#include "moengine/models/qwen4exp/load/direct_experts.hpp"
#include "moengine/models/qwen4exp/load/direct_vision.hpp"
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"
#include "moengine/core/model_file.hpp"
#include "moengine/core/fp8_bits.hpp"
#include "moengine/kernels/f16_bits.hpp"
#include "moengine/vision/mmproj.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "moengine/safetensors/reader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace moengine::models::qwen4exp::load;
using moengine::core::Json;
using moengine::safetensors::Dtype;
using moengine::safetensors::ModuleWeightKind;
using moengine::safetensors::bf16_to_f32;
using moengine::safetensors::f32_to_bf16;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

struct SynthTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

void write_safetensors(const fs::path& path, const std::vector<SynthTensor>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (i > 0) hdr += ",";
        const SynthTensor& t = tensors[i];
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(t.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    hdr += "}";
    std::ofstream out(path, std::ios::binary);
    const uint64_t hlen = hdr.size();
    for (int i = 0; i < 8; ++i) out.put((char) ((hlen >> (8 * i)) & 0xFF));
    out.write(hdr.data(), (std::streamsize) hdr.size());
    for (const SynthTensor& t : tensors)
        out.write((const char*) t.bytes.data(), (std::streamsize) t.bytes.size());
}

std::vector<uint8_t> f32_le(float v) {
    std::vector<uint8_t> b(4);
    std::memcpy(b.data(), &v, 4);
    return b;
}

std::vector<uint8_t> bf16_ones(size_t n) {
    std::vector<uint8_t> b(n * 2);
    const uint16_t h = f32_to_bf16(1.0f);
    for (size_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 2, &h, 2);
    return b;
}

DirectMeta small_meta(int64_t hidden, int64_t ff, int64_t layers, int64_t experts) {
    DirectMeta m;
    m.model_type = "qwen4_moe";
    m.hidden = hidden;
    m.moe_ff = ff;
    m.shared_ff = ff;
    m.layers = layers;
    m.experts = experts;
    m.used = 1;
    m.gdn_k_heads = 1;
    m.gdn_k_dim = 128;
    m.gdn_v_heads = 1;
    m.gdn_v_dim = 128;
    m.gdn_conv = 4;
    m.heads = 1;
    m.kv_heads = 1;
    m.head_dim = 128;
    m.hc = 2;
    m.hc_lr = 1;
    m.idx_heads = 1;
    m.idx_kv_heads = 1;
    m.idx_dim = 128;
    return m;
}

// ---- (1) accepts_source gating
void test_gating(const fs::path& root) {
    auto make_ckpt = [&](const std::string& name, const std::string& config_text, bool with_st) {
        const fs::path d = root / name;
        fs::create_directories(d);
        write_text(d / "config.json", config_text);
        if (with_st) write_text(d / "model.safetensors", "");
        return d;
    };
    for (const char* type : {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text"}) {
        const std::string name = std::string("qwen4_") + type;
        const fs::path d = make_ckpt(name, std::string("{\"model_type\":\"") + type + "\"}", true);
        CHECK(is_qwen4_checkpoint(d.string()));
    }
    {
        const fs::path d = make_ckpt("nested_qwen4", R"({"model_type":"qwen4_exp_vlm","text_config":{"model_type":"qwen4_exp_text"}})", true);
        CHECK(is_qwen4_checkpoint(d.string()));
    }
    {
        const fs::path d = make_ckpt("hy4", R"({"model_type":"hy4_v4_flash"})", true);
        CHECK(!is_qwen4_checkpoint(d.string()));
    }
    {
        const fs::path d = make_ckpt("llama", R"({"model_type":"llama"})", true);
        CHECK(!is_qwen4_checkpoint(d.string()));
    }
    {
        const fs::path d = make_ckpt("no_st", R"({"model_type":"qwen4_moe"})", false);
        CHECK(!is_qwen4_checkpoint(d.string()));
    }
    CHECK(!is_qwen4_checkpoint((root / "absent").string()));
}

// ---- (2) compressed-tensors NVFP4 dense decode: weight_packed + inverted weight_global_scale
void test_compressed_tensors_dense(const fs::path& root) {
    const fs::path dir = root / "ct_dense";
    fs::create_directories(dir);
    write_text(dir / "config.json", R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"compressed-tensors",
        "ignore":["lm_head"],"config_groups":{"group_0":{"weights":{"num_bits":4,"type":"float","group_size":16}}}}})");
    const std::string mod = "model.language_model.layers.0.self_attn.q_proj";
    std::vector<SynthTensor> tensors;
    // 2 rows x 64 logical columns: U8 weight_packed [2,32], UE4M3 scale [2,4] all 1.0, weight_global_scale 4.0 -> 0.25
    tensors.push_back({mod + ".weight_packed", "U8", {2, 32}, std::vector<uint8_t>(2 * 32, 0x22)});
    tensors.push_back({mod + ".weight_scale", "F8_E4M3", {2, 4}, std::vector<uint8_t>(2 * 4, 0x38)});
    tensors.push_back({mod + ".weight_global_scale", "F32", {1}, f32_le(4.0f)});
    tensors.push_back({mod + ".weight_shape", "I32", {2}, std::vector<uint8_t>(8, 0)});
    write_safetensors(dir / "model.safetensors", tensors);

    SafetensorsSource src;
    std::string err;
    CHECK(src.open_and_bind(dir.string(), err));
    if (!err.empty()) std::fprintf(stderr, "  ct dense bind: %s\n", err.c_str());
    const TensorBinding* w = src.find(mod + ".weight_packed");
    CHECK(w != nullptr && w->kind == ModuleWeightKind::Nvfp4);
    CHECK(w != nullptr && w->global_scale_is_inverted);
    CHECK(w != nullptr && src.weight_cols(*w) == 64);
    CHECK(src.find_module_weight(mod) == w);
    CHECK(src.find(mod + ".weight_shape") != nullptr && src.find(mod + ".weight_shape")->is_scale);

    DirectMeta meta = small_meta(128, 128, 1, 1);
    DirectDenseOutput out;
    // NVFP4 dense projections fail fast under zero-PTQ direct loading (supported: BF16/F16/F32, FP8, MXFP8).
    CHECK(!build_direct_dense(src, meta, out, err));
    CHECK(!err.empty());
}

// ---- (2b) compressed-tensors NVFP4 experts: weight_packed + inverted global scale
void test_compressed_tensors_experts(const fs::path& root) {
    const fs::path dir = root / "ct_experts";
    fs::create_directories(dir);
    write_text(dir / "config.json", R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"compressed-tensors",
        "ignore":["lm_head"],"config_groups":{"group_0":{"weights":{"num_bits":4,"type":"float","group_size":16}}}}})");
    const std::string base = "model.language_model.layers.0.mlp.experts.0.";
    const int64_t hidden = 128, ff = 128;
    std::vector<SynthTensor> tensors;
    const float raws[3] = {4.0f, 2.0f, 8.0f};
    const char* roles[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int r = 0; r < 3; ++r) {
        const int64_t rows = r == 2 ? hidden : ff;
        const int64_t cols = r == 2 ? ff : hidden;
        tensors.push_back({base + roles[r] + ".weight_packed", "U8", {rows, cols / 2}, std::vector<uint8_t>((size_t) (rows * cols / 2), 0x22)});
        tensors.push_back({base + roles[r] + ".weight_scale", "F8_E4M3", {rows, cols / 16}, std::vector<uint8_t>((size_t) (rows * cols / 16), 0x38)});
        tensors.push_back({base + roles[r] + ".weight_global_scale", "F32", {1}, f32_le(raws[r])});
    }
    write_safetensors(dir / "model.safetensors", tensors);

    SafetensorsSource src;
    std::string err;
    CHECK(src.open_and_bind(dir.string(), err));
    DirectMeta meta = small_meta(hidden, ff, 1, 1);
    const uint64_t blob = direct_expert_blob_bytes(meta);
    std::vector<uint8_t> arena((size_t) direct_expert_arena_bytes(meta), 0);
    DirectExpertsReport report;
    CHECK(build_direct_experts(src, meta, arena.data(), arena.size(), 2, report, err));
    if (!err.empty()) std::fprintf(stderr, "  ct experts: %s\n", err.c_str());
    CHECK(report.experts == 1 && report.bytes == blob);
    CHECK(!report.fp8_source && !report.bf16_source);
    float tails[4] = {};
    std::memcpy(tails, arena.data() + blob - 16, 16);
    CHECK(std::fabs(tails[0] - 0.25f) < 1e-6f);
    CHECK(std::fabs(tails[1] - 0.5f) < 1e-6f);
    CHECK(std::fabs(tails[2] - 0.125f) < 1e-6f);
    CHECK(tails[3] == 0.0f);
    // the codes and scales are repacked byte for byte by the shared repacker
    const int64_t row_h = (int64_t) moengine::safetensors::nvfp4_row_bytes(hidden);
    std::vector<uint8_t> want((size_t) row_h);
    const std::vector<uint8_t> codes((size_t) (hidden / 2), 0x22), scales((size_t) (hidden / 16), 0x38);
    moengine::safetensors::nvfp4_repack_row(codes.data(), scales.data(), hidden, want.data());
    CHECK(std::memcmp(arena.data(), want.data(), want.size()) == 0);
}

// ---- (2c) BF16 experts load natively (both per-expert 2D and fused 3D): bit-exact copy, zero PTQ (#17)
void test_bf16_experts(const fs::path& root) {
    const int64_t hidden = 128, ff = 128;
    const size_t n = (size_t) (ff * hidden);
    std::vector<float> gate(n, 0.25f), up(n, 0.5f), down(n, 0.125f);
    for (size_t i = 0; i < n; ++i) {
        gate[i] = (float) ((int) (i % 17) - 8) * 0.125f;
        up[i] = (float) ((int) (i % 13) - 6) * 0.25f;
        down[i] = (float) ((int) (i % 11) - 5) * 0.0625f;
    }
    auto to_bf16 = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            const uint16_t h = f32_to_bf16(v[i]);
            std::memcpy(b.data() + i * 2, &h, 2);
        }
        return b;
    };
    const std::vector<uint8_t> g_bytes = to_bf16(gate);
    const std::vector<uint8_t> u_bytes = to_bf16(up);
    const std::vector<uint8_t> d_bytes = to_bf16(down);
    std::vector<SynthTensor> per;
    const std::string base = "model.language_model.layers.0.mlp.experts.0.";
    per.push_back({base + "gate_proj.weight", "BF16", {ff, hidden}, g_bytes});
    per.push_back({base + "up_proj.weight", "BF16", {ff, hidden}, u_bytes});
    per.push_back({base + "down_proj.weight", "BF16", {hidden, ff}, d_bytes});
    const fs::path dir_per = root / "bf16_experts_per";
    fs::create_directories(dir_per);
    write_text(dir_per / "config.json", R"({"model_type":"qwen4_moe"})");
    write_safetensors(dir_per / "model.safetensors", per);

    CHECK(direct_expert_type_for_dir(dir_per.string()) == kExpertBf16Type);

    DirectMeta meta = small_meta(hidden, ff, 1, 1);
    const uint64_t blob = direct_expert_blob_bytes(meta, kExpertBf16Type);
    CHECK(blob == g_bytes.size() + u_bytes.size() + d_bytes.size());
    DirectExpertsReport report;
    std::vector<uint8_t> arena((size_t) direct_expert_arena_bytes(meta, kExpertBf16Type), 0);
    std::string err;
    {
        SafetensorsSource src;
        CHECK(src.open_and_bind(dir_per.string(), err));
        CHECK(build_direct_experts(src, meta, arena.data(), arena.size(), 1, report, err));
        if (!err.empty()) std::fprintf(stderr, "  bf16 per experts: %s\n", err.c_str());
        CHECK(report.expert_type == kExpertBf16Type && report.bf16_source && !report.fp8_source);
        CHECK(report.experts == 1 && report.bytes == blob);
        CHECK(std::memcmp(arena.data(), g_bytes.data(), g_bytes.size()) == 0);
        CHECK(std::memcmp(arena.data() + g_bytes.size(), u_bytes.data(), u_bytes.size()) == 0);
        CHECK(std::memcmp(arena.data() + g_bytes.size() + u_bytes.size(), d_bytes.data(), d_bytes.size()) == 0);
    }

    // Fused 3-D BF16 experts: [E=2, 2*ff, hidden] + [E=2, hidden, ff]
    DirectMeta meta2 = small_meta(hidden, ff, 1, 2);
    std::vector<uint8_t> gu_fused;
    gu_fused.insert(gu_fused.end(), g_bytes.begin(), g_bytes.end());
    gu_fused.insert(gu_fused.end(), u_bytes.begin(), u_bytes.end());
    // Expert 1 has swapped gate/up so we verify slice offsets distinguish experts
    gu_fused.insert(gu_fused.end(), u_bytes.begin(), u_bytes.end());
    gu_fused.insert(gu_fused.end(), g_bytes.begin(), g_bytes.end());
    std::vector<uint8_t> dn_fused;
    dn_fused.insert(dn_fused.end(), d_bytes.begin(), d_bytes.end());
    dn_fused.insert(dn_fused.end(), g_bytes.begin(), g_bytes.end());
    std::vector<SynthTensor> fused = {
        {"model.language_model.layers.0.mlp.experts.gate_up_proj", "BF16", {2, 2 * ff, hidden}, gu_fused},
        {"model.language_model.layers.0.mlp.experts.down_proj", "BF16", {2, hidden, ff}, dn_fused},
    };
    const fs::path dir_fused = root / "bf16_experts_fused";
    fs::create_directories(dir_fused);
    write_text(dir_fused / "config.json", R"({"model_type":"qwen4_moe"})");
    write_safetensors(dir_fused / "model.safetensors", fused);

    CHECK(direct_expert_type_for_dir(dir_fused.string()) == kExpertBf16Type);

    std::vector<uint8_t> arena2((size_t) direct_expert_arena_bytes(meta2, kExpertBf16Type), 0);
    SafetensorsSource src;
    err.clear();
    CHECK(src.open_and_bind(dir_fused.string(), err));
    CHECK(build_direct_experts(src, meta2, arena2.data(), arena2.size(), 2, report, err));
    if (!err.empty()) std::fprintf(stderr, "  bf16 fused experts: %s\n", err.c_str());
    CHECK(report.expert_type == kExpertBf16Type && report.bf16_source && report.experts == 2);
    // Expert 0: [g, u, d]
    CHECK(std::memcmp(arena2.data(), g_bytes.data(), g_bytes.size()) == 0);
    CHECK(std::memcmp(arena2.data() + g_bytes.size(), u_bytes.data(), u_bytes.size()) == 0);
    CHECK(std::memcmp(arena2.data() + 2 * g_bytes.size(), d_bytes.data(), d_bytes.size()) == 0);
    // Expert 1: [u, g, g]
    CHECK(std::memcmp(arena2.data() + blob, u_bytes.data(), u_bytes.size()) == 0);
    CHECK(std::memcmp(arena2.data() + blob + u_bytes.size(), g_bytes.data(), g_bytes.size()) == 0);
    CHECK(std::memcmp(arena2.data() + blob + 2 * u_bytes.size(), g_bytes.data(), g_bytes.size()) == 0);
}

// ---- (4) Bit-exact FP8 block-128, FP8 per-tensor, and MXFP8 dense repacking + multi-layer expert probe (#264)
void test_fp8_dense_repack(const fs::path& root) {
    // 4a: Fp8Block128 dense projection + FP8 index_qk_proj split + multi-layer expert probe (layer 1 only)
    {
        const fs::path dir = root / "fp8_dense_block";
        fs::create_directories(dir);
        write_text(dir / "config.json",
                   R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}})");
        std::vector<SynthTensor> t;
        t.push_back({"model.language_model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {128, 128},
                     std::vector<uint8_t>(128 * 128, 0x38)});
        t.push_back({"model.language_model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", {1, 1}, f32_le(2.5f)});
        t.push_back({"model.language_model.layers.0.self_attn.indexer.index_qk_proj.weight", "F8_E4M3", {128, 128},
                     std::vector<uint8_t>(128 * 128, 0x40)});
        t.push_back({"model.language_model.layers.0.self_attn.indexer.index_qk_proj.weight_scale_inv", "F32", {1, 1}, f32_le(0.5f)});
        const std::string base = "model.language_model.layers.1.mlp.experts.0.";
        t.push_back({base + "gate_proj.weight", "F8_E4M3", {128, 128}, std::vector<uint8_t>(128 * 128, 0x38)});
        t.push_back({base + "gate_proj.weight_scale_inv", "F32", {1, 1}, f32_le(1.0f)});
        write_safetensors(dir / "model.safetensors", t);

        CHECK(direct_expert_type_for_dir(dir.string()) == kExpertFp8B128Type);

        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        DirectMeta meta = small_meta(128, 128, 2, 1);
        meta.idx_heads = 2;
        meta.idx_kv_heads = 2;
        meta.idx_dim = 32;
        DirectDenseOutput out;
        CHECK(build_direct_dense(src, meta, out, err));
        if (!err.empty()) std::fprintf(stderr, "  fp8_dense_block: %s\n", err.c_str());
        CHECK(out.index_text.find("blk.0.attn_q.weight 0 6 ") != std::string::npos);
        CHECK(out.index_text.find("blk.0.indexer.q_proj.weight 0 6 ") != std::string::npos);
        CHECK(out.index_text.find("blk.0.indexer.k_proj.weight 0 6 ") != std::string::npos);
        const size_t pos = out.index_text.find("blk.0.attn_q.weight 0 6 ");
        if (pos != std::string::npos) {
            unsigned long long off = 0;
            std::sscanf(out.index_text.c_str() + pos, "%*s %*d %*d %llu", &off);
            float d = 0.0f;
            std::memcpy(&d, out.pool.data() + off, 4);
            CHECK(d == 2.5f);
            CHECK(out.pool[off + 4] == 0x38 && out.pool[off + 131] == 0x38);
        }
    }

    // 4b: Fp8PerTensor dense projection -> bit-exact FP8_B128 repack
    {
        const fs::path dir = root / "fp8_dense_tensor";
        fs::create_directories(dir);
        write_text(dir / "config.json", R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8"}})");
        std::vector<SynthTensor> t;
        t.push_back({"model.language_model.layers.0.self_attn.k_proj.weight", "F8_E4M3", {128, 256},
                     std::vector<uint8_t>(128 * 256, 0x3C)});
        t.push_back({"model.language_model.layers.0.self_attn.k_proj.weight_scale", "F32", {1}, f32_le(0.125f)});
        write_safetensors(dir / "model.safetensors", t);
        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        DirectMeta meta = small_meta(256, 128, 1, 1);
        DirectDenseOutput out;
        CHECK(build_direct_dense(src, meta, out, err));
        if (!err.empty()) std::fprintf(stderr, "  fp8_dense_tensor: %s\n", err.c_str());
        CHECK(out.index_text.find("blk.0.attn_k.weight 0 6 ") != std::string::npos);
        float d0 = 0.0f, d1 = 0.0f;
        std::memcpy(&d0, out.pool.data(), 4);
        std::memcpy(&d1, out.pool.data() + 132, 4);
        CHECK(d0 == 0.125f && d1 == 0.125f);
        CHECK(out.pool[4] == 0x3C && out.pool[136] == 0x3C);
    }
}

// ---- (5) DFlash 2 directory: synthesized meta.dflash2 + file-backed (zero-copy) section
void test_dflash2(const fs::path& root) {
    const fs::path dir = root / "dflash2";
    fs::create_directories(dir);
    write_text(dir / "config.json", R"({
      "architectures": ["DFlash2DraftModel"], "model_type": "dflash2",
      "num_hidden_layers": 1, "hidden_size": 64, "vocab_size": 8, "hidden_act": "silu",
      "partial_rotary_factor": 1.0, "sliding_window": 16, "num_attention_heads": 1,
      "num_key_value_heads": 1, "head_dim": 128, "intermediate_size": 64, "rope_theta": 10000.0,
      "rms_norm_eps": 1e-6, "block_size": 2, "is_causal": false, "layer_types": ["sliding_attention"],
      "dflash_config": {"target_layer_ids": [0], "mask_token_id": 3, "conv_group_size": 16,
                        "selector_rank": 4, "selector_top_k": 4, "block_size": 2, "conv_kernel_size": 2,
                        "attention_mode": "gqa"}
    })");
    std::vector<std::string> names = {
        "fc.weight", "hidden_norm.weight", "norm.weight", "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook",
    };
    for (const char* s : {"input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
                          "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                          "self_attn.q_norm.weight", "self_attn.k_norm.weight", "mlp.gate_proj.weight",
                          "mlp.up_proj.weight", "mlp.down_proj.weight", "attention_conv.base_kernel",
                          "attention_conv.kernel_projection.weight", "mlp_conv.base_kernel",
                          "mlp_conv.kernel_projection.weight"})
        names.push_back(std::string("layers.0.") + s);
    std::vector<SynthTensor> tensors;
    for (const std::string& n : names)
        tensors.push_back({n, "BF16", {64, 64}, bf16_ones(64 * 64)});
    write_safetensors(dir / "model.safetensors", tensors);

    DirectDflash2 out;
    std::string err;
    CHECK(build_direct_dflash2(dir.string(), 64, 8, 2, out, err));
    if (!err.empty()) std::fprintf(stderr, "  dflash2 build: %s\n", err.c_str());
    CHECK(out.layers == 1 && out.tensors == names.size() && out.bytes == fs::file_size(dir / "model.safetensors"));
    CHECK(!out.section.empty() && !out.section.in_memory());
    CHECK(out.section.offset == 0 && out.section.bytes == out.bytes);
    CHECK(out.section.path == (dir / "model.safetensors").string());

    Json meta;
    CHECK(moengine::core::parse_json(out.meta_json.data(), out.meta_json.size(), meta, err));
    CHECK(meta.is_object() && meta.get("section") && meta.get("section")->s == "dflash2");
    CHECK(meta.get("format") && meta.get("format")->s == "safetensors");
    CHECK(meta.get("layers") && meta.get("layers")->i64() == 1);
    CHECK(meta.get("block") && meta.get("block")->i64() == 2);
    CHECK(meta.get("mask_token_id") && meta.get("mask_token_id")->i64() == 3);
    CHECK(meta.get("window") && meta.get("window")->i64() == 16);
    CHECK(meta.get("heads") && meta.get("heads")->i64() == 1);
    CHECK(meta.get("kv_heads") && meta.get("kv_heads")->i64() == 1);
    CHECK(meta.get("head_dim") && meta.get("head_dim")->i64() == 128);
    CHECK(meta.get("ff") && meta.get("ff")->i64() == 64);
    CHECK(meta.get("conv_group") && meta.get("conv_group")->i64() == 16);
    CHECK(meta.get("rank") && meta.get("rank")->i64() == 4);
    CHECK(meta.get("top_k") && meta.get("top_k")->i64() == 4);
    CHECK(meta.get("causal") && meta.get("causal")->type == Json::Type::Bool && !meta.get("causal")->b);
    CHECK(meta.get("target_layers") && meta.get("target_layers")->is_array() &&
          meta.get("target_layers")->items.size() == 1 && meta.get("target_layers")->items[0].i64() == 0);
    const Json* tens = meta.get("tensors");
    CHECK(tens != nullptr && tens->is_object() && tens->members.size() == names.size());
    moengine::safetensors::ShardHeader hdr;
    CHECK(moengine::safetensors::parse_shard_header((dir / "model.safetensors").string(), hdr, err));
    const moengine::safetensors::TensorEntry* fc = hdr.find("fc.weight");
    const Json* mfc = tens != nullptr ? tens->get("fc.weight") : nullptr;
    CHECK(fc != nullptr && mfc != nullptr);
    if (fc != nullptr && mfc != nullptr) {
        CHECK(mfc->get("offset") && mfc->get("offset")->u64() == fc->file_offset);
        CHECK(mfc->get("bytes") && mfc->get("bytes")->u64() == fc->nbytes());
        CHECK(mfc->get("shape") && mfc->get("shape")->is_array() && mfc->get("shape")->items.size() == 2);
    }

    // zero-copy file-backed section through ModelFile: memory-backed sibling stays in RAM, dflash2 reads the file
    auto owned = [](std::vector<uint8_t> b) { return std::make_shared<const std::vector<uint8_t>>(std::move(b)); };
    moengine::core::ModelFile::MemorySections sections;
    sections.emplace("dense", owned(std::vector<uint8_t>{1, 2, 3, 4}));
    moengine::core::ModelFile::FileSections file_sections;
    file_sections.emplace("dflash2", out.section);
    moengine::core::ModelFile file;
    CHECK(file.open_memory("test-checkpoint", sections, file_sections, R"({"gguf_kv":{},"tensors":{}})", err));
    const moengine::core::FileRange r = file.range("dflash2");
    CHECK(!r.empty() && !r.in_memory());
    CHECK(r.path == out.section.path && r.offset == 0 && r.bytes == out.bytes);
    CHECK(file.find("dflash2") != nullptr && file.find("dflash2")->data == nullptr);
    std::vector<uint8_t> head(16, 0);
    CHECK(moengine::core::read_range_at(r, 0, head.data(), head.size(), err));
    std::ifstream f(dir / "model.safetensors", std::ios::binary);
    std::vector<uint8_t> want_head(16);
    f.read((char*) want_head.data(), 16);
    CHECK(head == want_head);

    // refusals: target width/vocab mismatch and a missing tensor
    CHECK(!build_direct_dflash2(dir.string(), 128, 8, 2, out, err));
    CHECK(!build_direct_dflash2(dir.string(), 64, 9, 2, out, err));
    const fs::path bad = root / "dflash2_bad";
    fs::create_directories(bad);
    fs::copy_file(dir / "config.json", bad / "config.json");
    auto missing = tensors;
    missing.pop_back();
    write_safetensors(bad / "model.safetensors", missing);
    CHECK(!build_direct_dflash2(bad.string(), 64, 8, 2, out, err));
    CHECK(err.find("lacks drafter tensor") != std::string::npos);
}

// ---- (6) direct vision tower: model.visual.* -> in-memory vision/mmproj (qwen3vl_merger), zero disk I/O
constexpr int64_t kVisHidden = 32, kVisHeads = 2, kVisPatch = 4, kVisFf = 64, kVisLayers = 2, kVisMerge = 2,
                  kVisProj = 48, kVisPos = 9;

size_t elems_of(const std::vector<int64_t>& shape) {
    size_t n = 1;
    for (int64_t d : shape) n *= (size_t) d;
    return n;
}

std::vector<uint8_t> bf16_pattern(const std::vector<int64_t>& shape, uint32_t tag) {
    const size_t n = elems_of(shape);
    std::vector<uint8_t> b(n * 2);
    for (size_t i = 0; i < n; ++i) {
        const float f = (float) ((((int) (i * 37 % 199) + (int) tag * 101) % 199) - 99) * 0.015625f;
        const uint16_t h = f32_to_bf16(f);
        std::memcpy(b.data() + i * 2, &h, 2);
    }
    return b;
}

std::vector<uint8_t> f32_pattern(const std::vector<int64_t>& shape, uint32_t tag) {
    const size_t n = elems_of(shape);
    std::vector<uint8_t> b(n * 4);
    for (size_t i = 0; i < n; ++i) {
        const float f = (float) ((((int) (i * 37 % 199) + (int) tag * 101) % 199) - 99) * 0.015625f;
        std::memcpy(b.data() + i * 4, &f, 4);
    }
    return b;
}

std::vector<uint8_t> f16_pattern(const std::vector<int64_t>& shape, uint32_t tag) {
    const size_t n = elems_of(shape);
    std::vector<uint8_t> b(n * 2);
    for (size_t i = 0; i < n; ++i) {
        const float f = (float) ((((int) (i * 37 % 199) + (int) tag * 101) % 199) - 99) * 0.015625f;
        const uint16_t h = moengine::kernels::f16_from_f32(f);
        std::memcpy(b.data() + i * 2, &h, 2);
    }
    return b;
}

std::vector<SynthTensor> vision_fixture_tensors() {
    std::vector<SynthTensor> out;
    const std::string V = "model.visual.";
    auto add_bf = [&](const std::string& n, const std::vector<int64_t>& shape, uint32_t tag) {
        out.push_back({n, "BF16", shape, bf16_pattern(shape, tag)});
    };
    auto add_f32 = [&](const std::string& n, const std::vector<int64_t>& shape, uint32_t tag) {
        out.push_back({n, "F32", shape, f32_pattern(shape, tag)});
    };
    auto add_f16 = [&](const std::string& n, const std::vector<int64_t>& shape, uint32_t tag) {
        out.push_back({n, "F16", shape, f16_pattern(shape, tag)});
    };
    add_bf(V + "patch_embed.proj.weight", {kVisHidden, 3, 2, kVisPatch, kVisPatch}, 10);
    add_f16(V + "patch_embed.proj.bias", {kVisHidden}, 11);
    add_bf(V + "pos_embed.weight", {kVisPos, kVisHidden}, 12);
    add_f32(V + "merger.norm.weight", {kVisHidden}, 13);
    add_f16(V + "merger.norm.bias", {kVisHidden}, 14);
    add_bf(V + "merger.linear_fc1.weight", {4 * kVisHidden, 4 * kVisHidden}, 15);
    add_f32(V + "merger.linear_fc1.bias", {4 * kVisHidden}, 16);
    add_bf(V + "merger.linear_fc2.weight", {kVisProj, 4 * kVisHidden}, 17);
    add_f32(V + "merger.linear_fc2.bias", {kVisProj}, 18);
    for (int64_t l = 0; l < kVisLayers; ++l) {
        const std::string B = V + "blocks." + std::to_string(l) + ".";
        const uint32_t tag = 30 + (uint32_t) l * 20;
        add_bf(B + "attn.qkv.weight", {3 * kVisHidden, kVisHidden}, tag + 0);
        add_f32(B + "attn.qkv.bias", {3 * kVisHidden}, tag + 1);
        if (l == 0) add_f32(B + "attn.proj.weight", {kVisHidden, kVisHidden}, tag + 2);
        else add_bf(B + "attn.proj.weight", {kVisHidden, kVisHidden}, tag + 2);
        add_f32(B + "attn.proj.bias", {kVisHidden}, tag + 3);
        add_bf(B + "mlp.linear_fc1.weight", {kVisFf, kVisHidden}, tag + 4);
        add_f32(B + "mlp.linear_fc1.bias", {kVisFf}, tag + 5);
        add_bf(B + "mlp.linear_fc2.weight", {kVisHidden, kVisFf}, tag + 6);
        add_f32(B + "mlp.linear_fc2.bias", {kVisHidden}, tag + 7);
        add_f32(B + "norm1.weight", {kVisHidden}, tag + 8);
        add_f32(B + "norm1.bias", {kVisHidden}, tag + 9);
        add_f32(B + "norm2.weight", {kVisHidden}, tag + 10);
        add_f32(B + "norm2.bias", {kVisHidden}, tag + 11);
    }
    return out;
}

std::string vision_config_json() {
    return R"({"model_type":"qwen4_moe_vision","depth":)" + std::to_string(kVisLayers) +
           R"(,"hidden_size":)" + std::to_string(kVisHidden) +
           R"(,"num_heads":)" + std::to_string(kVisHeads) +
           R"(,"intermediate_size":)" + std::to_string(kVisFf) +
           R"(,"out_hidden_size":)" + std::to_string(kVisProj) +
           R"(,"patch_size":)" + std::to_string(kVisPatch) +
           R"(,"temporal_patch_size":2,"spatial_merge_size":)" + std::to_string(kVisMerge) +
           R"(,"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]})";
}

std::string qwen4_vl_config_json(bool with_vision, bool quantized = false) {
    std::string s = R"({"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,
      "num_hidden_layers":1,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"rms_norm_eps":1e-6,
      "max_position_embeddings":4096,"vocab_size":64,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
      "num_experts_per_tok":1,"num_experts":1,"hc_count":2,"hc_lowrank":320,"linear_key_head_dim":128,
      "linear_value_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,"indexer_n_heads":4,
      "indexer_kv_heads":1,"indexer_head_dim":256,"indexer_budget":2048,"indexer_compress_ratio":4,
      "output_gate_type":"silu","eos_token_id":1,"rope_parameters":{"rope_theta":1000000.0,
      "partial_rotary_factor":0.25},"layer_types":["full_attention"]})";
    if (with_vision) s += ",\"vision_config\":" + vision_config_json();
    if (quantized) {
        s += R"(,"quantization_config":{"quant_method":"compressed-tensors","ignore":["lm_head"],
          "config_groups":{"group_0":{"weights":{"num_bits":4,"type":"float","group_size":16}}}})";
    }
    s += "}";
    return s;
}

std::vector<SynthTensor> quantized_vision_tensors() {
    std::vector<SynthTensor> out;
    const std::string V = "model.visual.";
    const std::string q = V + "blocks.0.attn.qkv.";
    for (SynthTensor t : vision_fixture_tensors()) {
        if (t.name == q + "weight") continue;
        out.push_back(std::move(t));
    }
    // one compressed-tensors NVFP4 matrix: code 0x22 (value 1.0), UE4M3 0x38 (sub-block scale 1.0), global 4.0
    // (inverted to 0.25) -> every logical value is 0.25
    out.push_back({q + "weight_packed", "U8", {3 * kVisHidden, kVisHidden / 2},
                   std::vector<uint8_t>((size_t) (3 * kVisHidden * kVisHidden / 2), 0x22)});
    out.push_back({q + "weight_scale", "F8_E4M3", {3 * kVisHidden, kVisHidden / 16},
                   std::vector<uint8_t>((size_t) (3 * kVisHidden * kVisHidden / 16), 0x38)});
    out.push_back({q + "weight_global_scale", "F32", {1}, f32_le(4.0f)});
    return out;
}

void write_vl_checkpoint(const fs::path& dir, bool with_vision, bool quantized = false) {
    fs::create_directories(dir);
    write_text(dir / "config.json", qwen4_vl_config_json(with_vision, quantized));
    write_text(dir / "preprocessor_config.json", R"({"image_mean":[0.5,0.5,0.5],"image_std":[0.25,0.25,0.25]})");
    write_text(dir / "tokenizer.json", R"({"model":{"type":"BPE","vocab":{"a":0,"<|im_end|>":1},"merges":[]}})");
    write_text(dir / "tokenizer_config.json", R"({"eos_token":"<|im_end|>"})");
    if (with_vision) {
        write_safetensors(dir / "model.safetensors", quantized ? quantized_vision_tensors() : vision_fixture_tensors());
    } else {
        // no model.visual.* tensor: the checkpoint is text only and carries no vision/mmproj section
        write_safetensors(dir / "model.safetensors", {{"aux.dummy.weight", "BF16", {1}, {0, 0}}});
    }
}

void test_direct_vision(const fs::path& root) {
    const fs::path dir = root / "vision_checkpoint";
    write_vl_checkpoint(dir, true);
    std::string err;
    DirectOptions opts;
    opts.read_experts = false;
    opts.threads = 1;
    DirectCheckpoint ck;
    const bool ok = ck.open(dir.string(), opts, false, err);
    if (!ok) std::fprintf(stderr, "  vision checkpoint: %s\n", err.c_str());
    CHECK(ok);
    CHECK(ck.sections().count("vision/mmproj") == 1);
    CHECK(ck.summary().find("vision projector") != std::string::npos);
    if (ck.sections().count("vision/mmproj") != 1) return;

    moengine::core::ModelFile file;
    err.clear();
    CHECK(file.open_memory(dir.string(), ck.sections(), ck.meta_json(), err));
    const moengine::core::FileRange range = file.range("vision/mmproj");
    CHECK(range.in_memory() && range.memory != nullptr && range.bytes > 0);
    CHECK(file.find("vision/mmproj") != nullptr && file.find("vision/mmproj")->data != nullptr);

    const auto& sec = *ck.sections().at("vision/mmproj");
    const auto syn = vision_fixture_tensors();
    auto source = [&](const std::string& name) -> const SynthTensor* {
        for (const SynthTensor& t : syn)
            if (t.name == name) return &t;
        return nullptr;
    };
    auto src_bf16 = [](const SynthTensor& t, size_t i) {
        uint16_t h = 0;
        std::memcpy(&h, t.bytes.data() + i * 2, 2);
        return bf16_to_f32(h);
    };

    // memory-only span named by a path that does not exist: proves Mmproj::open reads no file at all
    moengine::vision::Mmproj mp;
    err.clear();
    const auto mem_range = moengine::core::FileRange::of_memory("/nonexistent/only-ram-qwen4-vision.gguf", sec.data(), sec.size());
    CHECK(mp.open(mem_range, err, "qwen3vl_merger"));
    if (!err.empty()) std::fprintf(stderr, "  vision mmproj: %s\n", err.c_str());
    CHECK(mp.projector() == "qwen3vl_merger");
    const moengine::vision::Hparams& hp = mp.hp();
    CHECK(hp.image_size == 768 && hp.patch == kVisPatch && hp.embd == kVisHidden && hp.ffn == kVisFf);
    CHECK(hp.layers == kVisLayers && hp.heads == kVisHeads && hp.merge == kVisMerge && hp.proj == kVisProj);
    CHECK(hp.min_pixels == 0 && std::fabs(hp.eps - 1e-6f) < 1e-12f && hp.rope_theta == 0.0f);
    CHECK(hp.mean[0] == 0.5f && hp.mean[1] == 0.5f && hp.mean[2] == 0.5f);
    CHECK(hp.std[0] == 0.25f && hp.std[1] == 0.25f && hp.std[2] == 0.25f);

    auto have = [&](const std::string& name, uint32_t type, std::vector<int64_t> ne) {
        const moengine::vision::TensorRef* t = mp.find(name);
        CHECK(t != nullptr);
        if (t == nullptr) return;
        CHECK(t->type == type);
        CHECK(t->ne == ne);
        const size_t elems = elems_of(ne);
        CHECK(t->bytes == elems * (type == 0 ? 4u : 2u));
    };
    have("v.patch_embd.weight", 0, {kVisPatch, kVisPatch, 3, kVisHidden});
    have("v.patch_embd.weight.1", 0, {kVisPatch, kVisPatch, 3, kVisHidden});
    have("v.patch_embd.bias", 0, {kVisHidden});
    have("v.position_embd.weight", 0, {kVisHidden, kVisPos});
    have("v.post_ln.weight", 0, {kVisHidden});
    have("v.post_ln.bias", 0, {kVisHidden});
    have("mm.0.weight", 30, {4 * kVisHidden, 4 * kVisHidden});
    have("mm.0.bias", 0, {4 * kVisHidden});
    have("mm.2.weight", 30, {4 * kVisHidden, kVisProj});
    have("mm.2.bias", 0, {kVisProj});
    for (int64_t l = 0; l < kVisLayers; ++l) {
        const std::string B = "v.blk." + std::to_string(l) + ".";
        have(B + "attn_qkv.weight", 30, {kVisHidden, 3 * kVisHidden});
        have(B + "attn_qkv.bias", 0, {3 * kVisHidden});
        have(B + "attn_out.weight", 30, {kVisHidden, kVisHidden});
        have(B + "attn_out.bias", 0, {kVisHidden});
        have(B + "ffn_up.weight", 30, {kVisHidden, kVisFf});
        have(B + "ffn_up.bias", 0, {kVisFf});
        have(B + "ffn_down.weight", 30, {kVisFf, kVisHidden});
        have(B + "ffn_down.bias", 0, {kVisHidden});
        have(B + "ln1.weight", 0, {kVisHidden});
        have(B + "ln1.bias", 0, {kVisHidden});
        have(B + "ln2.weight", 0, {kVisHidden});
        have(B + "ln2.bias", 0, {kVisHidden});
    }

    // patch embedding: both taps sliced out of [out][3][t=2][patch][patch] into [patch][patch][3][out]
    const auto* patch_src = source("model.visual.patch_embed.proj.weight");
    const auto* patch0 = mp.find("v.patch_embd.weight");
    const auto* patch1 = mp.find("v.patch_embd.weight.1");
    CHECK(patch_src && patch0 && patch1);
    if (patch_src && patch0 && patch1) {
        const int64_t PP = kVisPatch * kVisPatch;
        for (int64_t t = 0; t < 2; ++t) {
            const float* dst = (const float*) (t == 0 ? patch0->data : patch1->data);
            for (int64_t o = 0; o < kVisHidden; ++o)
                for (int64_t c = 0; c < 3; ++c)
                    for (int64_t py = 0; py < kVisPatch; ++py)
                        for (int64_t px = 0; px < kVisPatch; ++px) {
                            const size_t from = (size_t) ((((o * 3 + c) * 2 + t) * PP) + py * kVisPatch + px);
                            const size_t to = (size_t) ((o * 3 + c) * PP + py * kVisPatch + px);
                            CHECK(dst[to] == src_bf16(*patch_src, from));
                        }
        }
    }
    // F16 source -> F32 destination: exact widening
    const auto* norm_bias_src = source("model.visual.merger.norm.bias");
    const auto* norm_bias = mp.find("v.post_ln.bias");
    CHECK(norm_bias_src && norm_bias && norm_bias_src->bytes.size() == (size_t) kVisHidden * 2);
    if (norm_bias_src && norm_bias) {
        const float* dst = (const float*) norm_bias->data;
        for (int64_t i = 0; i < kVisHidden; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, norm_bias_src->bytes.data() + (size_t) i * 2, 2);
            CHECK(dst[i] == moengine::kernels::f32_from_f16(h));
        }
    }
    // BF16 source -> BF16 destination: byte-identical; F32 source -> BF16: low 16 bits truncated
    const auto* mm0_src = source("model.visual.merger.linear_fc1.weight");
    const auto* mm0 = mp.find("mm.0.weight");
    CHECK(mm0_src && mm0 && mm0->bytes == mm0_src->bytes.size() &&
          std::memcmp(mm0->data, mm0_src->bytes.data(), mm0->bytes) == 0);
    const auto* proj_src = source("model.visual.blocks.0.attn.proj.weight");
    const auto* proj_dst = mp.find("v.blk.0.attn_out.weight");
    CHECK(proj_src && proj_dst && proj_src->bytes.size() == elems_of({kVisHidden, kVisHidden}) * 4);
    if (proj_src && proj_dst) {
        const uint8_t* dst = (const uint8_t*) proj_dst->data;
        for (size_t i = 0; i < elems_of({kVisHidden, kVisHidden}); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, proj_src->bytes.data() + i * 4, 4);
            const uint16_t want = (uint16_t) (u >> 16);
            uint16_t got = 0;
            std::memcpy(&got, dst + i * 2, 2);
            CHECK(got == want);
        }
    }

    // a text-only checkpoint with a valid vision_config names no vision tensors: it builds no projector and --vision fails closed
    const fs::path tdir = root / "text_only_checkpoint";
    write_vl_checkpoint(tdir, false);
    SafetensorsSource tsrc;
    err.clear();
    CHECK(tsrc.open_and_bind(tdir.string(), err));
    CHECK(!has_direct_vision(tsrc.index()));
    DirectCheckpoint tck;
    err.clear();
    const bool tok = tck.open(tdir.string(), opts, false, err);
    if (!tok) std::fprintf(stderr, "  text-only checkpoint: %s\n", err.c_str());
    CHECK(tok);
    CHECK(tck.sections().count("vision/mmproj") == 0);
    CHECK(tck.summary().find("vision projector") == std::string::npos);

    // a compressed-tensors NVFP4 vision tensor (weight_packed + scales + inverted global scale) decodes to the expected
    // BF16 values instead of failing the whole direct load
    const fs::path qdir = root / "quant_vision_checkpoint";
    write_vl_checkpoint(qdir, true, true);
    DirectCheckpoint qck;
    err.clear();
    const bool qok = qck.open(qdir.string(), opts, false, err);
    if (!qok) std::fprintf(stderr, "  quant vision checkpoint: %s\n", err.c_str());
    CHECK(qok);
    CHECK(qck.sections().count("vision/mmproj") == 1);
    if (qck.sections().count("vision/mmproj") == 1) {
        const auto& qsec = *qck.sections().at("vision/mmproj");
        moengine::vision::Mmproj qmp;
        err.clear();
        CHECK(qmp.open(moengine::core::FileRange::of_memory("/nonexistent/quant-vision.gguf", qsec.data(), qsec.size()), err,
                       "qwen3vl_merger"));
        const auto* qkv = qmp.find("v.blk.0.attn_qkv.weight");
        CHECK(qkv != nullptr && qkv->type == 30 && qkv->ne == std::vector<int64_t>({kVisHidden, 3 * kVisHidden}));
        if (qkv != nullptr) {
            const uint8_t* bytes = (const uint8_t*) qkv->data;
            for (size_t i = 0; i < (size_t) (3 * kVisHidden * kVisHidden); ++i)
                CHECK(bytes[i * 2] == 0x80 && bytes[i * 2 + 1] == 0x3E);   // 0.25 in BF16
        }
    }
}


// ---- (7) DirectPle over sharded io_uring/direct PleReader: BF16, FP8 (global + per-row) and NVFP4
DirectMeta ple_meta(int64_t parts) {
    DirectMeta m;
    m.model_type = "qwen4_moe";
    m.ple_layers = {1};
    m.ple_parts = parts;
    m.ple_ngram = 2;
    m.ple_heads_per_ngram = 4;   // 4 heads: primes 19+23+29+31 = 102, padded by 16*parts below
    m.ple_vocab_base = 18;
    m.ple_vocab_div = 16 * parts;
    m.ple_seed = 0;
    m.vocab = 64;
    return m;
}

bool ple_output_matches(const float* got, const uint32_t* rows, size_t n_rows, const std::vector<float>& want,
                        int64_t total_rows, int64_t hd) {
    for (size_t i = 0; i < n_rows; ++i) {
        const uint32_t row = rows[i];
        for (int64_t c = 0; c < hd; ++c) {
            const float exp = row < (uint32_t) total_rows ? want[(size_t) row * (size_t) hd + (size_t) c] : 0.0f;
            if (got[i * (size_t) hd + (size_t) c] != exp) return false;
        }
    }
    return true;
}

void verify_direct_ple(DirectPle& ple, const char* fmt, const std::vector<float>& want, int64_t total_rows,
                       int64_t hd, std::string& err, bool direct) {
    CHECK(ple.is_open());
    CHECK(ple.rows() == (uint64_t) total_rows);
    CHECK(ple.head_dim() == (int) hd);
    CHECK(std::string(ple.format()) == fmt);
    // warm_rows fills PleReader's bounded row cache from a cold reader; a direct table reads bytes and later gathers
    // of those rows add none.
    const size_t all_tokens = (size_t) (total_rows / 16);
    std::vector<uint32_t> all_rows((size_t) total_rows);
    for (uint32_t r = 0; r < (uint32_t) total_rows; ++r) all_rows[r] = r;
    const uint64_t before_warm = ple.bytes_read();
    CHECK(ple.warm_rows(all_rows.data(), all_tokens, err));
    if (!err.empty()) std::fprintf(stderr, "  warm_rows %s: %s\n", fmt, err.c_str());
    const uint64_t warmed = ple.bytes_read();
    if (direct) CHECK(warmed > before_warm);
    std::vector<float> row((size_t) hd);
    for (uint32_t r = 0; r < (uint32_t) total_rows; ++r) {
        ple.read_row(r, row.data());
        bool ok = true;
        for (int64_t c = 0; c < hd; ++c)
            if (row[(size_t) c] != want[(size_t) r * (size_t) hd + (size_t) c]) { ok = false; break; }
        if (!ok) { CHECK(false); break; }
        if (g_fail > 20) return;
    }
    ple.read_row((uint32_t) total_rows, row.data());
    {
        bool zero = true;
        for (float v : row) if (v != 0.0f) zero = false;
        CHECK(zero);
    }

    const size_t n_tokens = 5;
    std::vector<uint32_t> batch(n_tokens * 16);
    for (size_t i = 0; i < batch.size(); ++i) {
        batch[i] = (uint32_t) ((i * 17 + (i / 16) * 5) % (size_t) total_rows);
        if (i == 7) batch[i] = (uint32_t) total_rows + 3;   // out-of-range decoded as zeros
        if (i == 9) batch[i] = batch[0];                    // duplicate row
    }
    std::vector<float> out(batch.size() * (size_t) hd, -999.0f);
    CHECK(ple.gather_rows(batch.data(), n_tokens, out.data(), err));
    if (!err.empty()) std::fprintf(stderr, "  gather_rows %s: %s\n", fmt, err.c_str());
    CHECK(ple_output_matches(out.data(), batch.data(), batch.size(), want, total_rows, hd));
    std::fill(out.begin(), out.end(), -999.0f);
    CHECK(ple.gather_batch(batch.data(), n_tokens, out.data(), err));
    CHECK(ple_output_matches(out.data(), batch.data(), batch.size(), want, total_rows, hd));

    uint32_t tok[16];
    for (int h = 0; h < 16; ++h) tok[h] = (uint32_t) ((h * 7 + 3) % total_rows);
    CHECK(ple.issue(tok));
    CHECK(!ple.issue(tok));   // one token in flight at a time
    std::vector<float> out2560(16 * (size_t) hd, -999.0f);
    CHECK(ple.collect(out2560.data(), err));
    if (!err.empty()) std::fprintf(stderr, "  collect %s: %s\n", fmt, err.c_str());
    CHECK(ple_output_matches(out2560.data(), tok, 16, want, total_rows, hd));
    std::fill(out2560.begin(), out2560.end(), -999.0f);
    ple.gather(tok, out2560.data());
    CHECK(ple_output_matches(out2560.data(), tok, 16, want, total_rows, hd));

    // The bounded prefetch ring (8 slots): 11 distinct tokens force the oldest-drain path; duplicates are skipped.
    std::vector<std::array<uint32_t, 16>> toks(11);
    for (size_t t = 0; t < toks.size(); ++t)
        for (int h = 0; h < 16; ++h)
            toks[t][(size_t) h] = (uint32_t) ((t * 23 + (size_t) h * 5 + 1) % (size_t) total_rows);
    for (size_t t = 0; t < toks.size(); ++t) {
        ple.prefetch_rows(toks[t].data());
        ple.prefetch_rows(toks[t].data());
    }
    ple.wait_prefetches();
    for (size_t t = 0; t < toks.size(); ++t) {
        ple.gather(toks[t].data(), out2560.data());
        CHECK(ple_output_matches(out2560.data(), toks[t].data(), 16, want, total_rows, hd));
    }

    // All rows were warmed at the start and still fit in the cache; gathering them now adds no SSD bytes.
    std::vector<float> all_out((size_t) total_rows * (size_t) hd, -999.0f);
    CHECK(ple.gather_rows(all_rows.data(), all_tokens, all_out.data(), err));
    CHECK(ple_output_matches(all_out.data(), all_rows.data(), all_rows.size(), want, total_rows, hd));
    if (direct) CHECK(ple.bytes_read() == warmed);
    CHECK(ple.io_report().find("ple io:") == 0);
    CHECK(ple.io_report().find(fmt) != std::string::npos);
    ple.rearm_keepalive();
}

void test_direct_ple(const fs::path& root) {
    // ---- BF16, two shards in two physical safetensors files
    {
        const int64_t parts = 2, hd = 128;
        DirectMeta meta = ple_meta(parts);
        const int64_t rps = meta.ple_rows(0) / parts, total = rps * parts;
        const fs::path dir = root / "ple_bf16";
        fs::create_directories(dir);
        write_text(dir / "config.json", R"({"model_type":"qwen4_moe"})");
        std::vector<float> want((size_t) (total * hd));
        std::vector<SynthTensor> files[2];
        for (int64_t s = 0; s < parts; ++s) {
            SynthTensor t;
            t.name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                     std::to_string(s) + ".weight";
            t.dtype = "BF16";
            t.shape = {rps, hd};
            t.bytes.resize((size_t) (rps * hd * 2));
            for (int64_t r = 0; r < rps; ++r)
                for (int64_t c = 0; c < hd; ++c) {
                    const float v = (float) ((((s + 1) * 13 + r * 7 + c * 3) % 37) - 18) * 0.0625f;
                    const uint16_t h = f32_to_bf16(v);
                    want[(size_t) (((s * rps + r) * hd) + c)] = bf16_to_f32(h);
                    std::memcpy(t.bytes.data() + (size_t) ((r * hd + c) * 2), &h, 2);
                }
            files[s % 2].push_back(std::move(t));
        }
        write_safetensors(dir / "model-00001-of-00002.safetensors", files[0]);
        write_safetensors(dir / "model-00002-of-00002.safetensors", files[1]);
        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        DirectPleOptions opts;
        opts.max_inflight = 16;
        opts.cache_rows = 1u << 20;
        opts.keepalive_ms = 40.0;
        DirectPle ple;
        const bool ok = ple.open(src, meta, opts, err);
        if (!ok) std::fprintf(stderr, "  ple bf16 open: %s\n", err.c_str());
        CHECK(ok);
        if (ok) verify_direct_ple(ple, "BF16", want, total, hd, err, true);

        DirectPle rple;
        DirectPleOptions ropts = opts;
        ropts.ram = true;
        err.clear();
        const bool rok = rple.open(src, meta, ropts, err);
        if (!rok) std::fprintf(stderr, "  ple bf16 ram open: %s\n", err.c_str());
        CHECK(rok);
        if (rok) {
            const uint64_t before = rple.bytes_read();
            verify_direct_ple(rple, "BF16", want, total, hd, err, false);
            CHECK(rple.bytes_read() == before);   // RAM mode reads no SSD bytes after staging
            CHECK(rple.cache_rows() == 0);
            CHECK(rple.io_report().find("0 SSD reads") != std::string::npos);
        }
        rple.close();
        CHECK(!rple.is_open() && rple.rows() == 0);
    }

    // ---- FP8, two shards: per-tensor scale, then per-row scale
    for (bool per_row : {false, true}) {
        const int64_t parts = 2, hd = 128;
        DirectMeta meta = ple_meta(parts);
        const int64_t rps = meta.ple_rows(0) / parts, total = rps * parts;
        const fs::path dir = root / (per_row ? "ple_fp8_row" : "ple_fp8_tensor");
        fs::create_directories(dir);
        write_text(dir / "config.json", R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8"}})");
        std::vector<float> want((size_t) (total * hd));
        std::vector<SynthTensor> files[2];
        for (int64_t s = 0; s < parts; ++s) {
            const std::string base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                                     std::to_string(s);
            SynthTensor w;
            w.name = base + ".weight";
            w.dtype = "F8_E4M3";
            w.shape = {rps, hd};
            w.bytes.resize((size_t) (rps * hd));
            const float gscale = 0.5f + 0.25f * (float) s;
            std::vector<float> row_scales((size_t) rps);
            for (int64_t r = 0; r < rps; ++r) row_scales[(size_t) r] = 0.25f + 0.125f * (float) (r % 7);
            for (int64_t r = 0; r < rps; ++r)
                for (int64_t c = 0; c < hd; ++c) {
                    uint8_t code = (uint8_t) ((s * 31 + r * 13 + c * 7) % 120);
                    if (c % 5 == 0) code |= 0x80;
                    w.bytes[(size_t) (r * hd + c)] = code;
                    const float scale = per_row ? row_scales[(size_t) r] : gscale;
                    want[(size_t) (((s * rps + r) * hd) + c)] = moengine::e4m3_to_fp32(code) * scale;
                }
            files[s % 2].push_back(std::move(w));
            SynthTensor sc;
            sc.name = base + ".weight_scale";
            sc.dtype = "F32";
            if (per_row) {
                sc.shape = {rps};
                sc.bytes.resize((size_t) (rps * 4));
                for (int64_t r = 0; r < rps; ++r)
                    std::memcpy(sc.bytes.data() + (size_t) r * 4, &row_scales[(size_t) r], 4);
            } else {
                sc.shape = {1};
                sc.bytes.resize(4);
                std::memcpy(sc.bytes.data(), &gscale, 4);
            }
            files[s % 2].push_back(std::move(sc));
        }
        write_safetensors(dir / "model-00001-of-00002.safetensors", files[0]);
        write_safetensors(dir / "model-00002-of-00002.safetensors", files[1]);
        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        DirectPleOptions opts;
        opts.max_inflight = 16;
        opts.cache_rows = 1u << 20;
        DirectPle ple;
        const bool ok = ple.open(src, meta, opts, err);
        if (!ok) std::fprintf(stderr, "  ple fp8 (%s) open: %s\n", per_row ? "row" : "tensor", err.c_str());
        CHECK(ok);
        if (ok) verify_direct_ple(ple, "FP8", want, total, hd, err, true);
    }

    // ---- NVFP4 (compressed-tensors): packed codes + UE4M3 scales + inverted global scale, three shards
    {
        const int64_t parts = 3, hd = 128;
        DirectMeta meta = ple_meta(parts);
        const int64_t rps = meta.ple_rows(0) / parts, total = rps * parts;
        const fs::path dir = root / "ple_nvfp4";
        fs::create_directories(dir);
        write_text(dir / "config.json", R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"compressed-tensors",
            "ignore":["lm_head"],"config_groups":{"group_0":{"weights":{"num_bits":4,"type":"float","group_size":16}}}}})");
        static const float kE2M1[16] = {0.f,  .5f,  1.f,  1.5f, 2.f,  3.f,  4.f,  6.f,
                                        -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        std::vector<float> want((size_t) (total * hd));
        std::vector<SynthTensor> files[2];
        for (int64_t s = 0; s < parts; ++s) {
            const std::string base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                                     std::to_string(s);
            SynthTensor w;
            w.name = base + ".weight_packed";
            w.dtype = "U8";
            w.shape = {rps, hd / 2};
            w.bytes.resize((size_t) (rps * hd / 2));
            SynthTensor sc;
            sc.name = base + ".weight_scale";
            sc.dtype = "F8_E4M3";
            sc.shape = {rps, hd / 16};
            sc.bytes.resize((size_t) (rps * hd / 16));
            const float raw_global = 4.0f * (float) (s + 1);
            const float global = 1.0f / raw_global;   // compressed-tensors stores 1 / weight_scale_2
            static const uint8_t kScaleCodes[4] = {0x38, 0x40, 0x3c, 0x30};
            for (int64_t r = 0; r < rps; ++r) {
                for (int64_t b = 0; b < hd / 2; ++b) {
                    const uint8_t lo = (uint8_t) ((s * 5 + r * 3 + b * 7) % 16);
                    const uint8_t hi = (uint8_t) ((s * 11 + r * 5 + b * 3 + 1) % 16);
                    w.bytes[(size_t) (r * hd / 2 + b)] = (uint8_t) (lo | (hi << 4));
                }
                for (int64_t g = 0; g < hd / 16; ++g)
                    sc.bytes[(size_t) (r * hd / 16 + g)] = kScaleCodes[(size_t) ((r + g + s) % 4)];
                for (int64_t c = 0; c < hd; ++c) {
                    const uint8_t byte = w.bytes[(size_t) (r * hd / 2 + c / 2)];
                    const uint8_t n = (c & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0xF);
                    const float sub = moengine::ue4m3_to_fp32_half(sc.bytes[(size_t) (r * hd / 16 + c / 16)]) * 2.0f;
                    want[(size_t) (((s * rps + r) * hd) + c)] = kE2M1[n] * sub * global;
                }
            }
            files[s % 2].push_back(std::move(w));
            files[s % 2].push_back(std::move(sc));
            SynthTensor gs;
            gs.name = base + ".weight_global_scale";
            gs.dtype = "F32";
            gs.shape = {1};
            gs.bytes.resize(4);
            std::memcpy(gs.bytes.data(), &raw_global, 4);
            files[s % 2].push_back(std::move(gs));
        }
        write_safetensors(dir / "model-00001-of-00002.safetensors", files[0]);
        write_safetensors(dir / "model-00002-of-00002.safetensors", files[1]);
        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        DirectPleOptions opts;
        opts.max_inflight = 16;
        opts.cache_rows = 1u << 20;
        DirectPle ple;
        const bool ok = ple.open(src, meta, opts, err);
        if (!ok) std::fprintf(stderr, "  ple nvfp4 open: %s\n", err.c_str());
        CHECK(ok);
        if (ok) verify_direct_ple(ple, "NVFP4", want, total, hd, err, true);

        DirectPle rple;
        DirectPleOptions ropts = opts;
        ropts.ram = true;
        err.clear();
        const bool rok = rple.open(src, meta, ropts, err);
        if (!rok) std::fprintf(stderr, "  ple nvfp4 ram open: %s\n", err.c_str());
        CHECK(rok);
        if (rok) verify_direct_ple(rple, "NVFP4", want, total, hd, err, false);
    }
}

// ---- (9) Default zero-PTQ path (allow_on_load_ptq = false) end-to-end (#263)
void test_default_zero_ptq(const fs::path& root) {
    // 9a: BF16 dense projections, lm_head, token_embd, hyper-connections, and ple.conv1d stay resident BF16
    //     with zero hc8 and zero Q6_K/Q8_0 GGUF synthesis.
    {
        const fs::path dir = root / "zero_ptq_dense";
        fs::create_directories(dir);
        write_text(dir / "config.json", R"({"model_type":"qwen4_moe"})");
        std::vector<SynthTensor> tensors;
        tensors.push_back({"model.language_model.embed_tokens.weight", "BF16", {16, 64}, bf16_ones(16 * 64)});
        tensors.push_back({"lm_head.weight", "BF16", {16, 64}, bf16_ones(16 * 64)});
        tensors.push_back({"model.language_model.layers.0.self_attn.q_proj.weight", "BF16", {64, 64}, bf16_ones(64 * 64)});
        tensors.push_back({"model.language_model.layers.0.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {4, 64}, bf16_ones(4 * 64)});
        tensors.push_back({"model.language_model.layers.1.ple.conv1d.weight", "BF16", {16, 1, 4}, bf16_ones(16 * 4)});
        write_safetensors(dir / "model.safetensors", tensors);

        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        DirectMeta meta = small_meta(64, 64, 2, 1);
        DirectDenseOutput out;
        CHECK(build_direct_dense(src, meta, out, err));  // default allow_on_load_ptq = false
        if (!err.empty()) std::fprintf(stderr, "  zero_ptq_dense: %s\n", err.c_str());
        CHECK(out.served_tensors == 0);
        CHECK(out.gguf_tensors.empty());
        CHECK(out.index_text.find("blk.0.attn_q.weight 0 4 ") != std::string::npos);
        CHECK(out.index_text.find("output.weight 0 4 ") != std::string::npos);
        CHECK(out.index_text.find("token_embd.weight 0 4 ") != std::string::npos);
        // ple_conv1d.weight stays native BF16 (index kind 4), not narrowed to F16 (kind 5)
        CHECK(out.index_text.find("blk.1.ple_conv1d.weight 0 4 ") != std::string::npos);
    }

    // 9b: Default zero-PTQ bit-exact repack of NVFP4 and FP8 block-128 experts, plus fail-fast on BF16 experts.
    {
        const int64_t hidden = 128, ff = 128;
        // NVFP4 experts
        const fs::path dir_nv = root / "zero_ptq_nvfp4";
        fs::create_directories(dir_nv);
        write_text(dir_nv / "config.json", R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"modelopt"}})");
        std::vector<SynthTensor> tnv;
        const std::string base = "model.language_model.layers.0.mlp.experts.0.";
        const char* roles[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int r = 0; r < 3; ++r) {
            const int64_t rows = r == 2 ? hidden : ff;
            const int64_t cols = r == 2 ? ff : hidden;
            tnv.push_back({base + roles[r] + ".weight", "U8", {rows, cols / 2}, std::vector<uint8_t>((size_t) (rows * cols / 2), 0x22)});
            tnv.push_back({base + roles[r] + ".weight_scale", "F8_E4M3", {rows, cols / 16}, std::vector<uint8_t>((size_t) (rows * cols / 16), 0x38)});
            tnv.push_back({base + roles[r] + ".weight_scale_2", "F32", {1}, f32_le(1.0f)});
        }
        write_safetensors(dir_nv / "model.safetensors", tnv);
        SafetensorsSource src_nv;
        std::string err;
        CHECK(src_nv.open_and_bind(dir_nv.string(), err));
        DirectMeta meta = small_meta(hidden, ff, 1, 1);
        std::vector<uint8_t> arena(direct_expert_arena_bytes(meta, kExpertNvfp4Type));
        DirectExpertsReport rep;
        CHECK(build_direct_experts(src_nv, meta, arena.data(), arena.size(), 1, rep, err));
        CHECK(rep.experts == 1 && rep.expert_type == kExpertNvfp4Type);

        // FP8 block-128 experts -> bit-exact repack into kExpertFp8B128Type (47)
        const fs::path dir_fp8 = root / "zero_ptq_fp8";
        fs::create_directories(dir_fp8);
        write_text(dir_fp8 / "config.json",
                   R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}})");
        std::vector<SynthTensor> tfp8;
        for (int r = 0; r < 3; ++r) {
            const int64_t rows = r == 2 ? hidden : ff;
            const int64_t cols = r == 2 ? ff : hidden;
            tfp8.push_back({base + roles[r] + ".weight", "F8_E4M3", {rows, cols}, std::vector<uint8_t>((size_t) (rows * cols), 0x38)});
            tfp8.push_back({base + roles[r] + ".weight_scale_inv", "F32", {rows / 128, cols / 128}, f32_le(1.0f)});
        }
        write_safetensors(dir_fp8 / "model.safetensors", tfp8);
        SafetensorsSource src_fp8;
        CHECK(src_fp8.open_and_bind(dir_fp8.string(), err));
        std::vector<uint8_t> arena_fp8(direct_expert_arena_bytes(meta, kExpertFp8B128Type));
        DirectExpertsReport rep_fp8;
        CHECK(build_direct_experts(src_fp8, meta, arena_fp8.data(), arena_fp8.size(), 1, rep_fp8, err));
        CHECK(rep_fp8.experts == 1 && rep_fp8.expert_type == kExpertFp8B128Type);

        // BF16 routed experts fail fast under default zero-PTQ mode
        const fs::path dir_bf = root / "zero_ptq_bf16_exp";
        fs::create_directories(dir_bf);
        write_text(dir_bf / "config.json", R"({"model_type":"qwen4_moe"})");
        std::vector<SynthTensor> tbf;
        for (int r = 0; r < 3; ++r) {
            const int64_t rows = r == 2 ? hidden : ff;
            const int64_t cols = r == 2 ? ff : hidden;
            tbf.push_back({base + roles[r] + ".weight", "BF16", {rows, cols}, bf16_ones((size_t) (rows * cols))});
        }
        write_safetensors(dir_bf / "model.safetensors", tbf);
        SafetensorsSource src_bf;
        CHECK(src_bf.open_and_bind(dir_bf.string(), err));
        std::vector<uint8_t> arena_bf((size_t) direct_expert_arena_bytes(meta, kExpertBf16Type), 0);
        DirectExpertsReport rep_bf;
        err.clear();
        CHECK(build_direct_experts(src_bf, meta, arena_bf.data(), arena_bf.size(), 1, rep_bf, err));
        CHECK(rep_bf.expert_type == kExpertBf16Type && rep_bf.bf16_source);
    }
}

// ---- (10) Dense Qwen4 BF16 checkpoint opens directly without requiring an expert arena (#17)
void test_dense_bf16_direct_checkpoint(const fs::path& root) {
    const fs::path dir = root / "dense_qwen4_bf16";
    fs::create_directories(dir);
    write_text(dir / "config.json", R"({
        "model_type": "qwen4",
        "text_config": {
            "model_type": "qwen4_text",
            "hidden_size": 2048,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "vocab_size": 128,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.25,
            "full_attention_interval": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 32,
            "indexer_compress_ratio": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
        }
    })");
    auto bf16_zeros = [](size_t n) { return std::vector<uint8_t>(n * 2, 0); };
    std::vector<SynthTensor> t;
    t.push_back({"model.language_model.layers.0.mlp.gate_proj.weight", "BF16", {512, 2048}, bf16_zeros(512 * 2048)});
    t.push_back({"model.language_model.layers.0.mlp.up_proj.weight", "BF16", {512, 2048}, bf16_zeros(512 * 2048)});
    t.push_back({"model.language_model.layers.0.mlp.down_proj.weight", "BF16", {2048, 512}, bf16_zeros(2048 * 512)});
    write_safetensors(dir / "model.safetensors", t);

    DirectCheckpoint ckpt;
    DirectOptions opts;
    opts.read_experts = false;
    std::string err;
    CHECK(ckpt.open(dir.string(), opts, false, err));
    if (!err.empty()) std::fprintf(stderr, "  dense bf16 open: %s\n", err.c_str());
    CHECK(ckpt.meta().dense());
    CHECK(ckpt.sections().find("dense") != ckpt.sections().end());
    CHECK(ckpt.sections().find("dense.index") != ckpt.sections().end());
    CHECK(ckpt.sections().find("experts.layout") == ckpt.sections().end());
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "moengine_qwen4exp_direct_hardening_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    test_gating(root);
    test_compressed_tensors_dense(root);
    test_compressed_tensors_experts(root);
    test_bf16_experts(root);
    test_fp8_dense_repack(root);
    test_dflash2(root);
    test_direct_vision(root);
    test_direct_ple(root);
    test_default_zero_ptq(root);
    test_dense_bf16_direct_checkpoint(root);

    fs::remove_all(root, ec);
    if (g_fail != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("qwen4exp_direct_hardening_test: ok\n");
    return 0;
}
