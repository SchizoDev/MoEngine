// tests/spec/dflash2_core_test.cpp - CPU tests for generalized shared DFlash 2 config, validation,
// conv_kernel > 2, per-layer sliding/full attention, no_rope_layers, final target block, and tagged weight formats.
#include "moengine/spec/dflash2_checks.hpp"
#include "moengine/spec/dflash2_config.hpp"
#include "moengine/spec/direct_dflash2.hpp"

#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace moengine::spec;
using moengine::core::Json;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

void write_text(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f.write(text.data(), (std::streamsize) text.size());
}

struct SynthTensor {
    std::string name;
    std::vector<int64_t> shape;
    uint64_t nbytes;
};

void write_minimal_bf16_safetensors(const fs::path& path, const std::vector<SynthTensor>& ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i > 0) hdr += ",";
        hdr += "\"" + ts[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t j = 0; j < ts[i].shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(ts[i].shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].nbytes) + "]}";
        off += ts[i].nbytes;
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    std::ofstream f(path, std::ios::binary);
    f.write((const char*) &hlen, 8);
    f.write(hdr.data(), (std::streamsize) hdr.size());
    std::vector<uint8_t> zeros((size_t) off, 0);
    if (!zeros.empty()) f.write((const char*) zeros.data(), (std::streamsize) zeros.size());
}

}  // namespace

int main() {
    // 1. Tagged weight storage format parsing & defaults (never silently quantizes).
    check(dflash2_weight_format_of("") == Dflash2WeightFormat::Bf16, "empty weight format defaults to Bf16");
    check(dflash2_weight_format_of("bf16") == Dflash2WeightFormat::Bf16, "bf16 selects Bf16");
    check(dflash2_weight_format_of("nvfp4") == Dflash2WeightFormat::W4A16Nvfp4, "nvfp4 selects W4A16Nvfp4");
    check(dflash2_weight_format_of("w4a16_nvfp4") == Dflash2WeightFormat::W4A16Nvfp4, "w4a16_nvfp4 selects W4A16Nvfp4");
    check(std::string(dflash2_weight_format_name(Dflash2WeightFormat::Bf16)) == "bf16", "Bf16 tag name");
    check(std::string(dflash2_weight_format_name(Dflash2WeightFormat::W4A16Nvfp4)) == "w4a16_nvfp4", "W4A16Nvfp4 tag name");

    // 2. Generalized conv_kernel = 4 with conv_group = 16 (exact NemoChonk-Nano-95B-A7B-DFlash2 geometry).
    // N=3072, layers=5, heads=24, kv=8, hd=128, ff=12288, conv_group=16, targets=5, rank=256, window=4096, conv_kernel=4.
    // Section bytes of NemoChonk-Nano-95B-A7B-DFlash2 model.safetensors = 1,843,449,008 bytes.
    check(dflash2_shapes_bounded(3072, 24, 8, 128, 12288, 16, 5, 256, 4096, 4),
          "NemoChonk DFlash2 (conv_kernel=4, conv_group=16) is within shape bounds");
    check(dflash2_shapes_fit(3072, 5, 24, 8, 128, 12288, 16, 5, 1843449008ull, 4),
          "NemoChonk DFlash2 projections fit in 1.843 GB section");
    check(!dflash2_shapes_bounded(3072, 24, 8, 128, 12288, 16, 5, 256, 4096, 0),
          "conv_kernel=0 is rejected");
    check(!dflash2_shapes_bounded(3072, 24, 8, 128, 12288, 16, 5, 256, 4096, kDflash2MaxConvKernel + 1),
          "conv_kernel past kDflash2MaxConvKernel is rejected");

    // 3. End-to-end synthetic NemoChonk-style DFlash2 directory (5 layers, 4 sliding + 1 full, no_rope_layers=[4],
    //    conv_kernel=4, conv_group=16, target_layer_ids=[0, 10, 19, 29, 39] on 40-layer target, tap_mode=block_readout).
    const fs::path root = fs::temp_directory_path() / "moengine_spec_dflash2_core_test";
    fs::remove_all(root);
    fs::create_directories(root);
    write_text(root / "config.json", R"({
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "num_hidden_layers": 5,
      "hidden_size": 64,
      "vocab_size": 16,
      "hidden_act": "silu",
      "sliding_window": 4096,
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 128,
      "intermediate_size": 128,
      "rope_theta": 10000.0,
      "rms_norm_eps": 1e-6,
      "is_causal": false,
      "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
      "no_rope_layers": [4],
      "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
      "dflash_config": {
        "block_size": 16,
        "conv_group_size": 16,
        "conv_kernel_size": 4,
        "mask_token_id": 999,
        "selector_rank": 32,
        "selector_top_k": 16,
        "tap_mode": "block_readout",
        "target_layer_ids": [0, 10, 19, 29, 39]
      }
    })");

    const int64_t N = 64, AQ = 256, KV = 128, FF = 128, groups = N / 16, conv_rows = 2 * 4 * groups;
    std::vector<SynthTensor> tensors = {
        {"fc.weight", {N, N * 5}, (uint64_t) (N * N * 5 * 2)},
        {"hidden_norm.weight", {N}, (uint64_t) (N * 2)},
        {"norm.weight", {N}, (uint64_t) (N * 2)},
        {"candidate_selector.hidden_projection.weight", {32, N}, (uint64_t) (32 * N * 2)},
        {"candidate_selector.predecessor_codebook", {16, 32}, (uint64_t) (16 * 32 * 2)},
        {"candidate_selector.successor_codebook", {16, 32}, (uint64_t) (16 * 32 * 2)},
    };
    for (int l = 0; l < 5; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        tensors.push_back({p + "input_layernorm.weight", {N}, (uint64_t) (N * 2)});
        tensors.push_back({p + "post_attention_layernorm.weight", {N}, (uint64_t) (N * 2)});
        tensors.push_back({p + "self_attn.q_proj.weight", {AQ, N}, (uint64_t) (AQ * N * 2)});
        tensors.push_back({p + "self_attn.k_proj.weight", {KV, N}, (uint64_t) (KV * N * 2)});
        tensors.push_back({p + "self_attn.v_proj.weight", {KV, N}, (uint64_t) (KV * N * 2)});
        tensors.push_back({p + "self_attn.o_proj.weight", {N, AQ}, (uint64_t) (N * AQ * 2)});
        tensors.push_back({p + "self_attn.q_norm.weight", {128}, (uint64_t) (128 * 2)});
        tensors.push_back({p + "self_attn.k_norm.weight", {128}, (uint64_t) (128 * 2)});
        tensors.push_back({p + "mlp.gate_proj.weight", {FF, N}, (uint64_t) (FF * N * 2)});
        tensors.push_back({p + "mlp.up_proj.weight", {FF, N}, (uint64_t) (FF * N * 2)});
        tensors.push_back({p + "mlp.down_proj.weight", {N, FF}, (uint64_t) (N * FF * 2)});
        tensors.push_back({p + "attention_conv.base_kernel", {2, 4, N}, (uint64_t) (2 * 4 * N * 2)});
        tensors.push_back({p + "attention_conv.kernel_projection.weight", {conv_rows, N}, (uint64_t) (conv_rows * N * 2)});
        tensors.push_back({p + "mlp_conv.base_kernel", {2, 4, N}, (uint64_t) (2 * 4 * N * 2)});
        tensors.push_back({p + "mlp_conv.kernel_projection.weight", {conv_rows, N}, (uint64_t) (conv_rows * N * 2)});
    }
    write_minimal_bf16_safetensors(root / "model.safetensors", tensors);

    DirectDflash2 out;
    std::string err;
    check(build_direct_dflash2_shared(root.string(), N, 16, 40, out, err, /*allow_last_target=*/true),
          "build_direct_dflash2_shared accepts generalized config (conv_kernel=4, full_attention, no_rope=[4], target 39/40)");
    if (!err.empty()) std::printf("  err: %s\n", err.c_str());
    check(out.tensors == 81 && out.layers == 5, "direct DFlash2 meta names 81 BF16 tensors over 5 layers");

    // Verify allow_last_target=false rejects target 39 on 40-layer model
    DirectDflash2 out_strict;
    std::string err_strict;
    check(!build_direct_dflash2_shared(root.string(), N, 16, 40, out_strict, err_strict, /*allow_last_target=*/false),
          "build_direct_dflash2_shared rejects target 39 when allow_last_target=false");

    // Verify Dflash2Config::from_meta parses all generalized fields cleanly
    Json meta;
    const std::string wrapped = std::string("{\"dflash2\":") + out.meta_json + "}";
    check(moengine::core::parse_json(wrapped.data(), wrapped.size(), meta, err), "wrapped meta.dflash2 parses as JSON");

    Dflash2Config cfg;
    const Dflash2TargetGeom geom{N, 40};
    check(Dflash2Config::from_meta(meta, geom, out.bytes, cfg, err, /*allow_last_target=*/true),
          "Dflash2Config::from_meta parses generalized NemoChonk config");
    check(cfg.conv_kernel == 4 && cfg.conv_group == 16 && cfg.block == 16 && cfg.mask_id == 999,
          "conv_kernel=4, conv_group=16, block=16, mask_id=999 parsed");
    check(cfg.targets == std::vector<int>({0, 10, 19, 29, 39}), "targets=[0,10,19,29,39] parsed");
    check(cfg.full_attention == std::vector<bool>({false, false, false, false, true}),
          "per-layer sliding vs full attention parsed");
    check(cfg.no_rope == std::vector<bool>({false, false, false, false, true}),
          "per-layer no_rope_layers=[4] parsed");
    check(cfg.tap_mode == "block_readout", "tap_mode=block_readout parsed");
    check(cfg.weight_format == Dflash2WeightFormat::Bf16, "default weight_format stays Bf16");

    fs::remove_all(root);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
