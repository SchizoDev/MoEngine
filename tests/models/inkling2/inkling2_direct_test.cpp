// tests/models/inkling2/inkling2_direct_test.cpp - CPU unit tests for Inkling 2 Mini metadata, 48-visit walk schedule,
// bit-exact NVFP4 & MXFP8 direct .safetensors expert repack, and o200k pre-tokenizer.
// Authored by Gemini (Antigravity).
#include "moengine/models/inkling2/direct_checkpoint.hpp"
#include "moengine/models/inkling2/meta.hpp"
#include "models/inkling2/pretok_inkling2.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace moengine::models::inkling2;

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s -- ", __FILE__, __LINE__, #cond);             \
            std::fprintf(stderr, __VA_ARGS__);                                                   \
            std::fprintf(stderr, "\n");                                                          \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        path = fs::temp_directory_path() / (std::string("moengine_inkling2_test_") + tag + "_" + std::to_string(std::rand()));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_text(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
}

struct TensorBlob {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors(const fs::path& p, const std::vector<TensorBlob>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0) hdr.push_back(',');
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr.push_back(',');
            hdr += std::to_string(t.shape[d]);
        }
        const uint64_t end = off + t.bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr.push_back('}');
    const uint64_t hdr_len = hdr.size();
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hdr_len), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
        }
    }
}

void test_meta_full_schedule() {
    TempDir td("meta_full");
    // Mirrors official thinkingmachines/Inkling-2-Mini config.json + hf_quant_config.json.
    write_text(td.path / "config.json", R"({
      "model_type": "inkling2_loop",
      "architectures": ["Inkling2LoopForConditionalGeneration"],
      "text_config": {
        "model_type": "inkling2_loop_text",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "vocab_size": 201024,
        "unpadded_vocab_size": 200058,
        "max_position_embeddings": 1048576,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 1024,
        "sliding_window_size": 1024,
        "sconv_kernel_size": 4,
        "use_value_norm_no_gamma": true,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "final_logit_softcapping": 30.0,
        "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": true,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "intermediate_size": 1152,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": true,
        "eos_token_id": 200006,
        "pad_token_id": 199999,
        "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        "loop_config": {
          "core_start": 6,
          "core_end": 18,
          "num_passes": 3,
          "gate_rank": 64,
          "is_varloop": false
        }
      }
    })");
    write_text(td.path / "hf_quant_config.json", R"({
      "model": {
        "parameter_groups": [
          {
            "compute_dtype": "nvfp4",
            "weight_transform": "nvfp4_nearest",
            "tensors": [
              "model.llm.layers.0.mlp.experts.w13_weight",
              "model.llm.layers.0.mlp.experts.w2_weight"
            ]
          },
          {
            "compute_dtype": "mxfp8",
            "weight_transform": "mxfp8_nearest",
            "tensors": [
              "model.llm.layers.20.mlp.experts.w13_weight",
              "model.llm.layers.20.mlp.experts.w2_weight",
              "model.llm.layers.21.mlp.experts.w13_weight",
              "model.llm.layers.21.mlp.experts.w2_weight",
              "model.llm.layers.22.mlp.experts.w13_weight",
              "model.llm.layers.22.mlp.experts.w2_weight",
              "model.llm.layers.23.mlp.experts.w13_weight",
              "model.llm.layers.23.mlp.experts.w2_weight"
            ]
          }
        ]
      }
    })");

    Inkling2Meta m;
    std::string err;
    CHECK(m.load(td.path.string(), err), "load failed: %s", err.c_str());
    CHECK(m.validate().empty(), "validate failed: %s", m.validate().c_str());
    CHECK(m.num_visits() == 48, "expected 48 visits, got %d", m.num_visits());
    CHECK(m.n_full_visits == 8, "expected 8 full visits, got %d", m.n_full_visits);
    CHECK(m.n_swa_visits == 40, "expected 40 swa visits, got %d", m.n_swa_visits);
    CHECK(m.n_nvfp4_layers == 20, "expected 20 nvfp4 layers, got %d", m.n_nvfp4_layers);
    CHECK(m.n_mxfp8_layers == 4, "expected 4 mxfp8 layers, got %d", m.n_mxfp8_layers);
    CHECK(m.max_attn_res_blocks == 4, "expected 4 max_attn_res_blocks, got %d", m.max_attn_res_blocks);

    // Verify exact walk schedule invariants:
    // Visit 0..5 = prelude (pass 0); 6..17 = core pass 0; 18..29 = core pass 1; 30..41 = core pass 2; 42..47 = coda.
    CHECK(m.walk.size() == 48, "walk size %zu", m.walk.size());
    CHECK(m.walk[5].layer == 5 && !m.walk[5].is_local && m.walk[5].pass == 0, "visit 5 full prelude");
    CHECK(m.walk[6].layer == 6 && m.walk[6].save_prelude && !m.walk[6].restart_loop && !m.walk[6].has_messages, "visit 6 core pass 0 start");
    CHECK(m.walk[17].layer == 17 && !m.walk[17].is_local && m.walk[17].pass == 0, "visit 17 core pass 0 end");
    CHECK(m.walk[18].layer == 6 && m.walk[18].restart_loop && m.walk[18].has_messages && m.walk[18].pass == 1, "visit 18 core pass 1 start");
    CHECK(m.walk[30].layer == 6 && m.walk[30].restart_loop && m.walk[30].has_messages && m.walk[30].pass == 2, "visit 30 core pass 2 start");
    CHECK(m.walk[42].layer == 18 && !m.walk[42].is_core && m.walk[42].pass == 0 && !m.walk[42].has_messages, "visit 42 coda start");
    CHECK(m.walk[47].layer == 23 && !m.walk[47].is_local && m.walk[47].num_blocks_after == 4, "visit 47 coda end");

    // Verify TMA-safe VMM slot stride & extent divisibility (no expert blob ever straddles a cuMemMap boundary).
    const uint64_t nv_blob = direct_nvfp4_blob_bytes(m);
    const uint64_t nv_ext = direct_nvfp4_extent_step(m);
    const uint64_t nv_tail = direct_nvfp4_tail_offset(m);
    CHECK(nv_blob % 128 == 0 && nv_ext % nv_blob == 0 && nv_tail + 16 <= nv_blob, "nvfp4 blob=%llu ext=%llu tail=%llu",
          (unsigned long long) nv_blob, (unsigned long long) nv_ext, (unsigned long long) nv_tail);
    const uint64_t mx_blob = direct_mxfp8_blob_bytes(m);
    const uint64_t mx_ext = direct_mxfp8_extent_step(m);
    CHECK(mx_blob % 128 == 0 && mx_ext % mx_blob == 0 && mx_blob > 0, "mxfp8 blob=%llu ext=%llu",
          (unsigned long long) mx_blob, (unsigned long long) mx_ext);

    // Reject wrong model_type.
    TempDir bad("meta_bad");
    write_text(bad.path / "config.json", R"({"model_type": "qwen3_moe"})");
    Inkling2Meta bm;
    std::string berr;
    CHECK(!bm.load(bad.path.string(), berr) || !bm.validate().empty(), "should reject non-inkling2 model_type");
}

void test_direct_repack_bit_exact() {
    // 2-layer synthetic checkpoint: layer 0 = NVFP4, layer 1 = MXFP8; H=256, FF=128, E=2, K=1.
    TempDir td("repack");
    write_text(td.path / "config.json", R"({
      "model_type": "inkling2_loop",
      "text_config": {
        "model_type": "inkling2_loop_text",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "vocab_size": 64,
        "unpadded_vocab_size": 64,
        "max_position_embeddings": 1024,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 64,
        "sliding_window_size": 64,
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": 2,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "intermediate_size": 128,
        "local_layer_ids": [0]
      }
    })");
    write_text(td.path / "hf_quant_config.json", R"({
      "model": {
        "parameter_groups": [
          {
            "compute_dtype": "nvfp4",
            "weight_transform": "nvfp4_nearest",
            "tensors": [
              "model.llm.layers.0.mlp.experts.w13_weight",
              "model.llm.layers.0.mlp.experts.w2_weight"
            ]
          },
          {
            "compute_dtype": "mxfp8",
            "weight_transform": "mxfp8_nearest",
            "tensors": [
              "model.llm.layers.1.mlp.experts.w13_weight",
              "model.llm.layers.1.mlp.experts.w2_weight"
            ]
          }
        ]
      }
    })");

    const int H = 256, FF = 128, E = 2;
    std::vector<TensorBlob> blobs;

    // Layer 0 NVFP4: w13 [E, 2*FF, H/2], w13_scale [E, 2*FF, H/16], w13_amax [E], w13_denom [1]
    {
        TensorBlob w13{"model.llm.layers.0.mlp.experts.w13_weight", "U8", {E, 2 * FF, H / 2},
                       std::vector<uint8_t>((size_t) E * 2 * FF * (H / 2))};
        TensorBlob w13s{"model.llm.layers.0.mlp.experts.w13_weight_scale", "F8_E4M3", {E, 2 * FF, H / 16},
                        std::vector<uint8_t>((size_t) E * 2 * FF * (H / 16))};
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < 2 * FF; ++r) {
                const uint8_t tag = static_cast<uint8_t>(((r & 1) ? 0xA0 : 0x50) | ((e * 7 + r) & 0x0F));
                for (int b = 0; b < H / 2; ++b) {
                    w13.bytes[((size_t) e * 2 * FF + r) * (H / 2) + b] = static_cast<uint8_t>(tag ^ (b & 0x0F));
                }
                for (int g = 0; g < H / 16; ++g) {
                    // Valid positive non-NaN E4M3 scale (0x38 = 1.0, 0x40 = 2.0)
                    w13s.bytes[((size_t) e * 2 * FF + r) * (H / 16) + g] = static_cast<uint8_t>(0x38 + ((r + g) & 3));
                }
            }
        }
        TensorBlob w13a{"model.llm.layers.0.mlp.experts.w13_weight_amax", "F32", {E}, std::vector<uint8_t>(E * 4)};
        const float amax13[2] = {12.0f, 24.0f};
        std::memcpy(w13a.bytes.data(), amax13, sizeof(amax13));
        TensorBlob w13d{"model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", "F32", {1}, std::vector<uint8_t>(4)};
        const float denom13 = 6.0f;
        std::memcpy(w13d.bytes.data(), &denom13, 4);

        TensorBlob w2{"model.llm.layers.0.mlp.experts.w2_weight", "U8", {E, H, FF / 2},
                      std::vector<uint8_t>((size_t) E * H * (FF / 2), 0x37)};
        TensorBlob w2s{"model.llm.layers.0.mlp.experts.w2_weight_scale", "F8_E4M3", {E, H, FF / 16},
                       std::vector<uint8_t>((size_t) E * H * (FF / 16), 0x3C)};
        TensorBlob w2a{"model.llm.layers.0.mlp.experts.w2_weight_amax", "F32", {E}, std::vector<uint8_t>(E * 4)};
        const float amax2[2] = {9.0f, 18.0f};
        std::memcpy(w2a.bytes.data(), amax2, sizeof(amax2));
        TensorBlob w2d{"model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator", "F32", {1}, std::vector<uint8_t>(4)};
        const float denom2 = 3.0f;
        std::memcpy(w2d.bytes.data(), &denom2, 4);

        blobs.push_back(std::move(w13));
        blobs.push_back(std::move(w13s));
        blobs.push_back(std::move(w13a));
        blobs.push_back(std::move(w13d));
        blobs.push_back(std::move(w2));
        blobs.push_back(std::move(w2s));
        blobs.push_back(std::move(w2a));
        blobs.push_back(std::move(w2d));
    }

    // Layer 1 MXFP8: w13 [E, 2*FF, H] F8_E4M3, w13_scale [E, 2*FF, H/32] U8 (UE8M0)
    {
        TensorBlob w13{"model.llm.layers.1.mlp.experts.w13_weight", "F8_E4M3", {E, 2 * FF, H},
                       std::vector<uint8_t>((size_t) E * 2 * FF * H)};
        TensorBlob w13s{"model.llm.layers.1.mlp.experts.w13_weight_scale", "U8", {E, 2 * FF, H / 32},
                        std::vector<uint8_t>((size_t) E * 2 * FF * (H / 32))};
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < 2 * FF; ++r) {
                for (int c = 0; c < H; ++c) {
                    w13.bytes[((size_t) e * 2 * FF + r) * H + c] = static_cast<uint8_t>(((r & 1) ? 0x38 : 0x3C) ^ ((c + e) & 3));
                }
                for (int g = 0; g < H / 32; ++g) {
                    w13s.bytes[((size_t) e * 2 * FF + r) * (H / 32) + g] = static_cast<uint8_t>(127 + ((r + g) & 3));
                }
            }
        }
        TensorBlob w2{"model.llm.layers.1.mlp.experts.w2_weight", "F8_E4M3", {E, H, FF},
                      std::vector<uint8_t>((size_t) E * H * FF, 0x38)};
        TensorBlob w2s{"model.llm.layers.1.mlp.experts.w2_weight_scale", "U8", {E, H, FF / 32},
                       std::vector<uint8_t>((size_t) E * H * (FF / 32), 127)};
        blobs.push_back(std::move(w13));
        blobs.push_back(std::move(w13s));
        blobs.push_back(std::move(w2));
        blobs.push_back(std::move(w2s));
    }

    write_safetensors(td.path / "model.safetensors", blobs);

    Inkling2Meta meta;
    std::string err;
    CHECK(meta.load(td.path.string(), err), "meta load: %s", err.c_str());
    CHECK(meta.n_nvfp4_layers == 1 && meta.n_mxfp8_layers == 1, "expected 1+1 layers");

    moengine::safetensors::ShardIndex index;
    CHECK(index.open(td.path.string(), err), "index open: %s", err.c_str());

    std::vector<uint8_t> nv_arena(direct_nvfp4_arena_bytes(meta), 0);
    std::vector<uint8_t> mx_arena(direct_mxfp8_arena_bytes(meta), 0);
    DirectExpertsReport rep;
    CHECK(build_direct_experts(index, meta, nv_arena.data(), nv_arena.size(), mx_arena.data(), mx_arena.size(), 2, rep, err),
          "build_direct_experts failed: %s", err.c_str());
    CHECK(rep.nvfp4_experts == 2 && rep.mxfp8_experts == 2, "expert counts nv=%lld mx=%lld",
          (long long) rep.nvfp4_experts, (long long) rep.mxfp8_experts);

    // Check NVFP4 FP32 tail scales: expert 0 -> {12/6=2, 2, 9/3=3, 0}; expert 1 -> {24/6=4, 4, 18/3=6, 0}
    const uint64_t nv_blob = direct_nvfp4_blob_bytes(meta);
    const uint64_t nv_tail = direct_nvfp4_tail_offset(meta);
    for (int e = 0; e < E; ++e) {
        float tail[4] = {};
        std::memcpy(tail, nv_arena.data() + e * nv_blob + nv_tail, 16);
        const float exp_gu = (e == 0) ? 2.0f : 4.0f;
        const float exp_d = (e == 0) ? 3.0f : 6.0f;
        CHECK(std::fabs(tail[0] - exp_gu) < 1e-6f && std::fabs(tail[1] - exp_gu) < 1e-6f &&
                  std::fabs(tail[2] - exp_d) < 1e-6f && tail[3] == 0.0f,
              "expert %d tail mismatch: got [%g,%g,%g,%g]", e, tail[0], tail[1], tail[2], tail[3]);
    }

    // Check MXFP8 type-46 block layout: 128 values = 132 bytes (4 UE8M0 scales at bytes [0..3], 128 FP8 values at [4..131]).
    // Row 0 of gate comes from even w13 row 0 (scale 127 + 0 = 127); row 0 of up comes from odd w13 row 1 (scale 127 + 1 = 128).
    const uint64_t mx_blob = direct_mxfp8_blob_bytes(meta);
    const uint64_t gate_row_bytes = (uint64_t) (H / 128) * 132;
    const uint8_t* e0_gate_row0 = mx_arena.data();
    const uint8_t* e0_up_row0 = mx_arena.data() + (uint64_t) FF * gate_row_bytes;
    CHECK(e0_gate_row0[0] == 127 && e0_gate_row0[1] == 128 && e0_gate_row0[2] == 129 && e0_gate_row0[3] == 130,
          "mxfp8 gate row0 scales: %u %u %u %u", e0_gate_row0[0], e0_gate_row0[1], e0_gate_row0[2], e0_gate_row0[3]);
    CHECK(e0_up_row0[0] == 128 && e0_up_row0[1] == 129 && e0_up_row0[2] == 130 && e0_up_row0[3] == 127,
          "mxfp8 up row0 scales: %u %u %u %u", e0_up_row0[0], e0_up_row0[1], e0_up_row0[2], e0_up_row0[3]);
    CHECK(e0_gate_row0[4] == 0x3C && e0_up_row0[4] == 0x38,
          "mxfp8 gate/up byte0 de-interleave: gate=0x%02x up=0x%02x", e0_gate_row0[4], e0_up_row0[4]);
    (void) mx_blob;
}

void test_pretok_inkling2() {
    const std::string sample = "Hello, world! 123456 can't\n\n  foo_bar";
    std::vector<size_t> ends;
    pretok_inkling2(sample.data(), sample.size(), ends);
    CHECK(!ends.empty() && ends.back() == sample.size(), "pretok must cover full string");
    size_t prev = 0;
    for (size_t e : ends) {
        CHECK(e > prev && e <= sample.size(), "pretok strictly increasing ends");
        prev = e;
    }
}

}  // namespace

int main() {
    test_meta_full_schedule();
    test_direct_repack_bit_exact();
    test_pretok_inkling2();
    if (g_failures > 0) {
        std::fprintf(stderr, "inkling2_direct_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("inkling2_direct_test: ALL PASS\n");
    return 0;
}
