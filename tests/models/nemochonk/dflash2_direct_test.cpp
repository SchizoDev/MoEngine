// tests/models/nemochonk/dflash2_direct_test.cpp - host tests for NemoChonk's direct BF16 DFlash 2 loading and flags.
#include "moengine/models/nemochonk/load/direct_checkpoint.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/program/options.hpp"
#include "moengine/spec/direct_dflash2.hpp"
#include "models/nemochonk/cache_layout.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace moengine::models::nemochonk {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

void write_text(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
}

struct SynthTensor {
    std::string name;
    std::vector<int64_t> shape;
    uint64_t nbytes;
};

void write_bf16_safetensors(const fs::path& path, const std::vector<SynthTensor>& ts) {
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
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    std::vector<uint8_t> zeros(static_cast<size_t>(off), 0);
    if (!zeros.empty()) f.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
}

void write_dflash2_dir(const fs::path& dir) {
    fs::create_directories(dir);
    write_text(dir / "config.json", R"({
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "num_hidden_layers": 5,
      "hidden_size": 128,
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
    const int64_t N = 128, AQ = 256, KV = 128, FF = 128, groups = N / 16, conv_rows = 2 * 4 * groups;
    std::vector<SynthTensor> tensors = {
        {"fc.weight", {N, N * 5}, static_cast<uint64_t>(N * N * 5 * 2)},
        {"hidden_norm.weight", {N}, static_cast<uint64_t>(N * 2)},
        {"norm.weight", {N}, static_cast<uint64_t>(N * 2)},
        {"candidate_selector.hidden_projection.weight", {32, N}, static_cast<uint64_t>(32 * N * 2)},
        {"candidate_selector.predecessor_codebook", {16, 32}, static_cast<uint64_t>(16 * 32 * 2)},
        {"candidate_selector.successor_codebook", {16, 32}, static_cast<uint64_t>(16 * 32 * 2)},
    };
    for (int l = 0; l < 5; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        tensors.push_back({p + "input_layernorm.weight", {N}, static_cast<uint64_t>(N * 2)});
        tensors.push_back({p + "post_attention_layernorm.weight", {N}, static_cast<uint64_t>(N * 2)});
        tensors.push_back({p + "self_attn.q_proj.weight", {AQ, N}, static_cast<uint64_t>(AQ * N * 2)});
        tensors.push_back({p + "self_attn.k_proj.weight", {KV, N}, static_cast<uint64_t>(KV * N * 2)});
        tensors.push_back({p + "self_attn.v_proj.weight", {KV, N}, static_cast<uint64_t>(KV * N * 2)});
        tensors.push_back({p + "self_attn.o_proj.weight", {N, AQ}, static_cast<uint64_t>(N * AQ * 2)});
        tensors.push_back({p + "self_attn.q_norm.weight", {128}, static_cast<uint64_t>(128 * 2)});
        tensors.push_back({p + "self_attn.k_norm.weight", {128}, static_cast<uint64_t>(128 * 2)});
        tensors.push_back({p + "mlp.gate_proj.weight", {FF, N}, static_cast<uint64_t>(FF * N * 2)});
        tensors.push_back({p + "mlp.up_proj.weight", {FF, N}, static_cast<uint64_t>(FF * N * 2)});
        tensors.push_back({p + "mlp.down_proj.weight", {N, FF}, static_cast<uint64_t>(N * FF * 2)});
        tensors.push_back({p + "attention_conv.base_kernel", {2, 4, N}, static_cast<uint64_t>(2 * 4 * N * 2)});
        tensors.push_back({p + "attention_conv.kernel_projection.weight", {conv_rows, N}, static_cast<uint64_t>(conv_rows * N * 2)});
        tensors.push_back({p + "mlp_conv.base_kernel", {2, 4, N}, static_cast<uint64_t>(2 * 4 * N * 2)});
        tensors.push_back({p + "mlp_conv.kernel_projection.weight", {conv_rows, N}, static_cast<uint64_t>(conv_rows * N * 2)});
    }
    write_bf16_safetensors(dir / "model.safetensors", tensors);
}

void write_target_dir(const fs::path& dir) {
    fs::create_directories(dir);
    std::string pattern(40, 'M');
    write_text(dir / "params.json", std::string(R"({
      "dim": 128,
      "n_layers": 40,
      "head_dim": 128,
      "hidden_dim": 128,
      "n_heads": 2,
      "n_kv_heads": 1,
      "vocab_size": 16,
      "max_position_embeddings": 128,
      "hybrid_layer_pattern": ")") + pattern + R"(",
      "gdp": {"n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 128, "v_head_dim": 64,
              "conv_kernel_size": 4, "num_householder": 1},
      "mtp": {"n_layers": 1, "depth": 3, "is_moe": false, "dsa": {"fp8_kv_cache": false}}
    })");
    // Empty safetensors header: enough for the direct checkpoint probe/open without a full target shard.
    std::ofstream f(dir / "model.safetensors", std::ios::binary);
    const uint64_t hlen = 2;
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write("{}", 2);
}

void test_direct_dflash2_and_flags() {
    const fs::path root = fs::temp_directory_path() / "moengine_nemochonk_dflash2_direct_test";
    fs::remove_all(root);
    const fs::path target = root / "target";
    const fs::path drafter = root / "drafter";
    write_target_dir(target);
    write_dflash2_dir(drafter);

    moengine::spec::DirectDflash2 d2;
    std::string err;
    check(moengine::spec::build_direct_dflash2_shared(drafter.string(), 128, 16, 40, d2, err, true),
          "shared direct DFlash2 loader accepts allow_last_target=true");
    check(d2.layers == 5 && d2.tensors == 81 && d2.bytes > 0, "direct DFlash2 has 5 layers and 81 tensors");
    moengine::spec::DirectDflash2 strict;
    check(!moengine::spec::build_direct_dflash2_shared(drafter.string(), 128, 16, 40, strict, err, false),
          "shared direct DFlash2 loader rejects target 39 with allow_last_target=false");

    moengine::models::nemochonk::load::DirectCheckpoint ckpt;
    moengine::models::nemochonk::load::DirectOptions opts;
    opts.dflash2_dir = drafter.string();
    check(ckpt.open(target.string(), opts, err), "DirectCheckpoint opens with --dflash2-dir");
    check(ckpt.has_dflash2(), "DirectCheckpoint exposes the DFlash2 section");
    check(ckpt.file_sections().count("dflash2") == 1, "file-backed dflash2 section is attached");
    moengine::core::Json meta;
    check(moengine::core::parse_json(ckpt.meta_json().data(), ckpt.meta_json().size(), meta, err),
          "DirectCheckpoint meta JSON parses");
    const moengine::core::Json* dmeta = meta.get("dflash2");
    check(dmeta != nullptr && dmeta->is_object(), "DirectCheckpoint injects meta.dflash2");
    if (dmeta != nullptr) {
        check(dmeta->get("layers") != nullptr && dmeta->get("layers")->i64() == 5, "meta.dflash2 layers is 5");
        check(dmeta->get("block") != nullptr && dmeta->get("block")->i64() == 16, "meta.dflash2 block is 16");
        check(dmeta->get("conv_kernel") != nullptr && dmeta->get("conv_kernel")->i64() == 4,
              "meta.dflash2 conv_kernel is 4");
        check(dmeta->get("tap_mode") != nullptr && dmeta->get("tap_mode")->s == "block_readout",
              "meta.dflash2 tap_mode is block_readout");
        const moengine::core::Json* tens = dmeta->get("tensors");
        check(tens != nullptr && tens->is_object() && tens->members.size() == 81,
              "meta.dflash2 tensor table has 81 BF16 entries");
    }

    // --dflash2-dir CLI/plumbing: default spec 16, --kv auto (checkpoint-faithful fp8) preserved, no MTP cells.
    auto adapter = moengine::models::nemochonk::make_adapter();
    moengine::program::CommonOptions o;
    o.model = target.string();
    o.dflash2_dir = drafter.string();
    check(adapter->planned_spec(o) == 16, "planned_spec defaults to 16 with --dflash2-dir");
    check(!adapter->finish_flags(o).has_value(), "finish_flags accepts --dflash2-dir");
    check(o.spec == 16 && o.spec_given == false, "--dflash2-dir sets spec 16 by default");
    check(o.kv == "auto", "--dflash2-dir keeps checkpoint-faithful auto KV cache default");
    o.kv = "fp8";
    check(!adapter->finish_flags(o).has_value() && o.kv == "fp8", "--dflash2-dir preserves explicit fp8 KV cache");
    o.spec = 17;
    o.spec_given = true;
    check(adapter->finish_flags(o) == std::optional<int>(2), "--spec above 16 is rejected with --dflash2-dir");
    o.spec = -1;
    check(adapter->finish_flags(o) == std::optional<int>(2), "negative --spec is rejected with --dflash2-dir");
    o.spec_given = false;
    o.spec = 0;
    moengine::model::ModelSource source;
    check(adapter->open_source(target.string(), o, source, err), "adapter open_source accepts the DFlash2 source");
    check(source.file != nullptr, "open_source builds the in-memory ModelFile");
    if (source.file != nullptr) {
        check(source.file->find("dflash2") != nullptr, "open_source attaches the file-backed dflash2 section");
        check(source.file->meta().get("dflash2") != nullptr, "open_source injects meta.dflash2");
    }

    using namespace moengine::models::nemochonk;
    check(cells_bytes_for(8, 0, 8192, 256, 128) == 8192ull * 8ull * 660ull,
          "dflash2 cache layout uses n_mtp=0");
    check(cells_bytes_for(8, 0, 8192, 256, 128) != cells_bytes_for(8, 1, 8192, 256, 128),
          "dflash2 cache layout omits MTP cells");
    fs::remove_all(root);
}

}  // namespace

int main() {
    test_direct_dflash2_and_flags();
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
