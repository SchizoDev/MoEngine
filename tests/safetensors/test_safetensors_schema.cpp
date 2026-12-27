// tests/safetensors/test_safetensors_schema.cpp - CPU-only verification of .safetensors header parsing,
// POSIX_FADV_DONTNEED shard streaming, and ModelOpt + compressed-tensors + FP8_BLOCK dual-schema resolution.
#include "moengine/safetensors/quant_schema.hpp"
#include "moengine/safetensors/reader.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace moengine::safetensors;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors(const fs::path& path, const std::vector<SynthTensor>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (i > 0) hdr += ",";
        const auto& t = tensors[i];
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
    uint64_t hlen = hdr.size();
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFF);
    out.write(reinterpret_cast<const char*>(le), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
}

std::vector<uint8_t> f32_bytes(float v) {
    std::vector<uint8_t> b(4);
    std::memcpy(b.data(), &v, 4);
    return b;
}

void test_modelopt_nvfp4(const fs::path& root) {
    const fs::path dir = root / "modelopt_nvfp4";
    fs::create_directories(dir);
    {
        std::ofstream c(dir / "config.json");
        c << R"({"model_type":"qwen3_moe","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":4,"vocab_size":151936,"num_experts":128,"num_experts_per_tok":8,"max_position_embeddings":262144})";
    }
    {
        std::ofstream q(dir / "hf_quant_config.json");
        q << R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"NVFP4","group_size":16,"exclude_modules":["lm_head","*mlp.gate"]}})";
    }
    write_safetensors(dir / "model.safetensors", {
        {"model.layers.0.mlp.experts.0.gate_proj.weight", "U8", {64, 32}, std::vector<uint8_t>(64 * 32, 0x5A)},
        {"model.layers.0.mlp.experts.0.gate_proj.weight_scale", "F8_E4M3", {64, 4}, std::vector<uint8_t>(64 * 4, 0x38)},
        {"model.layers.0.mlp.experts.0.gate_proj.weight_scale_2", "F32", {}, f32_bytes(0.125f)},
        {"lm_head.weight", "BF16", {16, 16}, std::vector<uint8_t>(16 * 16 * 2, 0x3F)},
    });

    ModelConfig cfg;
    ShardIndex idx;
    std::string err;
    CHECK(load_model_config(dir.string(), cfg, err));
    CHECK(cfg.quant_schema == QuantSchema::ModelOptNvfp4);
    CHECK(cfg.num_experts == 128);
    CHECK(idx.open(dir.string(), err));

    ResolvedModule m;
    CHECK(resolve_module_quant(cfg, idx, "model.layers.0.mlp.experts.0.gate_proj", m, err));
    CHECK(m.kind == ModuleWeightKind::Nvfp4);
    CHECK(!m.global_scale_is_inverted);
    CHECK(m.input_scale_tensor.empty());

    float raw_s2 = 0.0f;
    std::string shard_path;
    const TensorEntry* e_s2 = idx.find(m.global_scale_tensor, &shard_path);
    CHECK(e_s2 != nullptr);
    CHECK(stream_tensor_dontneed(shard_path, e_s2->file_offset, e_s2->nbytes(), &raw_s2, err));
    float canon = 0.0f;
    CHECK(canonicalize_global_scale(raw_s2, m.global_scale_is_inverted, canon, err));
    CHECK(std::fabs(canon - 0.125f) < 1e-6f);

    ResolvedModule head;
    CHECK(resolve_module_quant(cfg, idx, "lm_head", head, err));
    CHECK(head.kind == ModuleWeightKind::DenseBF16);
}

void test_compressed_tensors_nvfp4(const fs::path& root) {
    const fs::path dir = root / "ct_nvfp4";
    fs::create_directories(dir);
    {
        std::ofstream c(dir / "config.json");
        c << R"({
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "ignore": ["lm_head", "re:.*mlp\\.gate$"],
                "config_groups": {
                    "group_0": {
                        "weights": {"num_bits": 4, "type": "float", "group_size": 16}
                    }
                }
            }
        })";
    }
    write_safetensors(dir / "model-00001-of-00002.safetensors", {
        {"model.layers.0.mlp.experts.0.up_proj.weight_packed", "U8", {64, 32}, std::vector<uint8_t>(64 * 32, 0x33)},
        {"model.layers.0.mlp.experts.0.up_proj.weight_scale", "F8_E4M3", {64, 4}, std::vector<uint8_t>(64 * 4, 0x38)},
        {"model.layers.0.mlp.experts.0.up_proj.weight_global_scale", "F32", {}, f32_bytes(4.0f)},
    });
    write_safetensors(dir / "model-00002-of-00002.safetensors", {
        {"model.layers.0.mlp.gate.weight", "BF16", {128, 16}, std::vector<uint8_t>(128 * 16 * 2, 0x00)},
    });
    {
        std::ofstream idx_f(dir / "model.safetensors.index.json");
        idx_f << R"({"weight_map":{
            "model.layers.0.mlp.experts.0.up_proj.weight_packed":"model-00001-of-00002.safetensors",
            "model.layers.0.mlp.experts.0.up_proj.weight_scale":"model-00001-of-00002.safetensors",
            "model.layers.0.mlp.experts.0.up_proj.weight_global_scale":"model-00001-of-00002.safetensors",
            "model.layers.0.mlp.gate.weight":"model-00002-of-00002.safetensors"
        }})";
    }

    ModelConfig cfg;
    ShardIndex idx;
    std::string err;
    CHECK(load_model_config(dir.string(), cfg, err));
    CHECK(cfg.quant_schema == QuantSchema::CompressedTensorsNvfp4);
    CHECK(idx.open(dir.string(), err));
    CHECK(idx.shards.size() == 2);

    ResolvedModule m;
    CHECK(resolve_module_quant(cfg, idx, "model.layers.0.mlp.experts.0.up_proj", m, err));
    CHECK(m.kind == ModuleWeightKind::Nvfp4);
    CHECK(m.global_scale_is_inverted);

    float raw_gs = 0.0f;
    std::string shard_path;
    const TensorEntry* e_gs = idx.find(m.global_scale_tensor, &shard_path);
    CHECK(e_gs != nullptr);
    CHECK(stream_tensor_dontneed(shard_path, e_gs->file_offset, e_gs->nbytes(), &raw_gs, err));
    float canon = 0.0f;
    CHECK(canonicalize_global_scale(raw_gs, m.global_scale_is_inverted, canon, err));
    CHECK(std::fabs(canon - 0.25f) < 1e-6f);

    // Zero inverted scale must fail safely
    CHECK(!canonicalize_global_scale(0.0f, true, canon, err));

    // Regex ignore must dispatch router gate to BF16
    ResolvedModule gate;
    CHECK(resolve_module_quant(cfg, idx, "model.layers.0.mlp.gate", gate, err));
    CHECK(gate.kind == ModuleWeightKind::DenseBF16);
}

void test_fp8_block_and_error_guards(const fs::path& root) {
    const fs::path dir = root / "fp8_block";
    fs::create_directories(dir);
    {
        std::ofstream c(dir / "config.json");
        c << R"({"model_type":"qwen3_moe","quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}})";
    }
    write_safetensors(dir / "model.safetensors", {
        {"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {128, 128}, std::vector<uint8_t>(128 * 128, 0x11)},
        {"model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", {1, 1}, f32_bytes(0.5f)},
        {"model.layers.0.self_attn.k_proj.weight", "F8_E4M3", {128, 128}, std::vector<uint8_t>(128 * 128, 0x11)},
    });

    ModelConfig cfg;
    ShardIndex idx;
    std::string err;
    CHECK(load_model_config(dir.string(), cfg, err));
    CHECK(cfg.quant_schema == QuantSchema::Fp8Block128);
    CHECK(idx.open(dir.string(), err));

    ResolvedModule q;
    CHECK(resolve_module_quant(cfg, idx, "model.layers.0.self_attn.q_proj", q, err));
    CHECK(q.kind == ModuleWeightKind::Fp8Block128);
    CHECK(q.group_size == 128);

    // Missing weight_scale_inv must fail explicitly (no silent fallback)
    ResolvedModule k;
    CHECK(!resolve_module_quant(cfg, idx, "model.layers.0.self_attn.k_proj", k, err));
}

void test_dtypes_byte_validation_and_invalid_regex(const fs::path& root) {
    // 1. New dtypes: F4 / F4_E2M1, BOOL, U16, I16, U32, U64
    CHECK(parse_dtype("F4") == Dtype::F4_E2M1);
    CHECK(parse_dtype("F4_E2M1") == Dtype::F4_E2M1);
    CHECK(dtype_element_bits(Dtype::F4_E2M1) == 4);
    CHECK(parse_dtype("BOOL") == Dtype::BOOL && dtype_element_bytes(Dtype::BOOL) == 1);
    CHECK(parse_dtype("U16") == Dtype::U16 && dtype_element_bytes(Dtype::U16) == 2);
    CHECK(parse_dtype("I16") == Dtype::I16 && dtype_element_bytes(Dtype::I16) == 2);
    CHECK(parse_dtype("U32") == Dtype::U32 && dtype_element_bytes(Dtype::U32) == 4);
    CHECK(parse_dtype("U64") == Dtype::U64 && dtype_element_bytes(Dtype::U64) == 8);

    // 2. Valid F4_E2M1 shard header passes strict byte-length validation (16 elems -> 8 bytes)
    const fs::path ok_dir = root / "f4_ok";
    fs::create_directories(ok_dir);
    write_safetensors(ok_dir / "model.safetensors", {
        {"w.f4", "F4_E2M1", {2, 8}, std::vector<uint8_t>(8, 0x21)},
        {"w.bool", "BOOL", {4}, std::vector<uint8_t>(4, 1)},
    });
    ShardHeader hdr;
    std::string err;
    CHECK(parse_shard_header((ok_dir / "model.safetensors").string(), hdr, err));

    // 3. Mismatched byte length must fail loudly in parse_shard_header
    const fs::path bad_dir = root / "bad_len";
    fs::create_directories(bad_dir);
    write_safetensors(bad_dir / "model.safetensors", {
        {"w.bad", "BF16", {4, 4}, std::vector<uint8_t>(16, 0)},  // expects 32 bytes, given 16
    });
    err.clear();
    CHECK(!parse_shard_header((bad_dir / "model.safetensors").string(), hdr, err));
    CHECK(err.find("does not match") != std::string::npos);

    // 4. Invalid ignore regex must fail loudly (never silently skip)
    ModelConfig cfg;
    cfg.quant_schema = QuantSchema::Fp8Block128;
    cfg.ignore_patterns = {"re:[unclosed"};
    ShardIndex idx;
    CHECK(idx.open(ok_dir.string(), err));
    ResolvedModule rm;
    err.clear();
    CHECK(!resolve_module_quant(cfg, idx, "model.layers.0.mlp", rm, err));
    CHECK(err.find("invalid ignore regex") != std::string::npos);
}

void test_hy41_nvfp4_policy_and_four_over_six(const fs::path& root) {
    const fs::path dir = root / "hy41_nvfp4";
    fs::create_directories(dir);
    {
        std::ofstream c(dir / "config.json");
        c << R"({
            "model_type": "hy_v4_flash",
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "group_size": 16,
                "four_over_six": false,
                "input_scale_policy": "calibrated",
                "kv_cache_quant_algo": null,
                "kv_scale_policy": "forbidden",
                "ignore": ["lm_head", "model.layers.*.mlp.routed_expert_down_proj*"]
            },
            "text_config": {
                "model_type": "hy_v4_flash",
                "hidden_size": 3072,
                "num_hidden_layers": 42,
                "num_attention_heads": 32,
                "n_routed_experts": 512,
                "num_experts_per_tok": 16,
                "vocab_size": 120832,
                "max_position_embeddings": 1048576
            }
        })";
    }
    {
        std::ofstream q(dir / "hf_quant_config.json");
        q << R"({
            "producer": {"name": "modelopt", "version": "0.49.0"},
            "quantization": {
                "quant_algo": "NVFP4",
                "group_size": 16,
                "four_over_six": false,
                "input_scale_policy": "calibrated",
                "kv_cache_quant_algo": null,
                "kv_scale_policy": "forbidden",
                "exclude_modules": ["lm_head", "model.layers.*.self_attn*"]
            }
        })";
    }
    write_safetensors(dir / "model.safetensors", {
        {"model.layers.1.mlp.experts.0.gate_proj.weight", "U8", {64, 32}, std::vector<uint8_t>(64 * 32, 0x5A)},
        {"model.layers.1.mlp.experts.0.gate_proj.weight_scale", "F8_E4M3", {64, 4}, std::vector<uint8_t>(64 * 4, 0x38)},
        {"model.layers.1.mlp.experts.0.gate_proj.weight_scale_2", "F32", {}, f32_bytes(0.25f)},
        {"model.layers.1.mlp.experts.0.gate_proj.input_scale", "F32", {}, f32_bytes(0.5f)},
        {"model.layers.1.mlp.routed_expert_down_proj.weight", "BF16", {16, 32}, std::vector<uint8_t>(16 * 32 * 2, 0x3F)},
    });

    ModelConfig cfg;
    ShardIndex idx;
    std::string err;
    CHECK(load_model_config(dir.string(), cfg, err));
    CHECK(cfg.model_type == "hy_v4_flash");
    CHECK(cfg.quant_schema == QuantSchema::ModelOptNvfp4);
    CHECK(cfg.num_experts == 512);
    CHECK(!cfg.four_over_six);
    CHECK(kv_quant_forbidden(cfg));
    CHECK(cfg.input_scale_policy == "calibrated");
    CHECK(cfg.kv_cache_quant_algo.empty());
    CHECK(idx.open(dir.string(), err));

    ResolvedModule exp;
    CHECK(resolve_module_quant(cfg, idx, "model.layers.1.mlp.experts.0.gate_proj", exp, err));
    CHECK(exp.kind == ModuleWeightKind::Nvfp4);
    CHECK(exp.input_scale_tensor == "model.layers.1.mlp.experts.0.gate_proj.input_scale");

    ResolvedModule lat;
    CHECK(resolve_module_quant(cfg, idx, "model.layers.1.mlp.routed_expert_down_proj", lat, err));
    CHECK(lat.kind == ModuleWeightKind::DenseBF16);

    // four_over_six=true must fail fast on NVFP4 resolution.
    cfg.four_over_six = true;
    err.clear();
    CHECK(!resolve_module_quant(cfg, idx, "model.layers.1.mlp.experts.0.gate_proj", exp, err));
    CHECK(err.find("four_over_six") != std::string::npos);
}

}  // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "moengine_safetensors_schema_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    test_modelopt_nvfp4(tmp);
    test_compressed_tensors_nvfp4(tmp);
    test_fp8_block_and_error_guards(tmp);
    test_dtypes_byte_validation_and_invalid_regex(tmp);
    test_hy41_nvfp4_policy_and_four_over_six(tmp);

    fs::remove_all(tmp, ec);
    if (g_fail == 0) {
        std::printf("safetensors_schema_test: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "safetensors_schema_test: %d FAILURES\n", g_fail);
    return 1;
}
