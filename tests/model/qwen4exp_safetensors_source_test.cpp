// tests/model/qwen4exp_safetensors_source_test.cpp - CPU-only verification of the qwen4exp Hugging Face checkpoint
// source: the tensor-name roles, the schema a checkpoint directory resolves to, the module storages the bind accepts,
// the payloads it streams (page-cache clean), and the zero-silent-re-quantization refusals in between.
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"
#include "moengine/safetensors/checkpoint_probe.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using moengine::safetensors::Dtype;
using moengine::safetensors::ModuleWeightKind;
using moengine::safetensors::QuantSchema;
using namespace moengine::models::qwen4exp::load;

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
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

/// A payload whose bytes name the tensor, so a stream that reads the wrong range is caught rather than compared equal.
std::vector<uint8_t> pattern(const std::string& name, size_t n) {
    std::vector<uint8_t> b(n);
    uint32_t h = 2166136261u;
    for (const char c : name) h = (h ^ static_cast<uint8_t>(c)) * 16777619u;
    for (size_t i = 0; i < n; ++i) b[i] = static_cast<uint8_t>((h >> (8 * (i % 4))) + i);
    return b;
}

std::vector<uint8_t> f32_bytes(float v) {
    std::vector<uint8_t> b(4);
    std::memcpy(b.data(), &v, 4);
    return b;
}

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
    for (const auto& t : tensors) out.write(reinterpret_cast<const char*>(t.bytes.data()),
                                            static_cast<std::streamsize>(t.bytes.size()));
}

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

void write_index(const fs::path& dir, const std::vector<std::pair<std::string, std::string>>& weight_map) {
    std::string j = "{\"metadata\":{},\"weight_map\":{";
    for (size_t i = 0; i < weight_map.size(); ++i) {
        if (i > 0) j += ",";
        j += "\"" + weight_map[i].first + "\":\"" + weight_map[i].second + "\"";
    }
    j += "}}";
    write_text(dir / "model.safetensors.index.json", j);
}

const std::string kModel = "model.language_model.";

bool has(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

// ---- the name mapping: the checkpoint's names to this model's roles

void test_name_mapping() {
    {
        const HfTensor t = map_hf_name(kModel + "layers.3.mlp.experts.7.gate_proj.weight");
        CHECK(t.role == TensorRole::LayerExpert);
        CHECK(t.layer == 3);
        CHECK(t.expert == 7);
        CHECK(t.local == "mlp.experts.7.gate_proj.weight");
        CHECK(std::string(pack_section_for(t)) == "experts");
    }
    {   // a packed 3-D expert export is its own role: the engine reads per-expert tensors from the packs
        const HfTensor t = map_hf_name(kModel + "layers.3.mlp.experts.gate_up_proj");
        CHECK(t.role == TensorRole::LayerExpertFused);
        CHECK(t.expert == -1);
    }
    {
        const HfTensor t = map_hf_name(kModel + "layers.0.mlp.gate_proj.weight");
        CHECK(t.role == TensorRole::LayerDense);
        CHECK(t.layer == 0);
        CHECK(std::string(pack_section_for(t)) == "dense");
    }
    {
        const HfTensor t = map_hf_name(kModel + "layers.1.mlp.gate.weight");
        CHECK(t.role == TensorRole::LayerRouter);
    }
    {
        const HfTensor t = map_hf_name(kModel + "layers.1.mlp.shared_expert_gate.weight");
        CHECK(t.role == TensorRole::LayerSharedExpert);
    }
    {
        const HfTensor t = map_hf_name(kModel + "layers.2.linear_attn.in_proj_qkv.weight");
        CHECK(t.role == TensorRole::LayerMixer);
        CHECK(t.layer == 2);
    }
    {
        const HfTensor t = map_hf_name(kModel + "layers.2.attn_hyper_connection.hc_norm.weight");
        CHECK(t.role == TensorRole::HyperConnection);
    }
    {
        const HfTensor t = map_hf_name(kModel + "layers.4.ple.key_proj.weight");
        CHECK(t.role == TensorRole::Ple);
        CHECK(t.layer == 4);
    }
    {
        const HfTensor t = map_hf_name(kModel + "embed_tokens.weight");
        CHECK(t.role == TensorRole::Embedding);
        CHECK(std::string(pack_section_for(t)) == "gguf");
    }
    {
        const HfTensor t = map_hf_name("lm_head.weight");
        CHECK(t.role == TensorRole::Head);
        CHECK(std::string(pack_section_for(t)) == "gguf");
    }
    {   // the MTP drafter: its own dict namespace, and the fused expert tensors inside it
        const HfTensor t = map_hf_name("mtp.layers.0.self_attn.q_proj.weight");
        CHECK(t.role == TensorRole::Mtp);
        CHECK(t.layer == 0);
        CHECK(std::string(pack_section_for(t)) == "mtp/dense");
        const HfTensor e = map_hf_name("mtp.layers.0.mlp.experts.gate_up_proj");
        CHECK(e.role == TensorRole::Mtp);
        CHECK(std::string(pack_section_for(e)) == "mtp/experts");
    }
    {   // the vision tower is a role the language engine does not read
        const HfTensor t = map_hf_name("model.visual.patch_embed.proj.weight");
        CHECK(t.role == TensorRole::Vision);
        CHECK(std::string(pack_section_for(t)) == "vision");
    }
    {   // a name no role knows stays Unknown, and says so
        const HfTensor t = map_hf_name(kModel + "layers.0.weird_proj.weight");
        CHECK(t.role == TensorRole::Unknown);
        CHECK(std::string(pack_section_for(t)).empty());
    }
}

// ---- ModelOpt NVFP4: the experts, the router, the head, two shards

const std::string kExpert0 = kModel + "layers.0.mlp.experts.0.";
const std::string kExpert1 = kModel + "layers.0.mlp.experts.1.";

SynthTensor nvfp4_q8(const std::string& mod, const std::string& proj, int64_t rows, int64_t cols) {
    return {mod + proj + ".weight", "U8", {rows, cols / 2}, pattern(mod + proj, static_cast<size_t>(rows * cols / 2))};
}

std::vector<SynthTensor> nvfp4_module(const std::string& mod, const std::string& proj, int64_t rows, int64_t cols,
                                      float global) {
    return {
        nvfp4_q8(mod, proj, rows, cols),
        {mod + proj + ".weight_scale", "F8_E4M3", {rows, cols / 16}, pattern(mod + proj + ".s", static_cast<size_t>(rows * cols / 16))},
        {mod + proj + ".weight_scale_2", "F32", {}, f32_bytes(global)},
    };
}

void test_modelopt_nvfp4(const fs::path& root) {
    const fs::path dir = root / "modelopt_nvfp4";
    fs::create_directories(dir);
    write_text(dir / "config.json", R"({"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":40,
        "num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"num_experts":512,"num_experts_per_tok":10,
        "moe_intermediate_size":512,"vocab_size":248320}})");
    write_text(dir / "hf_quant_config.json", R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"NVFP4",
        "group_size":16,"exclude_modules":["lm_head"]}})");

    std::vector<SynthTensor> a;
    for (const auto& m : {kExpert0, kExpert1}) {
        for (const auto& t : nvfp4_module(m, "gate_proj", 512, 2048, 0.125f)) a.push_back(t);
        for (const auto& t : nvfp4_module(m, "up_proj", 512, 2048, 0.25f)) a.push_back(t);
        for (const auto& t : nvfp4_module(m, "down_proj", 2048, 512, 0.5f)) a.push_back(t);
    }
    a.push_back({kModel + "layers.0.mlp.gate.weight", "BF16", {512, 2048}, pattern("router", 512 * 2048 * 2)});
    a.push_back({kModel + "layers.0.linear_attn.A_log", "F32", {32}, pattern("alog", 32 * 4)});
    write_safetensors(dir / "model-00001-of-00002.safetensors", a);

    std::vector<SynthTensor> b{
        {kModel + "embed_tokens.weight", "BF16", {64, 2048}, pattern("embed", 64 * 2048 * 2)},
        {"lm_head.weight", "BF16", {64, 2048}, pattern("head", 64 * 2048 * 2)},
        {"mtp.layers.0.self_attn.q_proj.weight", "BF16", {64, 64}, pattern("mtpq", 64 * 64 * 2)},
    };
    write_safetensors(dir / "model-00002-of-00002.safetensors", b);

    std::vector<std::pair<std::string, std::string>> wm;
    const std::string s1 = "model-00001-of-00002.safetensors", s2 = "model-00002-of-00002.safetensors";
    for (const auto& t : a) wm.emplace_back(t.name, s1);
    for (const auto& t : b) wm.emplace_back(t.name, s2);
    write_index(dir, wm);

    CHECK(moengine::safetensors::is_safetensors_checkpoint(dir.string()));

    SafetensorsSource src;
    std::string err;
    CHECK(src.open_and_bind(dir.string(), err));
    if (!err.empty()) std::fprintf(stderr, "  nvfp4 bind: %s\n", err.c_str());
    CHECK(src.schema() == QuantSchema::ModelOptNvfp4);
    CHECK(std::string(src.schema_name()) == "modelopt_nvfp4");
    CHECK(src.index().shards.size() == 2);
    CHECK(src.bindings().size() == a.size() + b.size());
    CHECK(src.unmapped().empty());

    // the dense, expert, embedding, head and MTP roles
    const TensorBinding* gate = src.find(kExpert1 + "gate_proj.weight");
    CHECK(gate != nullptr);
    if (gate != nullptr) {
        CHECK(gate->hf.role == TensorRole::LayerExpert);
        CHECK(gate->hf.layer == 0);
        CHECK(gate->hf.expert == 1);
        CHECK(gate->kind == ModuleWeightKind::Nvfp4);
        CHECK(gate->group_size == 16);
        CHECK(gate->is_scale == false);
        CHECK(gate->weight_scale == kExpert1 + "gate_proj.weight_scale");
        CHECK(gate->global_scale == kExpert1 + "gate_proj.weight_scale_2");
        CHECK(gate->global_scale_is_inverted == false);
        CHECK(gate->dtype == Dtype::U8);
        CHECK(std::string(gate->pack_section) == "experts");
        CHECK(gate->shard_path.ends_with(s1));
    }
    const TensorBinding* head = src.find("lm_head.weight");
    CHECK(head != nullptr && head->hf.role == TensorRole::Head);
    CHECK(head != nullptr && head->kind == ModuleWeightKind::DenseBF16);   // excluded from the quantization
    const TensorBinding* embed = src.find(kModel + "embed_tokens.weight");
    CHECK(embed != nullptr && embed->hf.role == TensorRole::Embedding);
    const TensorBinding* mtp = src.find("mtp.layers.0.self_attn.q_proj.weight");
    CHECK(mtp != nullptr && mtp->hf.role == TensorRole::Mtp);
    const TensorBinding* router = src.find(kModel + "layers.0.mlp.gate.weight");
    CHECK(router != nullptr && router->hf.role == TensorRole::LayerRouter);
    CHECK(router != nullptr && router->kind == ModuleWeightKind::DenseBF16);
    const TensorBinding* alog = src.find(kModel + "layers.0.linear_attn.A_log");
    CHECK(alog != nullptr && alog->kind == ModuleWeightKind::DenseF32);

    // the per-role budgets the plan sizes against (an expert role counts every tensor of the expert: its weight, its
    // E4M3 block scale and its per-tensor global scale, three modules of three tensors for two experts)
    CHECK(src.count(TensorRole::LayerExpert) == 18);
    CHECK(src.count(TensorRole::Embedding) == 1);
    CHECK(src.bytes(TensorRole::LayerExpert) ==
          static_cast<uint64_t>(3 * 512 * 2048 / 2 + 3 * 512 * 2048 / 16 + 3 * 4) * 2);
    CHECK(src.total_bytes() > src.bytes(TensorRole::LayerExpert));
    const std::string summary = src.summary();
    CHECK(has(summary, "modelopt_nvfp4"));
    CHECK(has(summary, "2 shards"));
    CHECK(has(summary, "expert 18"));
    CHECK(has(summary, "embedding 1"));

    // stream_tensor_dontneed: the expert payload, its scale and its global scale come back byte for byte
    const std::string exp_name = kExpert0 + "up_proj.weight";
    const TensorBinding* up = src.find(exp_name);
    CHECK(up != nullptr);
    if (up != nullptr) {
        std::vector<uint8_t> got;
        CHECK(src.stream(*up, got, err));
        const std::vector<uint8_t> want = pattern(kExpert0 + "up_proj", got.size());
        CHECK(got.size() == up->nbytes);
        CHECK(got == want);
    }
    const TensorBinding* gs = src.find(kExpert0 + "up_proj.weight_scale_2");
    CHECK(gs != nullptr && gs->dtype == Dtype::F32 && gs->nbytes == 4);
    if (gs != nullptr) {
        float raw = 0.0f;
        CHECK(src.stream(*gs, &raw, 4, err));
        CHECK(std::fabs(raw - 0.25f) < 1e-6f);
        float canon = 0.0f;
        CHECK(moengine::safetensors::canonicalize_global_scale(raw, gs->global_scale_is_inverted, canon, err));
        CHECK(std::fabs(canon - 0.25f) < 1e-6f);
    }
    {   // a buffer of the wrong size is refused before any read
        std::vector<uint8_t> small(2);
        CHECK(!src.stream(*up, small.data(), 2, err));
    }
    {   // the head streams from the second shard
        std::vector<uint8_t> got;
        CHECK(src.stream(*head, got, err));
        CHECK(got == pattern("head", got.size()));
    }
}

// ---- MXFP8: E4M3 codes, one E8M0 exponent per 32 values, in both config spellings

SynthTensor mxfp8_module(std::vector<SynthTensor>& out, const std::string& mod, const std::string& proj, int64_t rows,
                         int64_t cols) {
    out.push_back({mod + proj + ".weight", "F8_E4M3", {rows, cols}, pattern(mod + proj, static_cast<size_t>(rows * cols))});
    out.push_back({mod + proj + ".weight_scale", "F8_E8M0", {rows, cols / 32},
                   pattern(mod + proj + ".e8m0", static_cast<size_t>(rows * cols / 32))});
    return out.back();
}

void test_mxfp8(const fs::path& root) {
    const std::string layer = kModel + "layers.0.mlp.experts.2.";
    // (a) compressed-tensors spelling
    {
        const fs::path dir = root / "mxfp8_ct";
        fs::create_directories(dir);
        write_text(dir / "config.json", R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"compressed-tensors",
            "ignore":["lm_head"],"config_groups":{"group_0":{"weights":{"num_bits":8,"type":"float","scale_type":"e8m0"}}}}})");
        std::vector<SynthTensor> t;
        mxfp8_module(t, layer, "gate_proj", 512, 2048);
        t.push_back({layer + "gate_proj.weight_shape", "I32", {2}, {0x00, 0x02, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00}});
        write_safetensors(dir / "model.safetensors", t);

        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        if (!err.empty()) std::fprintf(stderr, "  mxfp8_ct bind: %s\n", err.c_str());
        CHECK(src.schema() == QuantSchema::Mxfp8);
        CHECK(std::string(src.schema_name()) == "mxfp8");
        const TensorBinding* w = src.find(layer + "gate_proj.weight");
        CHECK(w != nullptr && w->kind == ModuleWeightKind::Mxfp8);
        CHECK(w != nullptr && w->group_size == 32);
        CHECK(w != nullptr && w->dtype == Dtype::F8_E4M3);
        const TensorBinding* s = src.find(layer + "gate_proj.weight_scale");
        CHECK(s != nullptr && s->dtype == Dtype::F8_E8M0 && s->is_scale);
        if (w != nullptr) {
            std::vector<uint8_t> got;
            CHECK(src.stream(*w, got, err));
            CHECK(got == pattern(layer + "gate_proj", got.size()));
        }
        CHECK(has(src.summary(), "mxfp8"));
    }
    // (b) ModelOpt hf_quant_config.json spelling
    {
        const fs::path dir = root / "mxfp8_modelopt";
        fs::create_directories(dir);
        write_text(dir / "config.json", R"({"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40})");
        write_text(dir / "hf_quant_config.json",
                   R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"MXFP8","exclude_modules":["lm_head"]}})");
        std::vector<SynthTensor> t;
        mxfp8_module(t, layer, "down_proj", 2048, 512);
        t.push_back({"lm_head.weight", "BF16", {64, 2048}, pattern("head", 64 * 2048 * 2)});
        write_safetensors(dir / "model.safetensors", t);

        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        CHECK(src.schema() == QuantSchema::Mxfp8);
        CHECK(src.config().group_size == 32);
        const TensorBinding* w = src.find(layer + "down_proj.weight");
        CHECK(w != nullptr && w->kind == ModuleWeightKind::Mxfp8);
        CHECK(w != nullptr && w->global_scale.empty());   // MXFP8 has no per-tensor global scale
        const TensorBinding* head = src.find("lm_head.weight");
        CHECK(head != nullptr && head->kind == ModuleWeightKind::DenseBF16);
    }
}

// ---- zero silent re-quantization: every storage that does not match the schema fails by name

void test_no_silent_requantization(const fs::path& root) {
    auto dir_of = [&](const std::string& name, const std::string& config, const std::string& quant,
                      const std::vector<SynthTensor>& tensors) {
        const fs::path dir = root / name;
        fs::create_directories(dir);
        write_text(dir / "config.json", config);
        if (!quant.empty()) write_text(dir / "hf_quant_config.json", quant);
        write_safetensors(dir / "model.safetensors", tensors);
        return dir;
    };

    // (a) an MXFP8 checkpoint is MXFP8 - never read as NVFP4 (its codes are FP8, its scales exponents)
    {
        const fs::path dir = root / "mxfp8_ct";
        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        CHECK(src.schema() != QuantSchema::ModelOptNvfp4);
        const TensorBinding* w = src.find(kModel + "layers.0.mlp.experts.2.gate_proj.weight");
        CHECK(w != nullptr && w->kind == ModuleWeightKind::Mxfp8);
        CHECK(w != nullptr && w->kind != ModuleWeightKind::Nvfp4);
    }
    // (b) NVFP4 declared, FP8 codes stored: refused, not read as FP4
    {
        const std::vector<SynthTensor> t{
            {kExpert0 + "gate_proj.weight", "F8_E4M3", {512, 2048}, pattern("w", 512 * 2048)},
            {kExpert0 + "gate_proj.weight_scale", "F8_E4M3", {512, 128}, pattern("s", 512 * 128)},
            {kExpert0 + "gate_proj.weight_scale_2", "F32", {}, f32_bytes(0.5f)},
        };
        const fs::path dir = dir_of("nvfp4_mismatch", R"({"model_type":"qwen4_moe"})",
                                    R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"NVFP4"}})", t);
        SafetensorsSource src;
        std::string err;
        CHECK(!src.open_and_bind(dir.string(), err));
        CHECK(has(err, "expected U8"));
        CHECK(has(err, "gate_proj.weight"));
    }
    // (c) NVFP4 with a 32-value grouping: the FP4 block is 16, so this is another format
    {
        const std::vector<SynthTensor> t{
            {kExpert0 + "gate_proj.weight", "U8", {512, 1024}, pattern("w", 512 * 2048 / 2)},
            {kExpert0 + "gate_proj.weight_scale", "F8_E4M3", {512, 64}, pattern("s", 512 * 64)},
            {kExpert0 + "gate_proj.weight_scale_2", "F32", {}, f32_bytes(0.5f)},
        };
        const fs::path dir = dir_of("nvfp4_group32", R"({"model_type":"qwen4_moe"})",
                                    R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"NVFP4","group_size":32}})", t);
        SafetensorsSource src;
        std::string err;
        CHECK(!src.open_and_bind(dir.string(), err));
        CHECK(has(err, "group_size 32"));
    }
    // (d) MXFP8 declared, a per-tensor F32 scale stored: refused (no exponent means no MX block)
    {
        const std::vector<SynthTensor> t{
            {kExpert0 + "gate_proj.weight", "F8_E4M3", {512, 2048}, pattern("w", 512 * 2048)},
            {kExpert0 + "gate_proj.weight_scale", "F32", {1}, f32_bytes(0.25f)},
        };
        const fs::path dir = dir_of("mxfp8_f32_scale", R"({"model_type":"qwen4_moe"})",
                                    R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"MXFP8"}})", t);
        SafetensorsSource src;
        std::string err;
        CHECK(!src.open_and_bind(dir.string(), err));
        CHECK(has(err, "F8_E8M0"));
    }
    // (e) an unquantized checkpoint that carries scale tensors: its codes would be read as floats
    {
        const std::vector<SynthTensor> t{
            {kExpert0 + "gate_proj.weight", "BF16", {512, 2048}, pattern("w", 512 * 2048 * 2)},
            {kExpert0 + "gate_proj.weight_scale", "F32", {1}, f32_bytes(0.25f)},
        };
        const fs::path dir = dir_of("bf16_with_scale", R"({"model_type":"qwen4_moe"})", "", t);
        SafetensorsSource src;
        std::string err;
        CHECK(!src.open_and_bind(dir.string(), err));
        CHECK(has(err, "declares no quantization"));
    }
    // (f) a quantization method this engine has no kernels for
    {
        const std::vector<SynthTensor> t{
            {kExpert0 + "gate_proj.weight", "BF16", {512, 2048}, pattern("w", 512 * 2048 * 2)},
        };
        const fs::path dir = dir_of("unknown_method", R"({"model_type":"qwen4_moe"})",
                                    R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"INT4_AWQ"}})", t);
        SafetensorsSource src;
        std::string err;
        CHECK(!src.open_and_bind(dir.string(), err));
        CHECK(has(err, "unsupported"));
    }
    // (g) an unknown tensor name whose scale is present: the scale cannot be attributed, so the bind is refused
    {
        const std::vector<SynthTensor> t{
            {kModel + "layers.0.weird_proj.weight", "U8", {512, 1024}, pattern("w", 512 * 2048 / 2)},
            {kModel + "layers.0.weird_proj.weight_scale", "F8_E4M3", {512, 128}, pattern("s", 512 * 128)},
            {kModel + "layers.0.weird_proj.weight_scale_2", "F32", {}, f32_bytes(0.5f)},
        };
        const fs::path dir = dir_of("unknown_module_scale", R"({"model_type":"qwen4_moe"})",
                                    R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"NVFP4"}})", t);
        SafetensorsSource src;
        std::string err;
        CHECK(!src.open_and_bind(dir.string(), err));
        CHECK(has(err, "no role"));
        CHECK(has(err, "weird_proj"));
    }
    // (h) an unknown tensor name on its own is reported (the start warns), never dropped and never guessed at
    {
        const std::vector<SynthTensor> t{
            {kModel + "layers.0.weird_proj.weight", "BF16", {512, 2048}, pattern("w", 512 * 2048 * 2)},
            {kModel + "layers.0.self_attn.q_proj.weight", "F8_E4M3", {512, 2048}, pattern("q", 512 * 2048)},
            {kModel + "layers.0.self_attn.q_proj.weight_scale", "F8_E8M0", {512, 64}, pattern("qs", 512 * 64)},
        };
        const fs::path dir = dir_of("unknown_weight", R"({"model_type":"qwen4_moe"})",
                                    R"({"producer":{"name":"modelopt"},"quantization":{"quant_algo":"MXFP8"}})", t);
        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind(dir.string(), err));
        CHECK(src.unmapped().size() == 1);
        CHECK(src.unmapped().size() == 1 && src.unmapped()[0] == kModel + "layers.0.weird_proj.weight");
        CHECK(src.find(kModel + "layers.0.weird_proj.weight") != nullptr);
        const TensorBinding* q = src.find(kModel + "layers.0.self_attn.q_proj.weight");
        CHECK(q != nullptr && q->kind == ModuleWeightKind::Mxfp8);
        CHECK(has(src.summary(), "unmapped"));
    }
}

// ---- detection: a checkpoint directory, not a .basalt pack

void test_detection(const fs::path& root) {
    const fs::path dir = root / "modelopt_nvfp4";
    CHECK(moengine::safetensors::is_safetensors_checkpoint(dir.string()));

    {   // a .basalt pack is a file: never mistaken for a checkpoint
        const fs::path pack = root / "MODEL.basalt";
        write_text(pack, "BASALT");
        CHECK(!moengine::safetensors::is_safetensors_checkpoint(pack.string()));
    }
    {   // a directory without a config.json is not a checkpoint (a bare folder of weights is not opened silently)
        const fs::path d = root / "no_config";
        fs::create_directories(d);
        write_safetensors(d / "model.safetensors", {{"x.weight", "BF16", {1}, {0, 0}}});
        CHECK(!moengine::safetensors::is_safetensors_checkpoint(d.string()));
    }
    {   // a missing path
        CHECK(!moengine::safetensors::is_safetensors_checkpoint((root / "does_not_exist").string()));
    }
    {   // one shard may be opened by its own path; the sources still resolve from its directory
        SafetensorsSource src;
        std::string err;
        CHECK(src.open_and_bind((dir / "model-00002-of-00002.safetensors").string(), err));
        CHECK(src.schema() == QuantSchema::ModelOptNvfp4);
        CHECK(src.find(kModel + "embed_tokens.weight") != nullptr);
        CHECK(src.find(kExpert0 + "gate_proj.weight") == nullptr);   // that shard was not opened
    }
}

}  // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "moengine_qwen4exp_safetensors_source_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    test_name_mapping();
    test_modelopt_nvfp4(tmp);
    test_mxfp8(tmp);
    test_no_silent_requantization(tmp);
    test_detection(tmp);

    fs::remove_all(tmp, ec);
    if (g_fail != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("qwen4exp_safetensors_source_test: ok\n");
    return 0;
}
