// tests/models/hy4flash/hy4flash_direct_test.cpp - CPU-only verification of Hy4Meta, exact NumPy PCG64 Engram
// multipliers, pretok_hy4, direct .safetensors checkpoint loading, NVFP4 expert repacking, and native BF16 Engram reads.
#include "moengine/models/hy4flash/direct_checkpoint.hpp"
#include "moengine/models/hy4flash/meta.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "models/hy4flash/engram.hpp"
#include "models/hy4flash/pretok_hy4.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace hy4 = moengine::models::hy4flash;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        if (!(c)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
            ++g_fail;                                                 \
        }                                                             \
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

void test_pcg64_engram_multipliers() {
    // Ground-truth values verified directly against NumPy 2.5.5:
    //   bound = (INT64_MAX // 120000) // 2
    //   np.random.default_rng(0 + 10007 * layer_id).integers(0, bound, size=3, dtype=np.int64) * 2 + 1
    struct Expect {
        int layer;
        int64_t v[3];
    };
    const Expect cases[] = {
        {2,  {63177318254439ll, 30634130993975ll, 18701456074853ll}},
        {12, {15018292899955ll, 34523762699959ll, 65435530563875ll}},
        {22, {56323943232565ll, 16618036403895ll, 43221167182131ll}},
        {32, {22482354630879ll, 12924468900031ll, 17346636404993ll}},
    };
    for (const auto& c : cases) {
        const auto got = hy4::draw_engram_multipliers(0, c.layer, 3, 120000);
        CHECK(got.size() == 3, "layer %d multiplier size", c.layer);
        for (int i = 0; i < 3; ++i) {
            CHECK(got[static_cast<size_t>(i)] == c.v[i],
                  "PCG64 layer %d idx %d: got %lld, expected %lld",
                  c.layer, i, (long long) got[static_cast<size_t>(i)], (long long) c.v[i]);
        }
    }
}

void test_pretok() {
    const std::string text = "Hello 12345 world! \xE4\xBD\xA0\xE5\xA5\xBD" "foo_bar\n\n  test";
    std::vector<size_t> ends;
    hy4::pretok_hy4(text.data(), text.size(), ends);
    CHECK(!ends.empty(), "pretok produced pieces");
    CHECK(ends.back() == text.size(), "pretok covers full text (%zu vs %zu)", ends.back(), text.size());
    size_t prev = 0;
    std::vector<std::string> pieces;
    for (size_t e : ends) {
        CHECK(e > prev && e <= text.size(), "monotonic piece bounds");
        pieces.push_back(text.substr(prev, e - prev));
        prev = e;
    }
    // Digits split in groups of 1..3 ("123", "45")
    bool saw_123 = false, saw_45 = false, saw_cjk = false;
    for (const auto& p : pieces) {
        if (p == "123") saw_123 = true;
        if (p == "45") saw_45 = true;
        if (p == "\xE4\xBD\xA0\xE5\xA5\xBD") saw_cjk = true;
    }
    CHECK(saw_123 && saw_45, "pretok splits digits 1..3");
    CHECK(saw_cjk, "pretok isolates CJK run");
}

void test_synthetic_direct_checkpoint(const fs::path& dir) {
    // Tiny valid 2-layer Hy4.1-flash synthetic checkpoint: layer 0 dense+sparse MLA, layer 1 LatentMoE (32 experts)+SWA+Engram (1-indexed id 2).
    {
        std::ofstream c(dir / "config.json");
        c << R"({
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "dfly_block_size": 8,
            "dfly_num_hidden_layers": 1,
            "dfly_target_kv_layers": [0],
            "dfly_target_index_layer": [0],
            "dfly_mask_token_id": 10,
            "dfly_mtp_fusion": "fuse012",
            "dfly_enable_logit_correction": true,
            "dfly_enable_confidence_head": true,
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "group_size": 16,
                "four_over_six": false,
                "kv_scale_policy": "forbidden",
                "ignore": ["lm_head", "model.embed_tokens", "model.layers.0.mlp*", "model.layers.*.self_attn*"]
            },
            "text_config": {
                "model_type": "hy_v4_flash",
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "swa_num_attention_heads": 8,
                "q_lora_rank": 128,
                "kv_lora_rank": 64,
                "qk_nope_head_dim": 32,
                "qk_rope_head_dim": 64,
                "v_head_dim": 64,
                "sliding_window": 16,
                "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
                "mlp_layer_types": ["dense", "sparse"],
                "n_routed_experts": 32,
                "n_shared_experts": 1,
                "num_experts_per_tok": 4,
                "routed_expert_hidden_size": 128,
                "moe_intermediate_size": 128,
                "routed_scaling_factor": 3.998,
                "swiglu_limit": 10.0,
                "vocab_size": 256,
                "max_position_embeddings": 4096,
                "engram_layer_ids": [2],
                "engram_max_ngram_size": 3,
                "engram_n_head_per_ngram": 2,
                "engram_n_embed_per_ngram": 32,
                "engram_pad_id": 2,
                "engram_seed": 0,
                "engram_fp8_embedding": false,
                "engram_layer_head_vocab_sizes": {"2": [[17, 19], [23, 29]]}
            }
        })";
    }

    // Build synthetic NVFP4 experts (32 experts x 3 projections of 128x128) + Engram table (88 rows x 16 BF16) + lookup_table
    std::vector<SynthTensor> tensors;
    auto f32_b = [](float v) {
        std::vector<uint8_t> b(4);
        std::memcpy(b.data(), &v, 4);
        return b;
    };
    for (int e = 0; e < 32; ++e) {
        const std::string ep = "model.layers.1.mlp.experts." + std::to_string(e) + ".";
        for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
            tensors.push_back({ep + proj + ".weight", "U8", {128, 64}, std::vector<uint8_t>(128 * 64, static_cast<uint8_t>(0x21 + (e & 7)))});
            tensors.push_back({ep + proj + ".weight_scale", "F8_E4M3", {128, 8}, std::vector<uint8_t>(128 * 8, 0x38)});
            tensors.push_back({ep + proj + ".weight_scale_2", "F32", {}, f32_b(0.125f + 0.01f * e)});
        }
    }
    // Engram embedding table: 17+19+23+29 = 88 rows x 16 BF16 elements (32 B/row)
    std::vector<uint8_t> eg_bytes(88 * 16 * 2);
    for (int r = 0; r < 88; ++r) {
        for (int c = 0; c < 16; ++c) {
            const uint16_t h = moengine::safetensors::f32_to_bf16(static_cast<float>(r * 16 + c) * 0.01f);
            std::memcpy(eg_bytes.data() + (r * 16 + c) * 2, &h, 2);
        }
    }
    tensors.push_back({"model.layers.1.engram_layer.multi_head_embedding.embedding.weight", "BF16", {88, 16}, eg_bytes});

    std::vector<uint8_t> lt_bytes(256 * 4);
    for (int i = 0; i < 256; ++i) {
        const int32_t v = i % 128;
        std::memcpy(lt_bytes.data() + i * 4, &v, 4);
    }
    tensors.push_back({"model.layers.1.engram_layer.lookup_table", "I32", {256}, lt_bytes});
    write_safetensors(dir / "model.safetensors", tensors);

    hy4::Hy4Meta meta;
    std::string err;
    CHECK(meta.load(dir.string(), err), "meta.load: %s", err.c_str());
    CHECK(meta.validate().empty(), "meta.validate: %s", meta.validate().c_str());
    CHECK(meta.n_sparse_layers == 1 && meta.n_swa_layers == 1 && meta.n_moe_layers == 1, "layer counts");
    CHECK(meta.dfly.present && meta.dfly.block_size == 8 && meta.dfly.enable_logit_correction, "dfly meta");
    CHECK(moengine::safetensors::kv_quant_forbidden(meta.quant), "kv_scale_policy forbidden");

    const uint64_t arena_b = hy4::direct_expert_arena_bytes(meta);
    std::vector<uint8_t> arena(static_cast<size_t>(arena_b), 0);
    hy4::DirectOptions opts;
    opts.threads = 2;
    opts.expert_arena = arena.data();
    opts.expert_arena_bytes = arena_b;
    hy4::DirectCheckpoint ckpt;
    CHECK(ckpt.open(dir.string(), opts, err), "ckpt.open: %s", err.c_str());
    CHECK(ckpt.experts_report().experts == 32, "repacked 32 experts");

    // Verify EngramTables opens in native BF16 mode and returns exact BF16 bits
    hy4::EngramTables et;
    moengine::ngram::PleOpenOptions po;
    po.ram = false;
    po.max_inflight = 8;
    po.cache_rows = 64;
    CHECK(et.open(ckpt, po, err), "EngramTables::open: %s", err.c_str());
    CHECK(et.num_layers() == 1 && et.head_dim() == 16 && et.total_heads() == 4, "engram geometry");

    const int32_t toks[3] = {10, 20, 2};  // tok 2 is pad_id -> masked
    const int32_t prev[2] = {2, 2};
    std::vector<uint32_t> rows;
    std::vector<uint8_t> mask;
    et.compute_rows(0, toks, 3, 0, prev, rows, mask);
    CHECK(mask[0] == 1 && mask[1] == 1 && mask[2] == 0, "engram mask");
    std::vector<uint8_t> raw(rows.size() * 32, 0);
    auto tk = et.layer(0).reader.issue(rows.data(), rows.size(), raw.data());
    CHECK(et.layer(0).reader.collect(tk, err), "engram collect: %s", err.c_str());
    // Verify bit-exact BF16 row match for token 0 head 0
    const uint32_t r0 = rows[0];
    CHECK(r0 < 88, "valid row id %u", r0);
    CHECK(std::memcmp(raw.data(), eg_bytes.data() + static_cast<size_t>(r0) * 32, 32) == 0,
          "native BF16 Engram row bit-exact match");
    et.close();
}

}  // namespace

int main() {
    test_pcg64_engram_multipliers();
    test_pretok();
    const auto tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path dir = fs::temp_directory_path() / ("moengine_hy4flash_direct_" + tag);
    fs::create_directories(dir);
    test_synthetic_direct_checkpoint(dir);
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (g_fail == 0) {
        std::printf("hy4flash_direct_test: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "hy4flash_direct_test: %d FAILURES\n", g_fail);
    return 1;
}
