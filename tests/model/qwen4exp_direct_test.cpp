#include <chrono>
// tests/model/qwen4exp_direct_test.cpp - CPU-only verification of the direct Hugging Face loader's first half: the
// config.json -> `qwen4exp.*` metadata translation (geometry, validation, the n-gram hash constants and the checkpoint's
// own tensors taking precedence) and the tokenizer translation (tokenizer.json -> the pack's four files, the ids the CLI
// resolves its flags from).
#include "moengine/kernels/f16_bits.hpp"
#include "moengine/models/qwen4exp/load/direct_dense.hpp"
#include "moengine/models/qwen4exp/load/direct_experts.hpp"
#include "moengine/models/qwen4exp/load/direct_meta.hpp"
#include "moengine/models/qwen4exp/load/direct_ple.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "moengine/safetensors/virtual_pack.hpp"
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using moengine::MetaType;
using moengine::MetaValue;
using namespace moengine::models::qwen4exp::load;
using moengine::safetensors::kTokenByte;
using moengine::safetensors::kTokenControl;
using moengine::safetensors::kTokenNormal;
using moengine::safetensors::kTokenUnused;
using moengine::safetensors::kTokenUserDefined;
using moengine::safetensors::bf16_to_f32;
using moengine::safetensors::f32_to_bf16;
using moengine::safetensors::q8_0_encode;
using moengine::safetensors::TokenizerSections;
using moengine::safetensors::TokenizerSpec;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

// Qwen4-35B-A3B's text config, as transformers and the released checkpoints spell it.
const char* kA3b = R"({"model_type": "qwen4_moe",
  "text_config": {
    "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
    "num_key_value_heads": 2, "head_dim": 256, "rms_norm_eps": 1e-06, "hidden_act": "silu",
    "max_position_embeddings": 1048576, "vocab_size": 248320, "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 32, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
    "num_experts_per_tok": 10, "num_experts": 512, "norm_topk_prob": true, "hc_count": 4, "hc_lowrank": 256,
    "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 20000000,
    "make_ngram_vocab_size_divisible_by": 128, "seed": 1234, "split_ngram_parts": 512,
    "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_budget": 2048,
    "indexer_compress_ratio": 4, "output_gate_type": "silu", "eos_token_id": 248044,
    "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "ple_layer_ids": [2]
  },
  "image_token_id": 248056
})";

int64_t as_int(const std::map<std::string, MetaValue>& kv, const std::string& key) {
    auto it = kv.find(key);
    return it == kv.end() ? -1 : (int64_t) it->second.u;
}

void test_meta() {
    DirectMeta m;
    std::string err;
    CHECK(m.from_json(kA3b, err));
    if (!err.empty()) std::fprintf(stderr, "  meta: %s\n", err.c_str());
    // the config's own list has four entries for forty layers: the interval rule fills a real one, so use the defaults
    CHECK(m.kinds.size() == 40);
    CHECK(m.hidden == 2048 && m.layers == 40 && m.heads == 16 && m.kv_heads == 2 && m.head_dim == 256);
    CHECK(m.experts == 512 && m.used == 10 && m.moe_ff == 512 && m.shared_ff == 512);
    CHECK(m.gdn_k_heads == 16 && m.gdn_v_heads == 32 && m.gdn_k_dim == 128);
    CHECK(m.hc == 4 && m.hc_lr == 256 && m.idx_dim == 128 && m.rope_dim == 64 && m.rope_theta == 10000000.0);
    CHECK(m.ple_layers.size() == 1 && m.ple_layers[0] == 1);   // the config's 1-based 2 -> the second layer
    CHECK(m.ple_head_dim() == 128 && m.ple_heads() == 16);
    CHECK(m.eos_token_id == 248044 && m.image_token_id == 248056);
    CHECK(m.gdn_conv_channels() == 2 * 16 * 128 + 32 * 128);
    CHECK(m.q_rows() == 16 * 2 * 256 && m.kv_rows() == 2 * 256 && m.idx_rows() == 5 * 128);
    CHECK(m.qsa_layers() == 10);   // every fourth layer
    CHECK(m.validate().empty());
    // the expert blob: two gate/up matrices and one down, each 36 bytes a 64 values, plus the 16-byte scale tail
    CHECK(m.expert_blob_bytes() == 2 * 512 * (2048 / 64 * 36) + 2048 * (512 / 64 * 36) + 16);

    std::map<std::string, MetaValue> kv;
    m.gguf_kv(kv);
    CHECK(kv["general.architecture"].s == "qwen4exp");
    CHECK(as_int(kv, "qwen4exp.block_count") == 40);
    CHECK(as_int(kv, "qwen4exp.context_length") == 1048576);
    DirectMeta wide = m;
    wide.context = 3000000000LL;
    std::map<std::string, MetaValue> wide_kv;
    wide.gguf_kv(wide_kv);
    CHECK(as_int(wide_kv, "qwen4exp.context_length") == 3000000000LL);
    CHECK(as_int(kv, "qwen4exp.embedding_length") == 2048);
    CHECK(as_int(kv, "qwen4exp.attention.head_count") == 16);
    CHECK(as_int(kv, "qwen4exp.attention.head_count_kv") == 2);
    CHECK(as_int(kv, "qwen4exp.ssm.group_count") == 16);
    CHECK(as_int(kv, "qwen4exp.ssm.time_step_rank") == 32);
    CHECK(as_int(kv, "qwen4exp.ssm.conv_kernel") == 4);
    CHECK(as_int(kv, "qwen4exp.ssm.inner_size") == 32 * 128);
    CHECK(as_int(kv, "qwen4exp.expert_count") == 512);
    CHECK(as_int(kv, "qwen4exp.expert_used_count") == 10);
    CHECK(as_int(kv, "qwen4exp.expert_feed_forward_length") == 512);
    CHECK(as_int(kv, "qwen4exp.expert_weights_norm") == 1);
    CHECK(as_int(kv, "qwen4exp.full_attention_interval") == 4);
    CHECK(as_int(kv, "qwen4exp.embedding_length_per_layer_input") == 128);
    CHECK(as_int(kv, "qwen4exp.ple.eos_token_id") == 248044);
    CHECK(kv["qwen4exp.ssm.output_gate_activation"].s == "silu");
    const MetaValue& mult = kv["qwen4exp.ple.layer_multipliers"];
    CHECK(mult.type == MetaType::ARRAY && mult.items.size() == 3);
    const MetaValue& vocab = kv["qwen4exp.ple.head_vocab_sizes"];
    CHECK(vocab.type == MetaType::ARRAY && vocab.items.size() == 16);
    // the artifact's constants, transcribed in ngram.hpp: this is the hash the released model hashes with
    CHECK(mult.items[0].u == 23703573157769ull);
    CHECK(mult.items[1].u == 20109073645365ull);
    CHECK(mult.items[2].u == 8052911324071ull);
    CHECK(vocab.items[0].u == 20000003ull);
    CHECK(vocab.items[1].u == 20000023ull);
    // every head's vocabulary is the next prime, so the offsets are their running sum
    const MetaValue& offs = kv["qwen4exp.ple.head_offsets"];
    uint64_t running = 0;
    for (size_t i = 0; i < offs.items.size(); ++i) {
        CHECK(offs.items[i].u == running);
        running += vocab.items[i].u;
    }
    CHECK(offs.items.size() == 16);

    // the checkpoint's own tensors, cross-checked: the same constants are adopted, a different one is refused
    PleHash own;
    own.multipliers = {mult.items[0].u, mult.items[1].u, mult.items[2].u};
    for (const MetaValue& v : vocab.items) own.vocab_sizes.push_back(v.u);
    for (const MetaValue& v : offs.items) own.offsets.push_back(v.u);
    CHECK(m.adopt_ple_hash(0, own, err));
    CHECK(m.ple_hash_adopted());
    PleHash wrong = own;
    wrong.multipliers[1] += 1;
    CHECK(!m.adopt_ple_hash(0, wrong, err));
    CHECK(err.find("layer_multipliers[1]") != std::string::npos);

    // the rows: the heads' vocabularies padded to the divisor
    uint64_t total = 0;
    for (uint64_t v : own.vocab_sizes) total += v;
    const int64_t rows = (int64_t) ((total + 127) / 128 * 128);
    CHECK(m.ple_rows(0) == rows);

    // a config the engine cannot run is refused with the reason, not silently reshaped
    DirectMeta bad;
    CHECK(bad.from_json(R"({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text",
        "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 256, "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 512,
        "hc_lowrank": 384}})", err));
    CHECK(!bad.validate().empty());                 // hc_lowrank 320 with the a3b widths is no built shape
    CHECK(bad.validate().find("built shapes") != std::string::npos);
}

void test_tokenizer(const fs::path& dir) {
    fs::create_directories(dir);
    // a byte-level BPE with three merges, one control literal and one user-defined added token
    write_text(dir / "tokenizer.json", R"({"added_tokens": [
        {"id": 8, "content": "<|im_start|>", "special": true},
        {"id": 9, "content": "<|im_end|>", "special": true},
        {"id": 10, "content": "<tool>", "special": false}],
      "model": {"type": "BPE", "ignore_merges": false,
        "vocab": {"a": 0, "\u0120b": 1, "ab": 2, "c": 3, "abc": 4, "<0x00>": 5, "\u0120": 6, "\n": 7},
        "merges": ["a b", ["a", "b"]]},
      "pre_tokenizer": {"type": "Sequence", "pretokenizers": []},
      "post_processor": {"type": "ByteLevel"}})");
    write_text(dir / "tokenizer_config.json",
               R"({"eos_token": "<|im_end|>", "bos_token": null, "pad_token": "<|im_end|>", "add_bos_token": false,
                   "chat_template": "{% for m in messages %}{{ m.role }}{% endfor %}"})");

    TokenizerSections tok;
    std::string err;
    TokenizerSpec spec;
    spec.vocab_size = 16;
    spec.eos_hint = 248044;
    spec.pre = "qwen35";
    spec.pre_ignore_merges = "qwen4";
    CHECK(tok.load(dir.string(), spec, err));
    if (!err.empty()) std::fprintf(stderr, "  tokenizer: %s\n", err.c_str());
    CHECK(tok.tokens.size() == 16);
    CHECK(tok.tokens[2] == "ab" && tok.tokens[8] == "<|im_start|>" && tok.tokens[10] == "<tool>");
    CHECK(tok.token_types[2] == kTokenNormal);
    CHECK(tok.token_types[8] == kTokenControl);
    CHECK(tok.token_types[10] == kTokenUserDefined);
    CHECK(tok.tokens[11] == "[PAD11]" && tok.token_types[11] == kTokenUnused);
    CHECK(tok.merges.size() == 2 && tok.merges[0] == "a b");
    CHECK(tok.eos == 9 && tok.pad == 9 && tok.bos < 0);
    CHECK(tok.pre == "qwen35");
    CHECK(tok.chat_template.find("m.role") != std::string::npos);
    // the four section texts the engine reads
    CHECK(tok.vocab_json.starts_with('{') && tok.vocab_json.find("\"ab\":2") != std::string::npos);
    CHECK(tok.merges_txt == "a b\na b");
    CHECK(tok.token_type_json.starts_with("[1,1,1,1,1,1,1,1,3,3,4,5"));
    CHECK(tok.tokenizer_config_json.find("\"pre\": \"qwen35\"") != std::string::npos);
    CHECK(tok.tokenizer_config_json.find("\"special_ids\": [8, 9, 10") != std::string::npos);

    std::map<std::string, MetaValue> kv;
    tok.metadata(kv);
    CHECK(kv["tokenizer.ggml.model"].s == "gpt2");
    CHECK(kv["tokenizer.ggml.tokens"].items.size() == 16);
    CHECK(kv["tokenizer.ggml.tokens"].items[8].s == "<|im_start|>");
    CHECK(kv["tokenizer.ggml.eos_token_id"].u == 9);
    CHECK(kv["tokenizer.ggml.add_bos_token"].u == 0);

    // ignore_merges names the other pre-tokenizer (the tiktoken-encoded checkpoints)
    write_text(dir / "tokenizer.json", R"({"model": {"type": "BPE", "ignore_merges": true,
        "vocab": {"a": 0}, "merges": []}})");
    spec.vocab_size = 2;
    spec.eos_hint = -1;
    CHECK(tok.load(dir.string(), spec, err));
    CHECK(tok.pre == "qwen4");
    CHECK(tok.eos < 0);
}

// ---- the dense reader's transforms and encoders (an independent decoder is the oracle)
struct SynthTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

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

void test_dense_helpers() {
    // the GDN head order: 48 value heads over 16 key heads, value head j takes key head j % 16, ratio j / 16
    CHECK(gdn_block_source(0, 48, 16) == 0);
    CHECK(gdn_block_source(1, 48, 16) == 3);
    CHECK(gdn_block_source(15, 48, 16) == 45);
    CHECK(gdn_block_source(16, 48, 16) == 1);
    CHECK(gdn_block_source(47, 48, 16) == 47);
    // the table order: identity below the q and k channels, then whole 128-value head blocks
    const int64_t first = 2 * 16 * 128;
    CHECK(gdn_index(0, first, 48, 16, 128) == 0);
    CHECK(gdn_index(first - 1, first, 48, 16, 128) == first - 1);
    CHECK(gdn_index(first, first, 48, 16, 128) == first);                 // block 0 -> head 0
    CHECK(gdn_index(first + 128, first, 48, 16, 128) == first + 3 * 128);  // block 1 -> head 3
    CHECK(gdn_index(first + 15 * 128, first, 48, 16, 128) == first + 45 * 128);

    std::vector<float> x = {1.0f, -2.0f, 0.5f};
    apply_norm_plus_one(x.data(), 3);
    CHECK(x[0] == 2.0f && x[1] == -1.0f && x[2] == 1.5f);
    std::vector<float> y(3);
    apply_neg_exp(x.data(), y.data(), 3);
    CHECK(std::fabs(y[0] + std::exp(2.0)) < 1e-6);
    CHECK(y[0] == (float) (-std::exp((double) x[0])));   // f64, rounded once

    // Q6_K: 256 values of a known ramp, decoded back from the block's own scales and codes
    std::vector<float> v(256);
    for (int i = 0; i < 256; ++i) v[(size_t) i] = (float) ((i % 37) - 18) * 0.125f;
    std::vector<uint8_t> block(210);
    encode_q6_k(v.data(), 256, block.data());
    CHECK(direct_form_bytes(DirectForm::Q6_K, 256) == 210);
    const uint16_t d16 = (uint16_t) (block[208] | (block[209] << 8));
    const float d = moengine::kernels::f32_from_f16(d16);
    const int8_t* sc = (const int8_t*) (block.data() + 192);
    double worst = 0.0;
    for (int i = 0; i < 256; ++i) {
        // the block's own layout, read back independently: two 128-value halves, four 32-value runs a half
        const int h = i / 128, r = i % 128, m = r % 32;
        const uint8_t qh = block[128 + h * 32 + m];
        int q;
        if (r < 32) q = (block[h * 64 + m] & 15) | (((qh >> 0) & 3) << 4);
        else if (r < 64) q = (block[h * 64 + 32 + m] & 15) | (((qh >> 2) & 3) << 4);
        else if (r < 96) q = (block[h * 64 + m] >> 4) | (((qh >> 4) & 3) << 4);
        else q = (block[h * 64 + 32 + m] >> 4) | (((qh >> 6) & 3) << 4);
        const double got = (double) d * (double) sc[i / 16] * (double) (q - 32);
        worst = std::max(worst, std::fabs(got - (double) v[(size_t) i]));
    }
    // a Q6_K block resolves 16-value groups to within a step of their own scale
    CHECK(worst < 0.35);

    // Q8_0: 64 values, decoded back as d * q
    std::vector<float> w(64);
    for (int i = 0; i < 64; ++i) w[(size_t) i] = (float) (i - 32) * 0.25f;
    std::vector<uint8_t> q8(68);
    q8_0_encode(w.data(), 64, q8.data());
    CHECK(direct_form_bytes(DirectForm::Q8_0, 64) == 68);
    double worst8 = 0.0;
    for (int b = 0; b < 2; ++b) {
        const uint16_t dh = (uint16_t) (q8[(size_t) b * 34] | (q8[(size_t) b * 34 + 1] << 8));
        const float db = moengine::kernels::f32_from_f16(dh);
        CHECK(db > 0.0f);
        for (int i = 0; i < 32; ++i) {
            const int8_t c = (int8_t) q8[(size_t) b * 34 + 2 + (size_t) i];
            worst8 = std::max(worst8, std::fabs((double) db * (double) c - (double) w[(size_t) (b * 32 + i)]));
        }
    }
    // a block resolves its values to within one step of its own f16 scale
    CHECK(worst8 <= 2.0 * 0.0625);

    // the expert blob and its layout
    DirectMeta m;
    std::string err;
    CHECK(m.from_json(kA3b, err));
    const uint64_t row_h = 2048 / 64 * 36, row_f = 512 / 64 * 36;
    CHECK(direct_expert_blob_bytes(m) == 2 * 512 * row_h + 2048 * row_f + 16);
    CHECK(direct_expert_arena_bytes(m) == (uint64_t) 40 * 512 * direct_expert_blob_bytes(m) + direct_expert_blob_bytes(m));
    const std::vector<uint64_t> bounds = direct_expert_layer_bounds(m);
    CHECK(bounds.size() == 41 && bounds[1] == (uint64_t) 512 * direct_expert_blob_bytes(m));
    const std::string layout = direct_expert_layout_text(m);
    CHECK(layout.starts_with("# experts v6:"));
    CHECK(layout.find("\n0 40 40 0 " + std::to_string(direct_expert_blob_bytes(m))) != std::string::npos);
    CHECK(layout.find("\n39 40 40 " + std::to_string((uint64_t) 39 * 512 * direct_expert_blob_bytes(m))) != std::string::npos);
}

// ---- the n-gram table out of two shards: every row against the values the fixture wrote
void test_ple(const fs::path& dir) {
    fs::create_directories(dir);
    // the same model with a two-shard n-gram table, which is what the fixture writes
    std::string cfg = kA3b;
    const std::string parts = "\"split_ngram_parts\": 512";
    cfg.replace(cfg.find(parts), parts.size(), "\"split_ngram_parts\": 2");
    write_text(dir / "config.json", cfg);
    const int64_t hd = 128, rows_per_shard = 8;
    std::vector<SynthTensor> tensors;
    std::vector<float> want((size_t) (2 * rows_per_shard * hd));
    for (int s = 0; s < 2; ++s) {
        SynthTensor t;
        t.name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
        t.dtype = "BF16";
        t.shape = {rows_per_shard, hd};
        t.bytes.resize((size_t) (rows_per_shard * hd * 2));
        for (int64_t r = 0; r < rows_per_shard; ++r)
            for (int64_t c = 0; c < hd; ++c) {
                const uint16_t h = f32_to_bf16((float) (s * 1000 + r * 100 + c) * 0.001f);
                // the oracle is the value the stored BF16 stands for, not the float the fixture started from
                want[(size_t) ((s * rows_per_shard + r) * hd + c)] = bf16_to_f32(h);
                std::memcpy(t.bytes.data() + (size_t) ((r * hd + c) * 2), &h, 2);
            }
        tensors.push_back(std::move(t));
    }
    write_safetensors(dir / "model.safetensors", tensors);

    SafetensorsSource src;
    std::string err;
    CHECK(src.open_and_bind(dir.string(), err));
    DirectMeta meta;
    CHECK(meta.from_json(cfg, err));
    DirectPle ple;
    DirectPleOptions opts;
    opts.cache_rows = 8;
    const bool ple_ok = ple.open(src, meta, opts, err);
    if (!ple_ok) std::fprintf(stderr, "  ple open: %s\n", err.c_str());
    CHECK(ple_ok);
    if (!err.empty()) std::fprintf(stderr, "  ple: %s\n", err.c_str());
    CHECK(ple.rows() == 16 && ple.head_dim() == 128);
    CHECK(std::string(ple.format()) == "BF16");
    std::vector<float> row((size_t) hd);
    ple.read_row(13, row.data());
    for (int64_t c = 0; c < hd; ++c) CHECK(row[(size_t) c] == want[(size_t) (13 * hd + c)]);
    // a token's sixteen rows, head-slowest
    uint32_t rows16[16];
    for (int h = 0; h < 16; ++h) rows16[h] = (uint32_t) (h % 16);
    std::vector<float> token(16 * 128);
    ple.gather(rows16, token.data());
    for (int h = 0; h < 16; ++h)
        for (int64_t c = 0; c < hd; ++c)
            CHECK(token[(size_t) (h * 128 + c)] == want[(size_t) ((h % 16) * hd + c)]);
    // the cache is bounded and still answers correctly after eviction
    for (uint32_t r = 0; r < 16; ++r) ple.read_row(r, row.data());
    CHECK(ple.cache_rows() == 8);
    ple.read_row(3, row.data());
    for (int64_t c = 0; c < hd; ++c) CHECK(row[(size_t) c] == want[(size_t) (3 * hd + c)]);
    CHECK(ple.io_report().find("ple io:") == 0);
}

}  // namespace

int main() {
    test_meta();
    fs::path root = fs::temp_directory_path() / ("moengine_qwen4exp_direct_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::remove_all(root, ec);
    test_tokenizer(root / "tok");
    test_dense_helpers();
    test_ple(root / "ple");
    if (g_fail == 0) std::printf("qwen4exp direct loader: OK\n");
    return g_fail == 0 ? 0 : 1;
}
