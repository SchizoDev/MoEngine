// tests/tekken_loader_test.cpp - Mistral-style params.json checkpoint probing, consolidated.safetensors.index.json
// shard indexing, and the tekken.json tokenizer loader.
#include "moengine/safetensors/checkpoint_probe.hpp"
#include "moengine/safetensors/virtual_pack.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace moengine;
using namespace moengine::safetensors;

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

/// One `.safetensors` file holding a single BF16 tensor of `rows` rows of `cols` values (zeros).
void write_shard(const fs::path& path, const std::string& name, int64_t rows, int64_t cols) {
    const uint64_t bytes = (uint64_t) rows * (uint64_t) cols * 2;
    const std::string hdr = "{\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(rows) + "," +
                            std::to_string(cols) + "],\"data_offsets\":[0," + std::to_string(bytes) + "]}}";
    std::ofstream out(path, std::ios::binary);
    const uint64_t hlen = hdr.size();
    for (int i = 0; i < 8; ++i) out.put((char) ((hlen >> (8 * i)) & 0xFF));
    out.write(hdr.data(), (std::streamsize) hdr.size());
    const std::vector<uint8_t> zeros((size_t) bytes, 0);
    out.write((const char*) zeros.data(), (std::streamsize) zeros.size());
}

void test_mistral_params_checkpoint(const fs::path& root) {
    const fs::path dir = root / "mistral";
    fs::create_directories(dir);
    write_text(dir / "params.json", "{}");
    CHECK(!is_mistral_params_checkpoint(dir.string()));       // params alone is not enough
    CHECK(!is_safetensors_checkpoint(dir.string()));         // no config.json

    write_text(dir / "consolidated.safetensors.index.json", R"({"weight_map": {}})");
    CHECK(is_mistral_params_checkpoint(dir.string()));
    fs::remove(dir / "consolidated.safetensors.index.json");

    write_text(dir / "model.safetensors.index.json", R"({"weight_map": {}})");
    CHECK(is_mistral_params_checkpoint(dir.string()));
    fs::remove(dir / "model.safetensors.index.json");

    write_shard(dir / "consolidated-00001-of-00002.safetensors", "a", 1, 1);
    CHECK(is_mistral_params_checkpoint(dir.string()));
    CHECK(!is_safetensors_checkpoint(dir.string()));

    fs::remove(dir / "params.json");
    CHECK(!is_mistral_params_checkpoint(dir.string()));
    write_text(dir / "config.json", "{}");
    CHECK(is_safetensors_checkpoint(dir.string()));
    CHECK(!is_mistral_params_checkpoint(dir.string()));

    const fs::path file = root / "not_a_dir";
    write_text(file, "x");
    CHECK(!is_mistral_params_checkpoint(file.string()));
    CHECK(!is_mistral_params_checkpoint((root / "missing").string()));
}

void test_consolidated_index(const fs::path& root) {
    const fs::path dir = root / "consolidated_shards";
    fs::create_directories(dir);
    write_text(dir / "params.json", "{}");
    write_shard(dir / "consolidated-00001-of-00002.safetensors", "a", 2, 2);
    write_shard(dir / "consolidated-00002-of-00002.safetensors", "b", 2, 2);
    write_text(dir / "consolidated.safetensors.index.json", R"({
        "metadata": {"total_size": 32},
        "weight_map": {
            "a": "consolidated-00001-of-00002.safetensors",
            "b": "consolidated-00002-of-00002.safetensors"
        }
    })");

    ShardIndex idx;
    std::string err;
    CHECK(idx.open(dir.string(), err));
    if (!err.empty()) std::fprintf(stderr, "  index: %s\n", err.c_str());
    CHECK(idx.shards.size() == 2 && idx.tensor_count() == 2);
    CHECK(idx.contains("a") && idx.contains("b"));
    CHECK(idx.checkpoint_dir == dir.string());

    // a model.safetensors.index.json still wins when the directory carries both
    write_text(dir / "model.safetensors.index.json",
               R"({"weight_map": {"a": "consolidated-00001-of-00002.safetensors"}})");
    ShardIndex model_idx;
    CHECK(model_idx.open(dir.string(), err));
    CHECK(model_idx.shards.size() == 1 && model_idx.contains("a") && !model_idx.contains("b"));
}

const char* kTekkenJson = R"({
  "version": 3,
  "type": "o200k",
  "config": {
    "num_vocab_tokens": 8,
    "default_vocab_size": 20,
    "default_num_special_tokens": 12,
    "version": "v15",
    "pattern": "[\\r\\n]+"
  },
  "special_tokens": [
    {"rank": 0, "token_str": "<unk>", "is_control": true},
    {"rank": 1, "token_str": "<s>", "is_control": true},
    {"rank": 2, "token_str": "</s>", "is_control": true},
    {"rank": 3, "token_str": "<tool>", "is_control": false},
    {"rank": 11, "token_str": "<pad>", "is_control": true}
  ],
  "vocab": [
    {"rank": 0, "token_bytes": "YQ==", "token_str": "a"},
    {"rank": 1, "token_bytes": "Yg==", "token_str": "b"},
    {"rank": 2, "token_bytes": "YWI=", "token_str": "ab"},
    {"rank": 3, "token_bytes": "Yw==", "token_str": "c"},
    {"rank": 4, "token_bytes": "YmM=", "token_str": "bc"},
    {"rank": 5, "token_bytes": "YWJj", "token_str": "abc"},
    {"rank": 6, "token_bytes": "AA==", "token_str": null},
    {"rank": 7, "token_bytes": "IA==", "token_str": " "}
  ]
})";

void test_tekken(const fs::path& root) {
    const fs::path dir = root / "tekken";
    fs::create_directories(dir);
    write_text(dir / "tekken.json", kTekkenJson);

    TokenizerSpec spec;
    spec.vocab_size = 20;
    spec.eos_hint = 99;
    spec.pre = "testpre";
    spec.pre_ignore_merges = "otherpre";
    TokenizerSections tok;
    std::string err;
    CHECK(tok.load(dir.string(), spec, err));
    if (!err.empty()) std::fprintf(stderr, "  tekken: %s\n", err.c_str());

    CHECK(tok.tokens.size() == 20);
    CHECK(tok.tokens[0] == "<unk>" && tok.token_types[0] == kTokenControl);
    CHECK(tok.tokens[1] == "<s>" && tok.tokens[2] == "</s>");
    CHECK(tok.tokens[3] == "<tool>" && tok.token_types[3] == kTokenUserDefined);
    CHECK(tok.tokens[4] == "<SPECIAL_4>" && tok.token_types[4] == kTokenControl);
    CHECK(tok.tokens[11] == "<pad>" && tok.token_types[11] == kTokenControl);
    CHECK(tok.tokens[12] == "a" && tok.token_types[12] == kTokenNormal);
    CHECK(tok.tokens[14] == "ab" && tok.tokens[15] == "c");
    CHECK(tok.tokens[18] == "\xC4\x80");                     // raw byte 0x00, spelled U+0100
    CHECK(tok.tokens[19] == "\xC4\xA0");                     // raw byte 0x20, spelled U+0120

    CHECK(tok.merges.size() == 4);
    CHECK(tok.merges.size() == 4 && tok.merges[0] == "a b" && tok.merges[1] == "b c" && tok.merges[2] == "a bc" &&
          tok.merges[3] == "ab c");
    CHECK(tok.merges_txt == "a b\nb c\na bc\nab c");
    CHECK(tok.ignore_merges);
    CHECK(tok.add_bos);
    CHECK(tok.bos == 1 && tok.eos == 2 && tok.pad == 11);
    CHECK(tok.pre == "testpre");                              // tekken keeps the spec's pre-tokenizer
    CHECK(tok.token_type_json == "[3,3,3,4,3,3,3,3,3,3,3,3,1,1,1,1,1,1,1,1]");
    CHECK(tok.vocab_json.find("\"<s>\":1") != std::string::npos);
    CHECK(tok.vocab_json.find("\"a\":12") != std::string::npos);
    CHECK(tok.vocab_json.find("\"<SPECIAL_4>\":4") != std::string::npos);
    CHECK(tok.tokenizer_config_json.find("\"pre\": \"testpre\"") != std::string::npos);
    CHECK(tok.tokenizer_config_json.find("\"vocab_size\": 20") != std::string::npos);
    CHECK(tok.tokenizer_config_json.find("\"n_merges\": 4") != std::string::npos);
    CHECK(tok.tokenizer_config_json.find("\"add_bos_token\": true") != std::string::npos);
    CHECK(tok.find("<pad>") == 11 && tok.find("ab") == 14 && tok.find("nope") < 0);

    std::map<std::string, MetaValue> kv;
    tok.metadata(kv);
    CHECK(kv["tokenizer.ggml.model"].s == "gpt2");
    CHECK(kv["tokenizer.ggml.tokens"].items.size() == 20);
    CHECK(kv["tokenizer.ggml.eos_token_id"].u == 2);
    CHECK(kv["tokenizer.ggml.bos_token_id"].u == 1);
    CHECK(kv["tokenizer.ggml.padding_token_id"].u == 11);
    CHECK(kv["tokenizer.ggml.add_bos_token"].u == 1);

    // a larger spec vocabulary fills the gaps past the table with control tokens
    TokenizerSpec larger = spec;
    larger.vocab_size = 24;
    CHECK(tok.load(dir.string(), larger, err));
    CHECK(tok.tokens.size() == 24);
    CHECK(tok.tokens[20] == "<SPECIAL_20>" && tok.token_types[20] == kTokenControl);
    CHECK(tok.tokens[23] == "<SPECIAL_23>" && tok.token_types[23] == kTokenControl);

    // a smaller spec vocabulary truncates the entries past it, and merges name only kept entries
    TokenizerSpec smaller = spec;
    smaller.vocab_size = 16;
    CHECK(tok.load(dir.string(), smaller, err));
    CHECK(tok.tokens.size() == 16);
    CHECK(tok.tokens[15] == "c");
    CHECK(tok.merges.size() == 1 && tok.merges[0] == "a b");
    CHECK(tok.token_type_json == "[3,3,3,4,3,3,3,3,3,3,3,3,1,1,1,1]");
}

void test_fallbacks(const fs::path& root) {
    // a missing tokenizer names tekken among the files it looked for
    const fs::path empty = root / "empty";
    fs::create_directories(empty);
    TokenizerSpec spec;
    spec.vocab_size = 4;
    spec.pre = "testpre";
    TokenizerSections tok;
    std::string err;
    CHECK(!tok.load(empty.string(), spec, err));
    CHECK(err.find("no tokenizer.json") != std::string::npos && err.find("tekken.json") != std::string::npos);

    // tokenizer.json still takes precedence over tekken.json when both exist
    const fs::path both = root / "both";
    fs::create_directories(both);
    write_text(both / "tokenizer.json", R"({"model": {"vocab": {"a": 0}, "merges": []}})");
    write_text(both / "tekken.json", "not json");
    TokenizerSpec one;
    one.vocab_size = 1;
    one.pre = "testpre";
    CHECK(tok.load(both.string(), one, err));
    CHECK(tok.tokens.size() == 1 && tok.tokens[0] == "a");

    // a tokenizer that reads a byte-fallback BPE refuses a tekken table, and malformed tekken fails cleanly
    const fs::path bad = root / "bad_tekken";
    fs::create_directories(bad);
    write_text(bad / "tekken.json", kTekkenJson);
    spec.byte_fallback = true;
    CHECK(!tok.load(bad.string(), spec, err));
    CHECK(err.find("tekken") != std::string::npos);
    spec.byte_fallback = false;
    write_text(bad / "tekken.json", R"({"config": {"default_vocab_size": 4}, "vocab": [
        {"rank": 0, "token_bytes": "!!!"}]})");
    CHECK(!tok.load(bad.string(), spec, err));
    CHECK(err.find("tekken.json: bad base64") != std::string::npos);
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "moengine_tekken_loader_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    test_mistral_params_checkpoint(root);
    test_consolidated_index(root);
    test_tekken(root);
    test_fallbacks(root);
    fs::remove_all(root, ec);
    if (g_fail == 0) std::printf("tekken loader: OK\n");
    return g_fail == 0 ? 0 : 1;
}
