// tests/safetensors/test_safetensors_virtual_pack.cpp - the in-memory pack a direct checkpoint loader builds: the GGUF
// kv values, the `meta` section's JSON and tensor table, and a checkpoint tokenizer translated into the `tokenizer/*` files
// (a byte-level BPE, a tiktoken table, and a SentencePiece-style BPE whose word mark and byte-fallback tokens are respelt).
#include "moengine/safetensors/virtual_pack.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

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

void test_kv_builders() {
    CHECK(meta_string("x").type == MetaType::STRING && meta_string("x").s == "x");
    CHECK(meta_bool(true).type == MetaType::BOOL && meta_bool(true).u == 1 && meta_bool(false).u == 0);
    CHECK(meta_i32(-3).type == MetaType::I32 && (int64_t) meta_i32(-3).u == -3);
    CHECK(meta_i64(1ll << 40).type == MetaType::I64 && meta_i64(1ll << 40).u == (1ull << 40));
    CHECK(meta_f64(0.95).type == MetaType::F64 && meta_f64(0.95).f == 0.95);

    const MetaValue s = meta_strings({"a", "b"});
    CHECK(s.type == MetaType::ARRAY && s.elem == MetaType::STRING && s.count == 2 && s.items[1].s == "b");
    const MetaValue i = meta_ints({-1, 2});
    CHECK(i.type == MetaType::ARRAY && i.elem == MetaType::I32 && (int64_t) i.items[0].u == -1);
    const MetaValue u = meta_uints({5, 1ull << 40});
    CHECK(u.type == MetaType::ARRAY && u.elem == MetaType::I64 && u.items[1].u == (1ull << 40));
}

void test_meta_json() {
    std::string s;
    put_json_string(s, std::string("a\"b\\c\n\t\x01") + "\xC3\xA9");
    CHECK(s == "\"a\\\"b\\\\c\\n\\t\\u0001\xC3\xA9\"");   // UTF-8 passes through, controls escape

    std::string v;
    put_meta_value(v, meta_bool(false));
    CHECK(v == "false");
    v.clear();
    put_meta_value(v, meta_i32(-2));
    CHECK(v == std::to_string((uint64_t) (int64_t) (int32_t) -2));   // the integer keeps its bits, as the reader expects
    v.clear();
    put_meta_value(v, meta_f64(0.5));
    CHECK(v == "0.5");
    v.clear();
    put_meta_value(v, meta_ints({1, 2}));
    CHECK(v == "[1,2]");

    std::map<std::string, MetaValue> kv;
    kv["general.architecture"] = meta_string("gemma4");
    kv["general.sampling.top_k"] = meta_i32(64);
    std::vector<VirtualTensor> tensors(2);
    tensors[0].name = "token_embd.weight";
    tensors[0].type = 30;
    tensors[0].shape = {2048, 8};
    tensors[0].bytes = 32768;
    tensors[1].name = "output.weight";
    tensors[1].type = 8;
    tensors[1].shape = {2048, 8};
    tensors[1].offset = 32768;
    tensors[1].bytes = 17408;
    const std::string meta = virtual_meta_json("tiny", kv, tensors);
    CHECK(meta.starts_with("{\"general.name\":\"tiny\""));
    CHECK(meta.find("\"gguf_kv\":{\"general.architecture\":\"gemma4\",\"general.sampling.top_k\":64}") !=
          std::string::npos);
    CHECK(meta.find("\"token_embd.weight\":{\"type_id\":30,\"shape\":[2048,8],\"section\":\"gguf\",\"offset\":0,"
                    "\"bytes\":32768}") != std::string::npos);
    CHECK(meta.find("\"output.weight\":{\"type_id\":8,\"shape\":[2048,8],\"section\":\"gguf\",\"offset\":32768,"
                    "\"bytes\":17408}") != std::string::npos);
    CHECK(meta.back() == '}' && meta.find("\"tensors\":{") != std::string::npos);
}

/// A byte-level BPE: the GPT-2/o200k shape, with `ignore_merges` selecting the spec's other pre-tokenizer.
void test_byte_bpe(const fs::path& dir) {
    fs::create_directories(dir);
    write_text(dir / "tokenizer.json", R"({"added_tokens": [
        {"id": 8, "content": "<|im_start|>", "special": true},
        {"id": 9, "content": "<|im_end|>", "special": true},
        {"id": 10, "content": "<tool>", "special": false}],
      "model": {"type": "BPE", "ignore_merges": false,
        "vocab": {"a": 0, "\u0120b": 1, "ab": 2, "c": 3, "abc": 4, "<0x00>": 5, "\u0120": 6, "\n": 7},
        "merges": ["a b", ["a", "b"]]}})");
    write_text(dir / "tokenizer_config.json",
               R"({"eos_token": "<|im_end|>", "bos_token": null, "pad_token": "<|im_end|>", "add_bos_token": false,
                   "chat_template": "{% for m in messages %}{{ m.role }}{% endfor %}"})");

    TokenizerSpec spec;
    spec.vocab_size = 16;
    spec.eos_hint = 248044;
    spec.pre = "qwen35";
    spec.pre_ignore_merges = "qwen4";
    TokenizerSections tok;
    std::string err;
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
    CHECK(tok.find("<|im_end|>") == 9 && tok.find("ab") == 2 && tok.find("nope") < 0);
    CHECK(tok.chat_template.find("m.role") != std::string::npos);
    CHECK(tok.vocab_json.starts_with('{') && tok.vocab_json.find("\"ab\":2") != std::string::npos);
    CHECK(tok.merges_txt == "a b\na b");
    CHECK(tok.token_type_json.starts_with("[1,1,1,1,1,1,1,1,3,3,4,5"));
    CHECK(tok.tokenizer_config_json.find("\"pre\": \"qwen35\"") != std::string::npos);

    std::map<std::string, MetaValue> kv;
    tok.metadata(kv);
    CHECK(kv["tokenizer.ggml.model"].s == "gpt2");
    CHECK(kv["tokenizer.ggml.tokens"].items.size() == 16);
    CHECK(kv["tokenizer.ggml.tokens"].items[8].s == "<|im_start|>");
    CHECK(kv["tokenizer.ggml.eos_token_id"].u == 9);
    CHECK(kv["tokenizer.ggml.add_bos_token"].u == 0);
    CHECK(tok.summary().find("pre qwen35") != std::string::npos);

    // ignore_merges names the other pre-tokenizer (a checkpoint that merges by whole entry only)
    write_text(dir / "tokenizer.json", R"({"model": {"type": "BPE", "ignore_merges": true,
        "vocab": {"a": 0}, "merges": []}})");
    spec.vocab_size = 2;
    spec.eos_hint = -1;
    CHECK(tok.load(dir.string(), spec, err));
    CHECK(tok.pre == "qwen4" && tok.ignore_merges);
    CHECK(tok.eos < 0);
}

/// A SentencePiece-style BPE: the space is U+2581 and `<0xNN>` tokens stand for bytes, which the engine reads as type 6.
void test_sentencepiece(const fs::path& dir) {
    fs::create_directories(dir);
    write_text(dir / "tokenizer.json", R"({"added_tokens": [
        {"id": 4, "content": "<bos>", "special": true}],
      "model": {"type": "BPE", "byte_fallback": true,
        "vocab": {"\u2581a": 0, "b": 1, "<0x0a>": 2, "\u2581": 3, "c": 5},
        "merges": [["\u2581a", "b"]]},
      "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}})");
    write_text(dir / "chat_template.jinja", "{{ messages }}\n");

    TokenizerSpec spec;
    spec.vocab_size = 6;
    spec.eos_hint = 1;
    spec.pre = "gemma4";
    spec.byte_fallback = true;
    TokenizerSections tok;
    std::string err;
    CHECK(tok.load(dir.string(), spec, err));
    if (!err.empty()) std::fprintf(stderr, "  sentencepiece: %s\n", err.c_str());
    CHECK(tok.tokens.size() == 6);
    CHECK(tok.tokens[0] == "\xC4\xA0" "a");                        // U+0120 (the byte-spelled space) then a
    CHECK(tok.token_types[0] == kTokenNormal);
    CHECK(tok.tokens[1] == "b" && tok.token_types[1] == kTokenNormal);
    CHECK(tok.tokens[2] == "<0x0a>" && tok.token_types[2] == kTokenByte);   // the byte keeps its text
    CHECK(tok.tokens[3] == "\xC4\xA0" && tok.token_types[3] == kTokenNormal);
    CHECK(tok.tokens[4] == "<bos>" && tok.token_types[4] == kTokenControl);
    CHECK(tok.tokens[5] == "c");
    CHECK(tok.merges.size() == 1 && tok.merges[0] == "\xC4\xA0" "a b");
    CHECK(tok.pre == "gemma4");
    CHECK(tok.eos == 1 && tok.chat_template == "{{ messages }}");   // the trailing newline is dropped
    CHECK(tok.tokenizer_config_json.find("\"pre\": \"gemma4\"") != std::string::npos);

    // a byte-fallback BPE is refused without a spec that reads one, and the other way round
    spec.byte_fallback = false;
    CHECK(!tok.load(dir.string(), spec, err));
    CHECK(err.find("byte-fallback") != std::string::npos);
    spec.byte_fallback = true;
    write_text(dir / "tokenizer.json", R"({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}})");
    CHECK(!tok.load(dir.string(), spec, err));
    CHECK(err.find("byte-fallback") != std::string::npos);
}

/// A tiktoken vocabulary: `base64(token bytes) rank` a line, whose merges are every split of every entry.
void test_tiktoken(const fs::path& dir) {
    fs::create_directories(dir);
    std::string table;
    const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int b = 0; b < 256; ++b) {
        // one byte, base64-encoded by hand: the first character's top six bits, then the rest
        const char c = (char) b;
        std::string enc;
        enc += alphabet[(uint8_t) c >> 2];
        enc += alphabet[((uint8_t) c & 0x03) << 4];
        enc += "==";
        table += enc + " " + std::to_string(b) + "\n";
        (void) c;
    }
    write_text(dir / "tiktoken.model", table);
    write_text(dir / "tokenizer_config.json", R"({"eos_token": null, "add_bos_token": true})");

    TokenizerSpec spec;
    spec.vocab_size = 258;
    spec.eos_hint = -1;
    spec.pre = "inkling2";
    TokenizerSections tok;
    std::string err;
    CHECK(tok.load(dir.string(), spec, err));
    if (!err.empty()) std::fprintf(stderr, "  tiktoken: %s\n", err.c_str());
    CHECK(tok.tokens.size() == 258);
    CHECK(tok.token_types[0] == kTokenNormal);
    CHECK(tok.tokens[0] == "\xC4\x80");                       // rank 0 is byte 0, spelled U+0100
    CHECK(tok.tokens[257] == "<|reserved_token_257|>");       // past the table: a special, named by the config
    CHECK(tok.token_types[257] == kTokenControl);
    CHECK(tok.add_bos && tok.eos < 0);
    CHECK(tok.pre == "inkling2" && tok.merges.empty());
    CHECK(tok.tokens[33] == "!");                             // byte 33 is printable, so it stands for itself
    CHECK(tok.vocab_json.find("\"!\":33") != std::string::npos);

    // the spec's byte-fallback pre-tokenizer cannot read a tiktoken table
    spec.byte_fallback = true;
    CHECK(!tok.load(dir.string(), spec, err));
    CHECK(err.find("tiktoken") != std::string::npos);
}

void test_missing(const fs::path& dir) {
    fs::create_directories(dir);
    TokenizerSpec spec;
    spec.vocab_size = 4;
    spec.pre = "qwen35";
    TokenizerSections tok;
    std::string err;
    CHECK(!tok.load(dir.string(), spec, err));
    CHECK(err.find("no tokenizer.json") != std::string::npos);
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "moengine_safetensors_virtual_pack_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    test_kv_builders();
    test_meta_json();
    test_byte_bpe(root / "bpe");
    test_sentencepiece(root / "spm");
    test_tiktoken(root / "tiktoken");
    test_missing(root / "missing");
    fs::remove_all(root, ec);
    if (g_fail == 0) std::printf("safetensors virtual pack: OK\n");
    return g_fail == 0 ? 0 : 1;
}
