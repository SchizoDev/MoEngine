// moengine/safetensors/virtual_pack.hpp - the parts of a pack a direct checkpoint loader builds in memory: the GGUF
// metadata (one MetaValue per key), the `meta` section's JSON and tensor table, and a checkpoint tokenizer translated
// into the `tokenizer/*` files a model pack ships.
//
// Nothing here writes a file: a loader holds the sections it builds and hands them to the engine as a model file.
#pragma once

#include "moengine/core/gguf_meta.hpp"   // MetaValue

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace moengine::core {
class ModelFile;
}

namespace moengine::safetensors {

/// Binds a model file's `gguf` section (`meta.gguf_kv` and `meta.tensors`) as the virtual view `GgufFile` serves.
/// The direct `.safetensors` path builds its pack in memory and registers it here; the optional GGUF artifact
/// wrapper delegates to this helper.
bool register_model_view(const core::ModelFile& file, std::string& err);

// ---- GGUF kv values ---------------------------------------------------------------------------------------------------------
/// The token types a pack's `token_type.json` writes (llama.cpp's numbering): 1 normal, 3 control, 4 user-defined,
/// 5 unused, and 6 for a byte-fallback token, whose `<0xNN>` text the engine reads as that one byte.
inline constexpr int64_t kTokenNormal = 1;
inline constexpr int64_t kTokenControl = 3;
inline constexpr int64_t kTokenUserDefined = 4;
inline constexpr int64_t kTokenUnused = 5;
inline constexpr int64_t kTokenByte = 6;

MetaValue meta_string(const std::string& s);
MetaValue meta_bool(bool b);
MetaValue meta_i32(int64_t v);
MetaValue meta_i64(int64_t v);
MetaValue meta_f64(double v);
MetaValue meta_strings(const std::vector<std::string>& v);
MetaValue meta_ints(const std::vector<int64_t>& v);      ///< an I32 array
MetaValue meta_uints(const std::vector<uint64_t>& v);    ///< an I64 array

// ---- the `meta` section -----------------------------------------------------------------------------------------------------
/// A JSON string of `s`'s bytes: control characters escaped, everything else written as its UTF-8
/// (`json.dumps(..., ensure_ascii=False)`).
void put_json_string(std::string& out, const std::string& s);
void put_meta_value(std::string& out, const MetaValue& v);

/// One tensor of an in-memory pack's `gguf` payload: its ggml type id, its engine shape (ne0 first) and its bytes.
struct VirtualTensor {
    std::string name;
    uint32_t type = 8;               ///< the ggml type id (8 = Q8_0)
    std::vector<int64_t> shape;      ///< ne0 first
    uint64_t offset = 0;             ///< from the start of the payload
    uint64_t bytes = 0;
};

/// The `meta` section: `general.name`, the architecture the kv's `general.architecture` names, the model's own kv (its
/// `gguf_kv`, with its `general.sampling.*` defaults) and the served payload's tensor table.
std::string virtual_meta_json(const std::string& name, const std::map<std::string, MetaValue>& kv,
                              const std::vector<VirtualTensor>& tensors, const std::string& extra_members = {});

// ---- a checkpoint's tokenizer as the pack's files ---------------------------------------------------------------------------
/// What a model's checkpoint tokenizer is read as.  `pre` (and `pre_ignore_merges` for a tokenizer that merges by whole
/// entry only) is the pre-tokenizer the engine runs on the vocabulary; `byte_fallback` reads a SentencePiece-style BPE
/// (its normalizer turns a space into U+2581 and `<0xNN>` tokens stand for the bytes it has no character for).
struct TokenizerSpec {
    int64_t vocab_size = 0;            ///< the ids kept (the config's vocabulary)
    int64_t eos_hint = -1;             ///< the config's end id, when no tokenizer file names one
    std::string pre;                   ///< the engine pre-tokenizer (never empty)
    std::string pre_ignore_merges;     ///< ... when the checkpoint sets `ignore_merges`; empty: the same pre-tokenizer
    bool byte_fallback = false;
};

/// A checkpoint's tokenizer as the pack's files (`tools/tokenizer.py` writes the same tables).
struct TokenizerSections {
    std::vector<std::string> tokens;        ///< id -> the bytes the token stands for (a `[PADn]` where no entry holds one)
    std::vector<int64_t> token_types;
    std::vector<std::string> merges;        ///< "left right", best rank first
    std::string pre;
    bool ignore_merges = false;
    bool add_bos = false;
    int64_t eos = -1, bos = -1, pad = -1;   ///< the special ids the CLI resolves its flags from (-1: absent)
    std::string chat_template;
    std::string chat_protocol;              ///< the pack's chat protocol key, when the model sets one
    /// The `tokenizer/*` section texts.
    std::string vocab_json, merges_txt, token_type_json, tokenizer_config_json;

    /// Reads `<dir>`'s tokenizer (`tokenizer.json`, `tokenizer-compat/tokenizer.json`, `tiktoken.model` or `tekken.json`)
    /// and writes the section texts.  False with the reason when the directory has none, or one the spec's pre-tokenizer
    /// cannot read (a byte-fallback BPE for a spec without `byte_fallback`, or the other way round).
    bool load(const std::string& dir, const TokenizerSpec& spec, std::string& err);
    /// The id of the token whose text is exactly `text`, or -1.
    int64_t find(const std::string& text) const;
    std::string summary() const;
    /// The `tokenizer.ggml.*` keys this tokenizer adds to the pack's metadata.
    void metadata(std::map<std::string, MetaValue>& out) const;
};

}  // namespace moengine::safetensors
