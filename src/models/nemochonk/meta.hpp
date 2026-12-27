#pragma once

#include "moengine/artifact/gguf_reader.hpp"
#include "moengine/model/adapter.hpp"

#include <string>

namespace moengine::models::nemochonk {

inline constexpr const char* kArch = "nemochonk";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "feed_forward_length"}) {
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    }
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = static_cast<int64_t>(key_u(g, "block_count"));
    d.n_embd = static_cast<int64_t>(key_u(g, "embedding_length"));
    d.n_expert = static_cast<int64_t>(key_u(g, "expert_count"));
    d.n_expert_used = static_cast<int64_t>(key_u(g, "expert_used_count"));
    d.n_ff_exp = static_cast<int64_t>(key_u(g, "expert_feed_forward_length"));
    d.n_expert_shared = static_cast<int64_t>(key_u(g, "expert_shared_count"));
    d.context_length = static_cast<int64_t>(key_u(g, "context_length"));
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = static_cast<int64_t>(t->count);
    return d;
}

}  // namespace moengine::models::nemochonk
