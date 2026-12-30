// src/safetensors/virtual_pack.cpp - the in-memory pack a direct checkpoint loader builds.  See the header.
#include "moengine/safetensors/virtual_pack.hpp"

#include "moengine/core/model_file.hpp"
#include "moengine/json.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string_view>

namespace moengine::safetensors {
namespace {

namespace fs = std::filesystem;
using moengine::json::Scan;

bool read_text(const std::string& path, std::string& out) {
    std::vector<uint8_t> raw;
    std::string err;
    if (!core::read_range(core::FileRange(path), raw, err)) {
        out.clear();
        return false;
    }
    out.assign(raw.begin(), raw.end());
    return true;
}

bool skip_value(Scan& s) {
    s.ws();
    if (s.i >= s.s.size()) return false;
    const char c = s.s[s.i];
    if (c == '"') {
        std::string t;
        return s.str(t);
    }
    if (c == '{') {
        ++s.i;
        if (s.eat('}')) return true;
        do {
            std::string k;
            if (!s.str(k) || !s.eat(':')) return false;
            if (!skip_value(s)) return false;
        } while (s.eat(','));
        return s.eat('}');
    }
    if (c == '[') {
        ++s.i;
        if (s.eat(']')) return true;
        do {
            if (!skip_value(s)) return false;
        } while (s.eat(','));
        return s.eat(']');
    }
    const size_t begin = s.i;
    while (s.i < s.s.size() && std::string_view(",}] \n\t\r").find(s.s[s.i]) == std::string_view::npos) ++s.i;
    return s.i > begin;
}

bool scan_bool(Scan& s, bool& out) {
    s.ws();
    if (s.s.compare(s.i, 4, "true") == 0) {
        out = true;
        s.i += 4;
        return true;
    }
    out = false;
    return skip_value(s);
}

/// ---- the GPT-2 byte alphabet: a printable byte stands for itself, the others for U+0100 upward in byte order.
const std::vector<uint16_t>& byte_spelling() {
    static const std::vector<uint16_t> m = [] {
        std::vector<uint16_t> t(256, 0);
        std::vector<int> bs, cs;
        for (int b = 0x21; b <= 0x7E; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        cs = bs;
        int next = 0;
        for (int b = 0; b < 256; ++b)
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + next++);
            }
        for (size_t i = 0; i < bs.size(); ++i) t[(size_t) bs[i]] = (uint16_t) cs[i];
        return t;
    }();
    return m;
}

/// Bytes as the text the engine's vocabulary holds them in.
std::string spell(const std::string& raw) {
    const std::vector<uint16_t>& map = byte_spelling();
    std::string out;
    for (unsigned char c : raw) moengine::json::put_utf8(out, map[c]);
    return out;
}

/// A SentencePiece token's bytes: its text with the word mark read as a space.
std::string spm_bytes(const std::string& text) {
    constexpr std::string_view kMark = "\xE2\x96\x81";   // U+2581, the SentencePiece word mark
    std::string out;
    for (size_t i = 0; i < text.size();) {
        if (text.compare(i, kMark.size(), kMark) == 0) {
            out += ' ';
            i += kMark.size();
        } else {
            out += text[i++];
        }
    }
    return out;
}

/// A byte-fallback token's byte (`<0xNN>`), or -1 when the text is not one.
int byte_fallback_value(const std::string& text) {
    if (text.size() != 6 || text.compare(0, 3, "<0x") != 0 || text[5] != '>') return -1;
    int value = 0;
    for (size_t i = 3; i < 5; ++i) {
        const char c = text[i];
        const int d = c >= '0' && c <= '9' ? c - '0'
                      : c >= 'A' && c <= 'F' ? c - 'A' + 10
                      : c >= 'a' && c <= 'f' ? c - 'a' + 10
                                             : -1;
        if (d < 0) return -1;
        value = value * 16 + d;
    }
    return value;
}

bool base64_decode(const std::string& in, std::string& out) {
    static const std::array<int8_t, 256> kTable = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[(size_t) a[i]] = (int8_t) i;
        return t;
    }();
    out.clear();
    uint32_t acc = 0;
    int bits = 0;
    for (char ch : in) {
        if (ch == '=') break;
        const int8_t v = kTable[(unsigned char) ch];
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += (char) ((acc >> bits) & 0xFF);
        }
    }
    return true;
}

struct RankedToken {
    std::string raw;
    int64_t rank = 0;
};

/// The merges ranked byte entries imply: every split of an entry whose two halves are also entries, in entry rank order
/// (lowest rank first), spelled in the byte alphabet.  A part may outrank the entry it builds.
bool synthesize_merges(const std::vector<RankedToken>& ranked, const char* source, bool require_all_bytes,
                       std::map<std::string, int64_t>& by_raw, std::vector<std::string>& merges, std::string& err) {
    by_raw.clear();
    for (const RankedToken& t : ranked) by_raw.emplace(t.raw, t.rank);
    if (require_all_bytes) {
        for (int b = 0; b < 256; ++b) {
            const std::string one(1, (char) b);
            if (by_raw.find(one) == by_raw.end()) {
                err = std::string(source) + ": a single byte is missing";
                return false;
            }
        }
    }
    merges.clear();
    for (const RankedToken& t : ranked) {
        for (size_t i = 1; i < t.raw.size(); ++i) {
            const std::string a = t.raw.substr(0, i), b = t.raw.substr(i);
            if (by_raw.find(a) == by_raw.end() || by_raw.find(b) == by_raw.end()) continue;
            merges.push_back(spell(a) + " " + spell(b));
        }
    }
    return true;
}

/// ---- tiktoken.model: `base64(token bytes) rank` per line, the vocabulary as bytes, merges expanded to every split.
bool load_tiktoken(const std::string& dir, int64_t vocab_size, std::vector<std::string>& tokens,
                   std::vector<int64_t>& types, std::vector<std::string>& merges, std::string& err) {
    std::string text;
    if (!read_text(dir + "/tiktoken.model", text)) {
        err = "tiktoken.model: cannot be read";
        return false;
    }
    std::vector<RankedToken> ranked;
    size_t at = 0;
    while (at <= text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(at, end - at);
        at = end + 1;
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) {
            err = "tiktoken.model: a line that is not `base64-token rank`";
            return false;
        }
        RankedToken t;
        if (!base64_decode(line.substr(0, sp), t.raw)) {
            err = "tiktoken.model: bad base64";
            return false;
        }
        const char* rbeg = line.c_str() + sp + 1;
        const char* rend = line.c_str() + line.size();
        const auto rc = std::from_chars(rbeg, rend, t.rank);
        if (rc.ec != std::errc{} || rc.ptr != rend || t.rank < 0) {
            err = "tiktoken.model: invalid rank";
            return false;
        }
        ranked.push_back(std::move(t));
        if (end == text.size()) break;
    }
    if (vocab_size <= 0) {
        err = "tiktoken.model: invalid vocabulary size";
        return false;
    }
    if (ranked.size() > (size_t) vocab_size) {
        err = "tiktoken.model: more entries than the config's vocabulary";
        return false;
    }
    std::sort(ranked.begin(), ranked.end(), [](const RankedToken& a, const RankedToken& b) { return a.rank < b.rank; });
    for (size_t i = 0; i < ranked.size(); ++i)
        if (ranked[i].rank != (int64_t) i) {
            err = "tiktoken.model: the ranks are not 0..n-1";
            return false;
        }
    tokens.assign((size_t) vocab_size, {});
    types.assign((size_t) vocab_size, kTokenNormal);
    for (const RankedToken& t : ranked) tokens[(size_t) t.rank] = spell(t.raw);
    std::map<std::string, int64_t> by_raw;
    if (!synthesize_merges(ranked, "tiktoken.model", true, by_raw, merges, err)) return false;
    // the ids past the BPE entries are specials, named by tokenizer_config.json when it names them
    for (int64_t id = (int64_t) ranked.size(); id < vocab_size; ++id) {
        tokens[(size_t) id] = "<|reserved_token_" + std::to_string(id) + "|>";
        types[(size_t) id] = kTokenControl;
    }
    return true;
}

struct TekkenSpecial {
    int64_t rank = 0;
    std::string token_str;
    bool is_control = false;
};

/// ---- tekken.json: a JSON tokenizer table.  Special tokens occupy ranks `0..default_num_special_tokens-1`, and each
/// `vocab` entry's id is `default_num_special_tokens + rank`; gaps up to the vocabulary size are control tokens.  The
/// byte-level BPE's merges are synthesized from the entries like tiktoken's.
bool load_tekken(const std::string& dir, int64_t spec_vocab_size, std::vector<std::string>& tokens,
                 std::vector<int64_t>& types, std::vector<std::string>& merges, int64_t& bos, int64_t& eos,
                 int64_t& pad, std::string& err) {
    std::string text;
    if (!read_text(dir + "/tekken.json", text)) {
        err = "tekken.json: cannot be read";
        return false;
    }
    Scan sc{text};
    if (!sc.eat('{')) {
        err = "tekken.json: not an object";
        return false;
    }
    int64_t default_vocab_size = 0;
    int64_t default_num_special_tokens = 1000;
    std::vector<TekkenSpecial> specials;
    std::vector<RankedToken> ranked;
    if (!sc.eat('}')) {
        do {
            std::string key;
            if (!sc.str(key) || !sc.eat(':')) {
                err = "tekken.json: bad member";
                return false;
            }
            if (key == "config") {
                if (!sc.eat('{')) {
                    err = "tekken.json: config is not an object";
                    return false;
                }
                if (!sc.eat('}')) {
                    do {
                        std::string ck;
                        if (!sc.str(ck) || !sc.eat(':')) {
                            err = "tekken.json: bad config member";
                            return false;
                        }
                        if (ck == "default_vocab_size") {
                            if (!sc.integer(default_vocab_size)) {
                                err = "tekken.json: bad default_vocab_size";
                                return false;
                            }
                        } else if (ck == "default_num_special_tokens") {
                            if (!sc.integer(default_num_special_tokens)) {
                                err = "tekken.json: bad default_num_special_tokens";
                                return false;
                            }
                        } else if (!skip_value(sc)) {
                            err = "tekken.json: bad config member";
                            return false;
                        }
                    } while (sc.eat(','));
                    if (!sc.eat('}')) {
                        err = "tekken.json: unterminated config";
                        return false;
                    }
                }
            } else if (key == "special_tokens") {
                if (!sc.eat('[')) {
                    err = "tekken.json: special_tokens is not an array";
                    return false;
                }
                if (!sc.eat(']')) {
                    do {
                        if (!sc.eat('{')) {
                            err = "tekken.json: a special token is not an object";
                            return false;
                        }
                        TekkenSpecial sp;
                        bool have_rank = false, have_str = false;
                        if (!sc.eat('}')) {
                            do {
                                std::string sk;
                                if (!sc.str(sk) || !sc.eat(':')) {
                                    err = "tekken.json: bad special token";
                                    return false;
                                }
                                if (sk == "rank") {
                                    if (!sc.integer(sp.rank)) {
                                        err = "tekken.json: bad special rank";
                                        return false;
                                    }
                                    have_rank = true;
                                } else if (sk == "token_str") {
                                    if (!sc.str(sp.token_str)) {
                                        err = "tekken.json: bad special token_str";
                                        return false;
                                    }
                                    have_str = true;
                                } else if (sk == "is_control") {
                                    if (!scan_bool(sc, sp.is_control)) {
                                        err = "tekken.json: bad special is_control";
                                        return false;
                                    }
                                } else if (!skip_value(sc)) {
                                    err = "tekken.json: bad special token member";
                                    return false;
                                }
                            } while (sc.eat(','));
                            if (!sc.eat('}')) {
                                err = "tekken.json: unterminated special token";
                                return false;
                            }
                        }
                        if (!have_rank || !have_str) {
                            err = "tekken.json: a special token without rank or token_str";
                            return false;
                        }
                        specials.push_back(std::move(sp));
                    } while (sc.eat(','));
                    if (!sc.eat(']')) {
                        err = "tekken.json: unterminated special_tokens";
                        return false;
                    }
                }
            } else if (key == "vocab") {
                if (!sc.eat('[')) {
                    err = "tekken.json: vocab is not an array";
                    return false;
                }
                if (!sc.eat(']')) {
                    do {
                        if (!sc.eat('{')) {
                            err = "tekken.json: a vocab entry is not an object";
                            return false;
                        }
                        RankedToken t;
                        bool have_rank = false, have_bytes = false;
                        if (!sc.eat('}')) {
                            do {
                                std::string vk;
                                if (!sc.str(vk) || !sc.eat(':')) {
                                    err = "tekken.json: bad vocab entry";
                                    return false;
                                }
                                if (vk == "rank") {
                                    if (!sc.integer(t.rank)) {
                                        err = "tekken.json: bad vocab rank";
                                        return false;
                                    }
                                    have_rank = true;
                                } else if (vk == "token_bytes") {
                                    std::string b64;
                                    if (!sc.str(b64) || !base64_decode(b64, t.raw)) {
                                        err = "tekken.json: bad base64";
                                        return false;
                                    }
                                    have_bytes = true;
                                } else if (!skip_value(sc)) {
                                    err = "tekken.json: bad vocab entry member";
                                    return false;
                                }
                            } while (sc.eat(','));
                            if (!sc.eat('}')) {
                                err = "tekken.json: unterminated vocab entry";
                                return false;
                            }
                        }
                        if (!have_rank || !have_bytes) {
                            err = "tekken.json: a vocab entry without rank or token_bytes";
                            return false;
                        }
                        ranked.push_back(std::move(t));
                    } while (sc.eat(','));
                    if (!sc.eat(']')) {
                        err = "tekken.json: unterminated vocab";
                        return false;
                    }
                }
            } else if (!skip_value(sc)) {
                err = "tekken.json: bad member";
                return false;
            }
        } while (sc.eat(','));
        if (!sc.eat('}')) {
            err = "tekken.json: unterminated object";
            return false;
        }
    }

    const int64_t target = spec_vocab_size > 0 ? spec_vocab_size : default_vocab_size;
    if (target <= 0 || default_num_special_tokens < 0) {
        err = "tekken.json: invalid vocabulary or special token size";
        return false;
    }
    // fill the whole id space with control-token placeholders first; the entries below overwrite what they name
    tokens.assign((size_t) target, {});
    types.assign((size_t) target, kTokenControl);
    for (int64_t id = 0; id < target; ++id) tokens[(size_t) id] = "<SPECIAL_" + std::to_string(id) + ">";
    bos = 1;
    eos = 2;
    pad = 11;
    for (const TekkenSpecial& sp : specials) {
        if (sp.rank < 0 || sp.rank >= default_num_special_tokens || sp.rank >= target) {
            err = "tekken.json: a special token rank outside the special range";
            return false;
        }
        tokens[(size_t) sp.rank] = sp.token_str;
        types[(size_t) sp.rank] = sp.is_control ? kTokenControl : kTokenUserDefined;
        if (sp.token_str == "<s>") bos = sp.rank;
        else if (sp.token_str == "</s>") eos = sp.rank;
        else if (sp.token_str == "<pad>") pad = sp.rank;
    }
    if (bos >= target) bos = -1;
    if (eos >= target) eos = -1;
    if (pad >= target) pad = -1;
    std::sort(ranked.begin(), ranked.end(), [](const RankedToken& a, const RankedToken& b) { return a.rank < b.rank; });
    std::vector<RankedToken> kept;
    kept.reserve(ranked.size());
    for (const RankedToken& t : ranked) {
        if (t.rank < 0 || t.rank >= target - default_num_special_tokens) continue;
        const int64_t id = default_num_special_tokens + t.rank;
        tokens[(size_t) id] = spell(t.raw);
        types[(size_t) id] = kTokenNormal;
        kept.push_back(t);
    }
    std::map<std::string, int64_t> by_raw;
    return synthesize_merges(kept, "tekken.json", false, by_raw, merges, err);
}

}  // namespace

// ---- GGUF kv values ---------------------------------------------------------------------------------------------------------
MetaValue meta_string(const std::string& s) {
    MetaValue m;
    m.type = MetaType::STRING;
    m.s = s;
    return m;
}

MetaValue meta_bool(bool b) {
    MetaValue m;
    m.type = MetaType::BOOL;
    m.u = b ? 1 : 0;
    return m;
}

MetaValue meta_i32(int64_t v) {
    MetaValue m;
    m.type = MetaType::I32;
    m.u = (uint64_t) (int64_t) (int32_t) v;
    return m;
}

MetaValue meta_i64(int64_t v) {
    MetaValue m;
    m.type = MetaType::I64;
    m.u = (uint64_t) v;
    return m;
}

MetaValue meta_f64(double v) {
    MetaValue m;
    m.type = MetaType::F64;
    m.f = v;
    return m;
}

MetaValue meta_strings(const std::vector<std::string>& v) {
    MetaValue m;
    m.type = MetaType::ARRAY;
    m.count = v.size();
    m.elem = MetaType::STRING;
    m.items.reserve(v.size());
    for (const std::string& s : v) {
        MetaValue e;
        e.type = MetaType::STRING;
        e.s = s;
        m.items.push_back(std::move(e));
    }
    return m;
}

MetaValue meta_ints(const std::vector<int64_t>& v) {
    MetaValue m;
    m.type = MetaType::ARRAY;
    m.count = v.size();
    m.elem = MetaType::I32;
    m.items.reserve(v.size());
    for (int64_t x : v) {
        MetaValue e;
        e.type = MetaType::I32;
        e.u = (uint64_t) (int64_t) (int32_t) x;
        m.items.push_back(e);
    }
    return m;
}

MetaValue meta_uints(const std::vector<uint64_t>& v) {
    MetaValue m;
    m.type = MetaType::ARRAY;
    m.count = v.size();
    m.elem = MetaType::I64;
    m.items.reserve(v.size());
    for (uint64_t x : v) {
        MetaValue e;
        e.type = MetaType::I64;
        e.u = x;
        m.items.push_back(e);
    }
    return m;
}

// ---- the `meta` section -----------------------------------------------------------------------------------------------------
void put_json_string(std::string& out, const std::string& s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    out += '"';
}

void put_meta_value(std::string& out, const MetaValue& v) {
    switch (v.type) {
        case MetaType::BOOL: out += v.u ? "true" : "false"; break;
        case MetaType::F32:
        case MetaType::F64: {
            if (!std::isfinite(v.f)) {
                out += "null";
            } else {
                char buf[40];
                std::snprintf(buf, sizeof buf, "%.17g", v.f);
                out += buf;
            }
            break;
        }
        case MetaType::STRING: put_json_string(out, v.s); break;
        case MetaType::ARRAY: {
            out += '[';
            for (size_t i = 0; i < v.items.size(); ++i) {
                if (i > 0) out += ',';
                put_meta_value(out, v.items[i]);
            }
            out += ']';
            break;
        }
        default: out += std::to_string(v.u); break;   // the integer types keep their bits
    }
}

std::string virtual_meta_json(const std::string& name, const std::map<std::string, MetaValue>& kv,
                              const std::vector<VirtualTensor>& tensors, const std::string& extra_members) {
    std::string j = "{\"general.name\":";
    put_json_string(j, name);
    // the `meta` section's own architecture: the key a pack's reader checks before its kv
    const auto arch = kv.find("general.architecture");
    j += ",\"arch\":";
    put_json_string(j, arch != kv.end() && arch->second.type == MetaType::STRING ? arch->second.s : std::string());
    j += ",\"gguf_kv\":{";
    bool first = true;
    for (const auto& [k, v] : kv) {
        if (!first) j += ',';
        first = false;
        put_json_string(j, k);
        j += ':';
        put_meta_value(j, v);
    }
    j += "},\"tensors\":{";
    first = true;
    for (const VirtualTensor& t : tensors) {
        if (!first) j += ',';
        first = false;
        put_json_string(j, t.name);
        j += ":{\"type_id\":" + std::to_string(t.type) + ",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) j += ',';
            j += std::to_string(t.shape[i]);
        }
        j += "],\"section\":\"gguf\",\"offset\":" + std::to_string(t.offset) + ",\"bytes\":" +
             std::to_string(t.bytes) + "}";
    }
    j += '}';
    if (!extra_members.empty()) {
        j += ',';
        j += extra_members;
    }
    j += '}';
    return j;
}

// ---- a checkpoint's tokenizer as the pack's files ---------------------------------------------------------------------------
bool TokenizerSections::load(const std::string& dir, const TokenizerSpec& spec, std::string& err) {
    tokens.clear();
    token_types.clear();
    merges.clear();
    pre = spec.pre;
    ignore_merges = false;
    add_bos = false;
    eos = bos = pad = -1;
    chat_template.clear();
    chat_protocol.clear();
    std::string tj_text;
    const fs::path d(dir);
    bool byte_fallback = false;
    bool tekken_table = false;
    // a checkpoint keeps the Hugging Face tokenizer.json beside the shards, in tokenizer-compat/, a tiktoken table or a
    // tekken table
    const bool have_tj = read_text(dir + "/tokenizer.json", tj_text);
    if (!have_tj) {
        if (!read_text(dir + "/tokenizer-compat/tokenizer.json", tj_text)) {
            if (read_text(dir + "/tiktoken.model", tj_text)) {
                if (spec.byte_fallback) {
                    err = dir + ": a tiktoken table, not the byte-fallback BPE the model's pre-tokenizer reads";
                    return false;
                }
                if (!load_tiktoken(dir, spec.vocab_size, tokens, token_types, merges, err)) return false;
                // tiktoken merges a piece by the lowest-ranked pair whose concatenation is an entry, and a piece that is
                // an entry is that token: the vocabulary merges by whole entry only
                ignore_merges = true;
            } else if (fs::is_regular_file(d / "tekken.json")) {
                if (spec.byte_fallback) {
                    err = dir + ": a tekken table, not the byte-fallback BPE the model's pre-tokenizer reads";
                    return false;
                }
                if (!load_tekken(dir, spec.vocab_size, tokens, token_types, merges, bos, eos, pad, err)) return false;
                ignore_merges = true;
                add_bos = true;
                tekken_table = true;
            } else {
                err = dir + ": no tokenizer.json, tokenizer-compat/tokenizer.json, tiktoken.model or tekken.json";
                return false;
            }
        }
    }
    std::map<int64_t, std::string> added;      // id -> text, from the checkpoint's added_tokens
    std::map<int64_t, bool> added_special;
    if (!tokens.empty()) {
        // the tiktoken or tekken branch already built the tables; only the ids the config names are left
    } else {
        std::map<std::string, int64_t> vocab;
        std::vector<std::string> merge_pairs;
        Scan sc{tj_text};
        if (!sc.eat('{')) {
            err = "tokenizer.json: not an object";
            return false;
        }
        if (!sc.eat('}')) {
            do {
                std::string key;
                if (!sc.str(key) || !sc.eat(':')) {
                    err = "tokenizer.json: bad member";
                    return false;
                }
                if (key == "model") {
                    if (!sc.eat('{')) {
                        err = "tokenizer.json: model is not an object";
                        return false;
                    }
                    if (!sc.eat('}')) {
                        do {
                            std::string mk;
                            if (!sc.str(mk) || !sc.eat(':')) {
                                err = "tokenizer.json: bad model member";
                                return false;
                            }
                            if (mk == "vocab") {
                                if (!sc.eat('{')) {
                                    err = "tokenizer.json: vocab is not an object";
                                    return false;
                                }
                                if (!sc.eat('}')) {
                                    do {
                                        std::string tok;
                                        int64_t id = 0;
                                        if (!sc.str(tok) || !sc.eat(':') || !sc.integer(id)) {
                                            err = "tokenizer.json: bad vocab entry";
                                            return false;
                                        }
                                        vocab.emplace(std::move(tok), id);
                                    } while (sc.eat(','));
                                    if (!sc.eat('}')) {
                                        err = "tokenizer.json: unterminated vocab";
                                        return false;
                                    }
                                }
                            } else if (mk == "merges") {
                                if (!sc.eat('[')) {
                                    err = "tokenizer.json: merges is not an array";
                                    return false;
                                }
                                if (!sc.eat(']')) {
                                    do {
                                        std::string a, b;
                                        if (sc.eat('[')) {   // the newer form: a pair of strings
                                            if (!sc.str(a) || !sc.eat(',') || !sc.str(b) || !sc.eat(']')) {
                                                err = "tokenizer.json: bad merge pair";
                                                return false;
                                            }
                                        } else {
                                            std::string line;
                                            if (!sc.str(line)) {
                                                err = "tokenizer.json: bad merge";
                                                return false;
                                            }
                                            const size_t sp = line.find(' ');
                                            if (sp == std::string::npos) {
                                                err = "tokenizer.json: a merge without a space";
                                                return false;
                                            }
                                            a = line.substr(0, sp);
                                            b = line.substr(sp + 1);
                                        }
                                        merge_pairs.push_back(a + " " + b);
                                    } while (sc.eat(','));
                                    if (!sc.eat(']')) {
                                        err = "tokenizer.json: unterminated merges";
                                        return false;
                                    }
                                }
                            } else if (mk == "ignore_merges") {
                                if (!scan_bool(sc, ignore_merges)) {
                                    err = "tokenizer.json: bad ignore_merges";
                                    return false;
                                }
                            } else if (mk == "byte_fallback") {
                                if (!scan_bool(sc, byte_fallback)) {
                                    err = "tokenizer.json: bad byte_fallback";
                                    return false;
                                }
                            } else if (!skip_value(sc)) {
                                err = "tokenizer.json: bad model member";
                                return false;
                            }
                        } while (sc.eat(','));
                        if (!sc.eat('}')) {
                            err = "tokenizer.json: unterminated model";
                            return false;
                        }
                    }
                } else if (key == "added_tokens") {
                    if (!sc.eat('[')) {
                        err = "tokenizer.json: added_tokens is not an array";
                        return false;
                    }
                    if (!sc.eat(']')) {
                        do {
                            int64_t id = -1;
                            std::string content;
                            bool special = false;
                            if (!sc.eat('{')) {
                                err = "tokenizer.json: an added token is not an object";
                                return false;
                            }
                            if (!sc.eat('}')) {
                                do {
                                    std::string ak;
                                    if (!sc.str(ak) || !sc.eat(':')) {
                                        err = "tokenizer.json: bad added token";
                                        return false;
                                    }
                                    if (ak == "id") {
                                        if (!sc.integer(id)) {
                                            err = "tokenizer.json: bad added id";
                                            return false;
                                        }
                                    } else if (ak == "content") {
                                        if (!sc.str(content)) {
                                            err = "tokenizer.json: bad added content";
                                            return false;
                                        }
                                    } else if (ak == "special") {
                                        if (!scan_bool(sc, special)) {
                                            err = "tokenizer.json: bad special flag";
                                            return false;
                                        }
                                    } else if (!skip_value(sc)) {
                                        err = "tokenizer.json: bad added token member";
                                        return false;
                                    }
                                } while (sc.eat(','));
                                if (!sc.eat('}')) {
                                    err = "tokenizer.json: unterminated added token";
                                    return false;
                                }
                            }
                            if (id >= 0) {
                                added[id] = content;
                                added_special[id] = special || (content.starts_with("<|") && content.ends_with("|>"));
                            }
                        } while (sc.eat(','));
                        if (!sc.eat(']')) {
                            err = "tokenizer.json: unterminated added_tokens";
                            return false;
                        }
                    }
                } else if (key == "pre_tokenizer") {
                    // only the merge rule matters here: the pre-tokenizer is the engine's own (the adapter's)
                    if (!skip_value(sc)) {
                        err = "tokenizer.json: bad pre_tokenizer";
                        return false;
                    }
                } else if (!skip_value(sc)) {
                    err = "tokenizer.json: bad member";
                    return false;
                }
            } while (sc.eat(','));
            if (!sc.eat('}')) {
                err = "tokenizer.json: unterminated object";
                return false;
            }
        }
        if (byte_fallback != spec.byte_fallback) {
            err = dir + ": " + (spec.byte_fallback
                                    ? "the tokenizer.json is not the byte-fallback BPE the model's pre-tokenizer reads"
                                    : "the tokenizer.json is a byte-fallback BPE, which the model's pre-tokenizer does not read");
            return false;
        }
        if (spec.vocab_size <= 0) {
            err = "tokenizer.json: invalid vocabulary size";
            return false;
        }
        tokens.assign((size_t) spec.vocab_size, {});
        token_types.assign((size_t) spec.vocab_size, kTokenUnused);
        if (spec.byte_fallback) {
            // a SentencePiece-style vocabulary: a token's bytes are its text with U+2581 as a space, spelled in the
            // byte alphabet, and a `<0xNN>` token keeps its text as that one byte (type 6)
            std::map<std::string, std::string> spelled;
            for (const auto& [text, id] : vocab) {
                if (id < 0 || id >= spec.vocab_size) continue;
                if (added.find(id) != added.end()) continue;
                if (byte_fallback_value(text) >= 0) {
                    tokens[(size_t) id] = text;
                    token_types[(size_t) id] = kTokenByte;
                    continue;
                }
                const std::string s = spell(spm_bytes(text));
                tokens[(size_t) id] = s;
                token_types[(size_t) id] = kTokenNormal;
                if (!spelled.emplace(text, s).second) {
                    err = "tokenizer.json: tokens with the same bytes";
                    return false;
                }
            }
            for (size_t i = 0; i < merge_pairs.size(); ++i) {
                const size_t sp = merge_pairs[i].find(' ');
                if (sp == std::string::npos) {
                    err = "tokenizer.json: malformed merge '" + merge_pairs[i] + "' (missing space)";
                    return false;
                }
                const std::string a = merge_pairs[i].substr(0, sp), b = merge_pairs[i].substr(sp + 1);
                auto ia = spelled.find(a), ib = spelled.find(b);
                if (ia == spelled.end() || ib == spelled.end()) {
                    err = "tokenizer.json: merge '" + merge_pairs[i] + "' outside the vocabulary";
                    return false;
                }
                merges.push_back(ia->second + " " + ib->second);
            }
        } else {
            merges = std::move(merge_pairs);
            for (const auto& [text, id] : vocab) {
                if (id < 0 || id >= spec.vocab_size) continue;
                tokens[(size_t) id] = text;
                token_types[(size_t) id] = kTokenNormal;
            }
        }
        for (const auto& [id, text] : added) {
            if (id < 0 || id >= spec.vocab_size) {
                err = "tokenizer.json: an added token past the vocabulary";
                return false;
            }
            tokens[(size_t) id] = text;
            token_types[(size_t) id] = added_special[id] ? kTokenControl : kTokenUserDefined;
        }
        for (size_t i = 0; i < tokens.size(); ++i)
            if (token_types[i] == kTokenUnused) tokens[i] = "[PAD" + std::to_string(i) + "]";
    }
    // a tokenizer.json that merges only by whole entry names the pre-tokenizer that keeps a piece which is an entry; a
    // tekken table always uses the spec's pre-tokenizer
    pre = ignore_merges && !tekken_table && !spec.pre_ignore_merges.empty() ? spec.pre_ignore_merges : spec.pre;

    // ---- tokenizer_config.json: the special ids, the BOS convention and the chat template
    std::string cfg_text;
    if (read_text(dir + "/tokenizer_config.json", cfg_text)) {
        Scan sc{cfg_text};
        if (sc.eat('{') && !sc.eat('}')) {
            do {
                std::string key;
                if (!sc.str(key) || !sc.eat(':')) break;
                std::string value;
                sc.ws();
                const bool is_string = sc.s.compare(sc.i, 1, "\"") == 0 && sc.str(value);
                if (!is_string) {
                    // `add_bos_token` is a JSON boolean in a checkpoint's config, and the only non-string member read
                    if (key == "add_bos_token") {
                        if (!scan_bool(sc, add_bos)) break;
                    } else if (!skip_value(sc)) {
                        break;
                    }
                } else if (key == "eos_token" || key == "bos_token" || key == "pad_token") {
                    const int64_t id = find(value);
                    if (key == "eos_token") eos = id;
                    else if (key == "bos_token") bos = id;
                    else pad = id;
                } else if (key == "add_bos_token") {
                    add_bos = value == "true";
                } else if (key == "chat_template") {
                    chat_template = value;
                }
            } while (sc.eat(','));
        }
    }
    if (eos < 0) eos = spec.eos_hint;
    std::string tpl_file;
    if (read_text(dir + "/chat_template.jinja", tpl_file)) {
        chat_template = tpl_file;
        if (!chat_template.empty() && chat_template.back() == '\n') chat_template.pop_back();
    }

    // ---- the pack's four files
    std::string v;
    v.reserve(tokens.size() * 12);
    v += '{';
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) v += ',';
        put_json_string(v, tokens[i]);
        v += ':' + std::to_string(i);
    }
    v += '}';
    vocab_json = std::move(v);
    merges_txt.clear();
    for (size_t i = 0; i < merges.size(); ++i) {
        if (i > 0) merges_txt += '\n';
        merges_txt += merges[i];
    }
    token_type_json = "[";
    for (size_t i = 0; i < token_types.size(); ++i) {
        if (i > 0) token_type_json += ',';
        token_type_json += std::to_string(token_types[i]);
    }
    token_type_json += ']';
    std::string cfg = "{\"model\": \"gpt2\", \"pre\": \"" + pre + "\", \"vocab_size\": " +
                      std::to_string(tokens.size()) + ", \"n_merges\": " + std::to_string(merges.size()) +
                      ", \"special_ids\": [";
    bool first = true;
    for (size_t i = 0; i < token_types.size(); ++i) {
        if (token_types[i] != kTokenControl && token_types[i] != kTokenUserDefined) continue;
        if (!first) cfg += ", ";
        first = false;
        cfg += std::to_string(i);
    }
    cfg += "], \"add_bos_token\": ";
    cfg += add_bos ? "true" : "false";
    cfg += '}';
    tokenizer_config_json = std::move(cfg);
    return true;
}

int64_t TokenizerSections::find(const std::string& text) const {
    for (size_t i = 0; i < tokens.size(); ++i)
        if (tokens[i] == text) return (int64_t) i;
    return -1;
}

void TokenizerSections::metadata(std::map<std::string, MetaValue>& out) const {
    out["tokenizer.ggml.model"] = meta_string("gpt2");
    out["tokenizer.ggml.pre"] = meta_string(pre);
    out["tokenizer.ggml.tokens"] = meta_strings(tokens);
    out["tokenizer.ggml.token_type"] = meta_ints(token_types);
    out["tokenizer.ggml.merges"] = meta_strings(merges);
    if (eos >= 0) out["tokenizer.ggml.eos_token_id"] = meta_i32(eos);
    if (pad >= 0) out["tokenizer.ggml.padding_token_id"] = meta_i32(pad);
    if (bos >= 0) out["tokenizer.ggml.bos_token_id"] = meta_i32(bos);
    out["tokenizer.ggml.add_bos_token"] = meta_bool(add_bos);
    if (!chat_template.empty()) out["tokenizer.chat_template"] = meta_string(chat_template);
    if (!chat_protocol.empty()) out["tokenizer.chat_protocol"] = meta_string(chat_protocol);
}

std::string TokenizerSections::summary() const {
    return std::to_string(tokens.size()) + " tokens, " + std::to_string(merges.size()) + " merges, pre " + pre +
           ", eos " + std::to_string(eos) + (chat_template.empty() ? "" : ", chat template");
}

}  // namespace moengine::safetensors
