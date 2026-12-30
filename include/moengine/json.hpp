// include/moengine/json.hpp - unified JSON value, RFC-8259 parser/serializer, and forward scanner/UTF-8 helpers.
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace moengine {

namespace json {

/// Appends Unicode code point `cp` encoded as UTF-8 to `out` (replaces surrogate/out-of-range code points with U+FFFD).
inline void put_utf8(std::string& out, uint32_t cp) {
    if ((cp >= 0xD800u && cp < 0xE000u) || cp > 0x10FFFFu) cp = 0xFFFDu;
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

/// Decodes the next UTF-8 code point at `s[i]` and advances `i` (a stray byte returns its own value).
inline uint32_t next_cp(std::string_view s, size_t& i) {
    const uint8_t c = static_cast<uint8_t>(s[i++]);
    int extra = c >= 0xF0u ? 3 : c >= 0xE0u ? 2 : c >= 0xC0u ? 1 : 0;
    uint32_t v = extra == 3 ? (c & 0x07u) : extra == 2 ? (c & 0x0Fu) : extra == 1 ? (c & 0x1Fu) : c;
    while (extra > 0) {
        if (i >= s.size()) return 0xFFFDu;
        const uint8_t cont = static_cast<uint8_t>(s[i]);
        if ((cont & 0xC0u) != 0x80u) return 0xFFFDu;
        ++i;
        --extra;
        v = (v << 6) | (cont & 0x3Fu);
    }
    if (v >= 0xD800u && v <= 0xDFFFu) return 0xFFFDu;
    return v;
}

/// Escapes `s` as an RFC-8259 JSON string literal (including surrounding quotes) and appends it to `out`.
void append_escaped(std::string& out, std::string_view s);

/// Returns `s` formatted as an RFC-8259 JSON string literal (including surrounding quotes).
std::string quote(std::string_view s);

/// Lightweight forward scanner for flat JSON shapes (tokenizer vocab/merges and safetensors headers).
struct Scan {
    std::string_view s;
    size_t i = 0;

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i;
    }
    bool eat(char c) {
        ws();
        if (i < s.size() && s[i] == c) {
            ++i;
            return true;
        }
        return false;
    }
    bool str(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] != '\\') {
                out.push_back(s[i++]);
                continue;
            }
            if (++i >= s.size()) return false;
            const char e = s[i++];
            switch (e) {
                case 'n': out.push_back('\n'); break;
                case 't': out.push_back('\t'); break;
                case 'r': out.push_back('\r'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'u': {
                    auto hex4 = [&](uint32_t& v) {
                        if (i + 4 > s.size()) return false;
                        v = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = s[i + static_cast<size_t>(k)];
                            const int d = h >= '0' && h <= '9'   ? h - '0'
                                          : h >= 'a' && h <= 'f' ? h - 'a' + 10
                                          : h >= 'A' && h <= 'F' ? h - 'A' + 10
                                                                 : -1;
                            if (d < 0) return false;
                            v = v * 16 + static_cast<uint32_t>(d);
                        }
                        i += 4;
                        return true;
                    };
                    uint32_t v = 0;
                    if (!hex4(v)) return false;
                    if (v >= 0xD800u && v < 0xDC00u && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        i += 2;
                        uint32_t lo = 0;
                        if (!hex4(lo)) return false;
                        v = 0x10000u + ((v - 0xD800u) << 10) + (lo - 0xDC00u);
                    }
                    put_utf8(out, v);
                    break;
                }
                default: out.push_back(e); break;  // " \ /
            }
        }
        if (i >= s.size()) return false;
        ++i;
        return true;
    }
    bool integer(int64_t& v) {
        ws();
        const size_t b = i;
        v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            const int d = s[i++] - '0';
            if (v > (INT64_MAX - d) / 10) return false;
            v = v * 10 + d;
        }
        return i > b;
    }
};

}  // namespace json

/// Unified JSON value type supporting exact 64-bit signed/unsigned integers, optional bounded array capture for
/// huge metadata tables, source-order key preservation for JSON Schema generation, and compact serialization.
struct Json {
    enum class Type { Null, Bool, Int, Float, String, Array, Object };
    static constexpr size_t kJsonArrayKeep = 64;

    Type type = Type::Null;
    bool b = false;
    bool neg = false;                     ///< Int: value is -u
    uint64_t u = 0;                       ///< Int: magnitude
    double f = 0.0;                       ///< Float
    std::string s;                        ///< String payload
    std::string raw_num;                  ///< Optional exact source text for parsed numeric literals
    std::vector<Json> items;              ///< Array elements
    uint64_t count = 0;                   ///< Array real length (may exceed items.size() when max_array_items > 0)
    std::map<std::string, Json> members;  ///< Object members (fast lookup by key)
    std::vector<std::string> key_order;   ///< Object member insertion order

    static Json make_null() { return Json{}; }
    static Json make_bool(bool v) {
        Json j;
        j.type = Type::Bool;
        j.b = v;
        return j;
    }
    static Json make_int(int64_t v) {
        Json j;
        j.type = Type::Int;
        if (v < 0) {
            j.neg = true;
            j.u = static_cast<uint64_t>(0) - static_cast<uint64_t>(v);
        } else {
            j.neg = false;
            j.u = static_cast<uint64_t>(v);
        }
        return j;
    }
    static Json make_uint(uint64_t v) {
        Json j;
        j.type = Type::Int;
        j.neg = false;
        j.u = v;
        return j;
    }
    static Json make_float(double v) {
        Json j;
        j.type = Type::Float;
        j.f = v;
        return j;
    }
    static Json make_string(std::string v) {
        Json j;
        j.type = Type::String;
        j.s = std::move(v);
        return j;
    }
    static Json make_array(std::vector<Json> v = {}) {
        Json j;
        j.type = Type::Array;
        j.count = v.size();
        j.items = std::move(v);
        return j;
    }
    static Json make_object(std::map<std::string, Json> v = {}) {
        Json j;
        j.type = Type::Object;
        j.key_order.reserve(v.size());
        for (const auto& [k, _] : v) j.key_order.push_back(k);
        j.members = std::move(v);
        return j;
    }

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_true() const { return type == Type::Bool && b; }
    bool is_int() const { return type == Type::Int; }
    bool is_float() const { return type == Type::Float; }
    bool is_number() const { return type == Type::Int || type == Type::Float; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }
    bool is(Type t) const { return type == t; }

    /// Returns true if this value is a number without a fractional part or exponent in its source literal.
    bool is_integer_literal() const;

    /// Strict 64-bit signed integer extraction; returns false if non-integer or out of int64 range.
    bool parse_int64(int64_t& out) const;

    const Json* get(const std::string& key) const;
    bool contains(const std::string& key) const { return get(key) != nullptr; }

    /// Inserts or replaces an object member, preserving insertion order in `key_order`.
    void set(const std::string& key, Json v);

    /// Appends an element to an array and keeps `count` synchronized.
    void push_back(Json v);

    /// Returns object keys in insertion order (falling back to sorted `members` keys if `members` was mutated directly).
    std::vector<std::string> ordered_keys() const;

    double num() const;
    double as_double() const { return num(); }
    int64_t i64() const;
    uint64_t u64() const { return u; }

    /// Serializes to compact UTF-8 JSON. When `canonical_numbers` is true, floats use shortest decimal form suitable
    /// for grammar constants and object members preserve insertion order.
    std::string dump(bool preserve_order = false, bool canonical_numbers = false) const;

    static std::string quote(std::string_view in) { return json::quote(in); }
};

struct JsonParseOptions {
    size_t max_array_items = 0;       ///< 0 = unbounded; >0 caps stored `items` while keeping full `count`
    int max_depth = 128;              ///< Maximum container nesting depth
    bool reject_control_chars = true; ///< Reject unescaped 0x00..0x1F inside strings (RFC 8259)
    bool strict_surrogates = false;   ///< Reject unpaired UTF-16 surrogates instead of passing through
};

/// Parses a complete UTF-8 JSON document into `out`. Returns false with `err` on syntax error.
bool parse_json(std::string_view text, Json& out, std::string& err, JsonParseOptions opts = {});

/// Appends `s` escaped as a JSON string literal (including quotes).
inline void append_json_string(std::string& out, std::string_view s) { json::append_escaped(out, s); }

/// Serializes `v` to compact UTF-8 JSON.
inline std::string dump_json(const Json& v, bool preserve_order = false, bool canonical_numbers = false) {
    return v.dump(preserve_order, canonical_numbers);
}

}  // namespace moengine
