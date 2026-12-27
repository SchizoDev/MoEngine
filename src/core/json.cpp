// src/core/json.cpp - unified RFC-8259 JSON parser and serializer.
#include "moengine/json.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace moengine {

namespace json {

void append_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[c >> 4]);
                    out.push_back(kHex[c & 15]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

std::string quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    append_escaped(out, s);
    return out;
}

}  // namespace json

namespace {

std::string format_canonical_number(const Json& v) {
    if (v.type == Json::Type::Int) {
        if (v.neg) return "-" + std::to_string(v.u);
        return std::to_string(v.u);
    }
    if (!v.raw_num.empty() && v.raw_num.find_first_of(".eE") == std::string::npos) {
        // Oversized integer literal parsed into Float: preserve exact integer digits if they fit u64/i64.
        char* endp = nullptr;
        errno = 0;
        if (v.raw_num[0] != '-') {
            const unsigned long long u = std::strtoull(v.raw_num.c_str(), &endp, 10);
            if (errno == 0 && endp == v.raw_num.c_str() + v.raw_num.size()) return std::to_string(u);
        } else {
            const long long i = std::strtoll(v.raw_num.c_str(), &endp, 10);
            if (errno == 0 && endp == v.raw_num.c_str() + v.raw_num.size()) return std::to_string(i);
        }
    }
    const double d = v.f;
    if (!std::isfinite(d)) return v.raw_num.empty() ? "0" : v.raw_num;
    if (d == 0.0) return std::signbit(d) ? "-0.0" : "0.0";
    char buf[64];
    for (int prec = 0; prec < 17; ++prec) {
        std::snprintf(buf, sizeof buf, "%.*e", prec, std::fabs(d));
        if (std::strtod(buf, nullptr) == std::fabs(d)) break;
    }
    const std::string mant(buf);
    const size_t epos = mant.find('e');
    if (epos == std::string::npos) return v.raw_num.empty() ? "0" : v.raw_num;
    const int exp10 = std::atoi(mant.c_str() + epos + 1);
    std::string digits;
    for (size_t i = 0; i < epos; ++i) {
        if (mant[i] != '.') digits.push_back(mant[i]);
    }
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int k = static_cast<int>(digits.size());
    const int dec = exp10 - (k - 1);
    const int n = k + dec;
    std::string o = d < 0.0 ? "-" : "";
    if (dec >= 0 && n <= 15) {
        o += digits + std::string(static_cast<size_t>(dec), '0') + ".0";
    } else if (0 < n && n <= 15) {
        o += digits.substr(0, static_cast<size_t>(n)) + "." + digits.substr(static_cast<size_t>(n));
    } else if (-4 < n && n <= 0) {
        o += "0." + std::string(static_cast<size_t>(-n), '0') + digits;
    } else {
        o += digits.substr(0, 1);
        if (k > 1) o += "." + digits.substr(1);
        const int e = n - 1;
        o += e < 0 ? "e-" : "e+";
        const int ae = e < 0 ? -e : e;
        if (ae < 10) o += "0";
        o += std::to_string(ae);
    }
    return o;
}

void dump_into(std::string& out, const Json& v, bool preserve_order, bool canonical_numbers) {
    switch (v.type) {
        case Json::Type::Null:
            out += "null";
            return;
        case Json::Type::Bool:
            out += v.b ? "true" : "false";
            return;
        case Json::Type::Int:
            if (v.neg) out.push_back('-');
            out += std::to_string(v.u);
            return;
        case Json::Type::Float:
            if (canonical_numbers) {
                out += format_canonical_number(v);
                return;
            }
            if (!std::isfinite(v.f)) {
                out += "null";
                return;
            }
            {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", v.f);
                out += buf;
            }
            return;
        case Json::Type::String:
            json::append_escaped(out, v.s);
            return;
        case Json::Type::Array:
            out.push_back('[');
            for (size_t idx = 0; idx < v.items.size(); ++idx) {
                if (idx > 0) out.push_back(',');
                dump_into(out, v.items[idx], preserve_order, canonical_numbers);
            }
            out.push_back(']');
            return;
        case Json::Type::Object: {
            out.push_back('{');
            bool first = true;
            if (preserve_order && v.key_order.size() == v.members.size()) {
                for (const std::string& k : v.key_order) {
                    const auto it = v.members.find(k);
                    if (it == v.members.end()) continue;
                    if (!first) out.push_back(',');
                    first = false;
                    json::append_escaped(out, it->first);
                    out.push_back(':');
                    dump_into(out, it->second, preserve_order, canonical_numbers);
                }
            } else {
                for (const auto& [k, val] : v.members) {
                    if (!first) out.push_back(',');
                    first = false;
                    json::append_escaped(out, k);
                    out.push_back(':');
                    dump_into(out, val, preserve_order, canonical_numbers);
                }
            }
            out.push_back('}');
            return;
        }
    }
}

struct Parser {
    std::string_view s;
    size_t i = 0;
    JsonParseOptions opts;
    std::string err;

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }

    bool fail(const char* what) {
        if (err.empty()) err = std::string(what) + " at byte " + std::to_string(i);
        return false;
    }

    bool hex4(uint32_t& v) {
        if (i + 4 > s.size()) return fail("bad \\u escape");
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            int d = -1;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else return fail("bad \\u escape");
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        return true;
    }

    bool parse_string(std::string& out) {
        if (i >= s.size() || s[i] != '"') return fail("expected '\"'");
        ++i;
        out.clear();
        while (i < s.size()) {
            const unsigned char c = static_cast<unsigned char>(s[i++]);
            if (c == '"') return true;
            if (opts.reject_control_chars && c < 0x20u) return fail("unescaped control character in string");
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (i >= s.size()) break;
            const char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t c1 = 0;
                    if (!hex4(c1)) return false;
                    if (c1 >= 0xD800u && c1 < 0xDC00u) {
                        if (i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            const size_t save = i;
                            i += 2;
                            uint32_t c2 = 0;
                            if (!hex4(c2)) return false;
                            if (c2 >= 0xDC00u && c2 < 0xE000u) {
                                c1 = 0x10000u + ((c1 - 0xD800u) << 10) + (c2 - 0xDC00u);
                            } else if (opts.strict_surrogates) {
                                return fail("invalid low surrogate");
                            } else {
                                i = save;
                                c1 = 0xFFFDu;
                            }
                        } else if (opts.strict_surrogates) {
                            return fail("unpaired high surrogate");
                        } else {
                            c1 = 0xFFFDu;
                        }
                    } else if (c1 >= 0xDC00u && c1 < 0xE000u) {
                        if (opts.strict_surrogates) {
                            return fail("unpaired low surrogate");
                        }
                        c1 = 0xFFFDu;
                    }
                    json::put_utf8(out, c1);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }

    bool parse_number(Json& v) {
        const size_t start = i;
        bool neg = false;
        if (i < s.size() && s[i] == '-') {
            neg = true;
            ++i;
        }
        const size_t digits = i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad number");
        if (s[i] == '0') {
            ++i;
            if (opts.reject_control_chars && i < s.size() && s[i] >= '0' && s[i] <= '9') {
                return fail("leading zero in number");
            }
        } else {
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        bool is_float = false;
        if (i < s.size() && s[i] == '.') {
            is_float = true;
            ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad number");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            is_float = true;
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad number");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        std::string tok(s.substr(start, i - start));
        if (!is_float) {
            constexpr uint64_t kMaxNeg = uint64_t(1) << 63;
            constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
            const uint64_t limit = neg ? kMaxNeg : kMaxU64;
            uint64_t val = 0;
            bool fits = true;
            for (size_t q = digits; q < i; ++q) {
                const uint64_t d = static_cast<uint64_t>(s[q] - '0');
                if (val > (limit - d) / 10) {
                    fits = false;
                    break;
                }
                val = val * 10 + d;
            }
            if (fits) {
                v.type = Json::Type::Int;
                v.neg = neg && val != 0;
                v.u = val;
                v.raw_num = std::move(tok);
                return true;
            }
        }
        char* endp = nullptr;
        errno = 0;
        const double d = std::strtod(tok.c_str(), &endp);
        if (opts.strict_surrogates && (errno != 0 || endp != tok.c_str() + tok.size() || !std::isfinite(d))) {
            return fail("number out of range");
        }
        v.type = Json::Type::Float;
        v.f = d;
        v.raw_num = std::move(tok);
        return true;
    }

    bool parse_value(Json& v, int depth) {
        if (depth > opts.max_depth) return fail("nesting too deep");
        ws();
        if (i >= s.size()) return fail("unexpected end");
        const char c = s[i];
        if (c == '{') {
            ++i;
            v.type = Json::Type::Object;
            ws();
            if (i < s.size() && s[i] == '}') {
                ++i;
                return true;
            }
            for (;;) {
                ws();
                if (i >= s.size() || s[i] != '"') return fail("expected a key");
                std::string key;
                if (!parse_string(key)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return fail("expected ':'");
                ++i;
                Json child;
                if (!parse_value(child, depth + 1)) return false;
                v.set(key, std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == '}') {
                    ++i;
                    return true;
                }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++i;
            v.type = Json::Type::Array;
            ws();
            if (i < s.size() && s[i] == ']') {
                ++i;
                return true;
            }
            for (;;) {
                Json child;
                if (!parse_value(child, depth + 1)) return false;
                if (opts.max_array_items == 0 || v.items.size() < opts.max_array_items) {
                    v.items.push_back(std::move(child));
                }
                ++v.count;
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == ']') {
                    ++i;
                    return true;
                }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            v.type = Json::Type::String;
            return parse_string(v.s);
        }
        if (s.substr(i, 4) == "true") {
            i += 4;
            v.type = Json::Type::Bool;
            v.b = true;
            return true;
        }
        if (s.substr(i, 5) == "false") {
            i += 5;
            v.type = Json::Type::Bool;
            v.b = false;
            return true;
        }
        if (s.substr(i, 4) == "null") {
            i += 4;
            v.type = Json::Type::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(v);
        return fail("unexpected character");
    }
};

}  // namespace

bool Json::is_integer_literal() const {
    if (type == Type::Int) return true;
    if (type == Type::Float && !raw_num.empty()) {
        return raw_num.find_first_of(".eE") == std::string::npos;
    }
    return false;
}

bool Json::parse_int64(int64_t& out) const {
    if (type == Type::Int) {
        if (neg) {
            constexpr uint64_t kMaxNeg = uint64_t(1) << 63;
            if (u > kMaxNeg) return false;
            out = static_cast<int64_t>(uint64_t(0) - u);
            return true;
        }
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        out = static_cast<int64_t>(u);
        return true;
    }
    if (type == Type::Float && !raw_num.empty() && raw_num.find_first_of(".eE") == std::string::npos) {
        errno = 0;
        char* endp = nullptr;
        const long long v = std::strtoll(raw_num.c_str(), &endp, 10);
        if (errno == 0 && endp == raw_num.c_str() + raw_num.size()) {
            out = static_cast<int64_t>(v);
            return true;
        }
    }
    return false;
}

const Json* Json::get(const std::string& key) const {
    if (type != Type::Object) return nullptr;
    const auto it = members.find(key);
    return it == members.end() ? nullptr : &it->second;
}

void Json::set(const std::string& key, Json v) {
    type = Type::Object;
    auto [it, inserted] = members.insert_or_assign(key, std::move(v));
    if (inserted) key_order.push_back(it->first);
}

void Json::push_back(Json v) {
    type = Type::Array;
    items.push_back(std::move(v));
    ++count;
}

std::vector<std::string> Json::ordered_keys() const {
    if (type != Type::Object) return {};
    if (key_order.size() == members.size()) return key_order;
    std::vector<std::string> out;
    out.reserve(members.size());
    for (const auto& [k, _] : members) out.push_back(k);
    return out;
}

double Json::num() const {
    if (type == Type::Float) return f;
    if (type == Type::Int) return neg ? -static_cast<double>(u) : static_cast<double>(u);
    return 0.0;
}

int64_t Json::i64() const {
    if (type == Type::Float) return static_cast<int64_t>(f);
    return neg ? static_cast<int64_t>(uint64_t(0) - u) : static_cast<int64_t>(u);
}

std::string Json::dump(bool preserve_order, bool canonical_numbers) const {
    std::string out;
    out.reserve(64);
    dump_into(out, *this, preserve_order, canonical_numbers);
    return out;
}

bool parse_json(std::string_view text, Json& out, std::string& err, JsonParseOptions opts) {
    Parser ps{text, 0, opts, {}};
    out = Json{};
    if (!ps.parse_value(out, 0)) {
        err = "json: " + ps.err;
        return false;
    }
    ps.ws();
    if (ps.i != text.size()) {
        err = "json: trailing data at byte " + std::to_string(ps.i);
        return false;
    }
    return true;
}

}  // namespace moengine
