// src/program/server/grammar_wire.cpp - response_format/tools/guided GBNF grammar & logit_bias wire encoders.
#include "dialect_internal.hpp"

#include <cerrno>
#include <limits>

namespace moengine::program::serve_cpp {
namespace {

std::string encode_grammar_json(const moengine::Json& spec) {
    std::string raw = dump_json(spec);
    std::string out;
    out.reserve(raw.size() + 32);
    for (char c : raw) {
        if (c == ' ') out += "\\u0020";
        else out.push_back(c);
    }
    return out;
}

// -----------------------------------------------------------------------------
// GBNF helpers for native guided decoding
// -----------------------------------------------------------------------------

std::string gbnf_text_char(unsigned char ch) {
    if (ch == '"') return "\\\"";
    if (ch == '\\') return "\\\\";
    if (ch == '\n') return "\\n";
    if (ch == '\r') return "\\r";
    if (ch == '\t') return "\\t";
    if (ch < 0x20 || ch == 0x7f) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned>(ch));
        return buf;
    }
    return std::string(1, static_cast<char>(ch));
}

std::string gbnf_literal(const std::string& text) {
    std::string out = "\"";
    for (unsigned char c : text) out += gbnf_text_char(c);
    out.push_back('"');
    return out;
}

std::string gbnf_class_char(unsigned char ch) {
    if (ch == ']' || ch == '-' || ch == '\\') {
        return std::string("\\") + static_cast<char>(ch);
    }
    if (ch == '^') return "\\x5e";
    if (ch < 0x20 || ch >= 0x7f) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned>(ch));
        return buf;
    }
    return std::string(1, static_cast<char>(ch));
}

struct RegexToGbnf {
    std::string pat;
    size_t pos = 0;
    std::string err;

    bool parse_escape_char(unsigned char& out_ch) {
        if (pos >= pat.size()) {
            err = "guided_regex: trailing backslash";
            return false;
        }
        const char c = pat[pos++];
        switch (c) {
            case 'n': out_ch = '\n'; return true;
            case 'r': out_ch = '\r'; return true;
            case 't': out_ch = '\t'; return true;
            case 'f': out_ch = '\f'; return true;
            case 'v': out_ch = '\v'; return true;
            case 'a': out_ch = '\a'; return true;
            case '0': out_ch = '\0'; return true;
            case 'x': {
                if (pos + 2 > pat.size()) {
                    err = "guided_regex: short \\x escape";
                    return false;
                }
                char hex[3] = {pat[pos], pat[pos + 1], '\0'};
                char* ep = nullptr;
                unsigned long v = std::strtoul(hex, &ep, 16);
                if (!ep || *ep != '\0') {
                    err = "guided_regex: invalid \\x escape";
                    return false;
                }
                pos += 2;
                out_ch = static_cast<unsigned char>(v);
                return true;
            }
            default:
                out_ch = static_cast<unsigned char>(c);
                return true;
        }
    }

    std::string parse_char_class() {
        ++pos;  // skip '['
        bool neg = false;
        if (pos < pat.size() && pat[pos] == '^') {
            neg = true;
            ++pos;
        }
        std::string parts;
        bool first = true;
        while (pos < pat.size()) {
            if (pat[pos] == ']' && !first) {
                ++pos;
                return "[" + std::string(neg ? "^" : "") + parts + "]";
            }
            first = false;
            if (pat[pos] == '\\') {
                ++pos;
                if (pos >= pat.size()) {
                    err = "guided_regex: unterminated character class";
                    return {};
                }
                const char ec = pat[pos];
                if (ec == 'd' || ec == 'w' || ec == 's') {
                    ++pos;
                    if (ec == 'd') parts += "0-9";
                    else if (ec == 'w') parts += "0-9A-Za-z_";
                    else parts += " \\t\\n\\r\\f\\v";
                    continue;
                }
                if (ec == 'D' || ec == 'W' || ec == 'S') {
                    err = "guided_regex: negated class escape inside [...] is not supported";
                    return {};
                }
                unsigned char ch = 0;
                if (!parse_escape_char(ch)) return {};
                parts += gbnf_class_char(ch);
            } else {
                const unsigned char ch = static_cast<unsigned char>(pat[pos++]);
                if (pos + 1 < pat.size() && pat[pos] == '-' && pat[pos + 1] != ']') {
                    ++pos;  // skip '-'
                    unsigned char hi = 0;
                    if (pat[pos] == '\\') {
                        ++pos;
                        if (!parse_escape_char(hi)) return {};
                    } else {
                        hi = static_cast<unsigned char>(pat[pos++]);
                    }
                    parts += gbnf_class_char(ch) + "-" + gbnf_class_char(hi);
                } else {
                    parts += gbnf_class_char(ch);
                }
            }
        }
        err = "guided_regex: unterminated '['";
        return {};
    }

    int depth = 0;
    static constexpr int kMaxDepth = 64;
    static constexpr size_t kMaxOutputBytes = 64u << 10;

    std::string parse_atom() {
        if (pos >= pat.size()) return {};
        const char c = pat[pos];
        if (c == '(') {
            if (++depth > kMaxDepth) {
                err = "guided_regex: nesting depth exceeds limit (64)";
                return {};
            }
            struct DepthGuard {
                int& d;
                ~DepthGuard() { --d; }
            } dg{depth};
            ++pos;
            if (pos < pat.size() && pat[pos] == '?') {
                if (pos + 1 < pat.size() && pat[pos + 1] == ':') {
                    pos += 2;
                } else if (pos + 2 < pat.size() && pat[pos + 1] == 'P' && pat[pos + 2] == '<') {
                    const size_t gt = pat.find('>', pos + 3);
                    if (gt == std::string::npos) {
                        err = "guided_regex: unterminated named group";
                        return {};
                    }
                    pos = gt + 1;
                } else {
                    err = "guided_regex: lookaround or inline flags (?...) are not supported";
                    return {};
                }
            }
            std::string inner = parse_alt();
            if (!err.empty()) return {};
            if (pos >= pat.size() || pat[pos] != ')') {
                err = "guided_regex: unmatched '('";
                return {};
            }
            ++pos;
            if (inner.size() + 2 > kMaxOutputBytes) {
                err = "guided_regex: expanded grammar exceeds size limit";
                return {};
            }
            return "(" + inner + ")";
        }
        if (c == '[') return parse_char_class();
        if (c == '.') {
            ++pos;
            return "[^\\n]";
        }
        if (c == '\\') {
            ++pos;
            if (pos >= pat.size()) {
                err = "guided_regex: trailing backslash";
                return {};
            }
            const char ec = pat[pos];
            if (ec == 'd') { ++pos; return "[0-9]"; }
            if (ec == 'D') { ++pos; return "[^0-9]"; }
            if (ec == 'w') { ++pos; return "[0-9A-Za-z_]"; }
            if (ec == 'W') { ++pos; return "[^0-9A-Za-z_]"; }
            if (ec == 's') { ++pos; return "[ \\t\\n\\r\\f\\v]"; }
            if (ec == 'S') { ++pos; return "[^ \\t\\n\\r\\f\\v]"; }
            if (ec == 'b' || ec == 'B' || (ec >= '1' && ec <= '9')) {
                err = "guided_regex: word boundaries and backreferences are not supported";
                return {};
            }
            unsigned char ch = 0;
            if (!parse_escape_char(ch)) return {};
            return "\"" + gbnf_text_char(ch) + "\"";
        }
        ++pos;
        return "\"" + gbnf_text_char(static_cast<unsigned char>(c)) + "\"";
    }

    std::string parse_quantified() {
        std::string atom = parse_atom();
        if (!err.empty() || atom.empty()) return atom;
        if (pos >= pat.size()) return atom;
        const char q = pat[pos];
        if (q == '*' || q == '+' || q == '?') {
            ++pos;
            if (pos < pat.size() && pat[pos] == '?') ++pos;  // non-greedy suffix
            return "(" + atom + ")" + q;
        }
        if (q == '{') {
            const size_t close = pat.find('}', pos + 1);
            if (close == std::string::npos) {
                err = "guided_regex: unterminated '{'";
                return {};
            }
            const std::string body = pat.substr(pos + 1, close - pos - 1);
            pos = close + 1;
            if (pos < pat.size() && pat[pos] == '?') ++pos;
            int lo = 0, hi = -1;
            const size_t comma = body.find(',');
            char* ep = nullptr;
            if (comma == std::string::npos) {
                lo = static_cast<int>(std::strtol(body.c_str(), &ep, 10));
                if (!ep || *ep != '\0' || lo < 0 || lo > 512) {
                    err = "guided_regex: invalid repeat count";
                    return {};
                }
                hi = lo;
            } else {
                auto is_digits = [](const std::string& s) {
                    if (s.empty()) return false;
                    for (unsigned char c : s) {
                        if (c < '0' || c > '9') return false;
                    }
                    return true;
                };
                const std::string s1 = body.substr(0, comma);
                const std::string s2 = body.substr(comma + 1);
                if (!s1.empty()) {
                    if (!is_digits(s1)) {
                        err = "guided_regex: invalid repeat lower bound";
                        return {};
                    }
                    errno = 0;
                    const long lv = std::strtol(s1.c_str(), &ep, 10);
                    if (errno == ERANGE || !ep || *ep != '\0' || lv < 0 || lv > 512) {
                        err = "guided_regex: invalid repeat lower bound";
                        return {};
                    }
                    lo = static_cast<int>(lv);
                } else {
                    lo = 0;
                }
                if (!s2.empty()) {
                    if (!is_digits(s2)) {
                        err = "guided_regex: invalid repeat upper bound";
                        return {};
                    }
                    errno = 0;
                    const long hv = std::strtol(s2.c_str(), &ep, 10);
                    if (errno == ERANGE || !ep || *ep != '\0' || hv < lo || hv > 512) {
                        err = "guided_regex: invalid repeat upper bound";
                        return {};
                    }
                    hi = static_cast<int>(hv);
                } else if (lo > 512) {
                    err = "guided_regex: repeat count exceeds limit (512)";
                    return {};
                }
            }
            std::string rep;
            for (int i = 0; i < lo; ++i) {
                if (rep.size() + atom.size() + 4 > kMaxOutputBytes) {
                    err = "guided_regex: expanded grammar exceeds size limit";
                    return {};
                }
                if (!rep.empty()) rep += " ";
                rep += atom;
            }
            if (hi < 0) {
                if (rep.size() + atom.size() + 6 > kMaxOutputBytes) {
                    err = "guided_regex: expanded grammar exceeds size limit";
                    return {};
                }
                if (!rep.empty()) rep += " ";
                rep += "(" + atom + ")*";
            } else {
                for (int i = lo; i < hi; ++i) {
                    if (rep.size() + atom.size() + 6 > kMaxOutputBytes) {
                        err = "guided_regex: expanded grammar exceeds size limit";
                        return {};
                    }
                    if (!rep.empty()) rep += " ";
                    rep += "(" + atom + ")?";
                }
            }
            return rep.empty() ? "\"\"" : "(" + rep + ")";
        }
        return atom;
    }

    std::string parse_seq() {
        std::vector<std::string> items;
        while (pos < pat.size() && pat[pos] != '|' && pat[pos] != ')') {
            std::string it = parse_quantified();
            if (!err.empty()) return {};
            if (!it.empty()) items.push_back(std::move(it));
        }
        if (items.empty()) return "\"\"";
        std::string out;
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0) out += " ";
            out += items[i];
        }
        return out;
    }

    std::string parse_alt() {
        std::vector<std::string> branches;
        branches.push_back(parse_seq());
        if (!err.empty()) return {};
        while (pos < pat.size() && pat[pos] == '|') {
            ++pos;
            branches.push_back(parse_seq());
            if (!err.empty()) return {};
        }
        std::string out;
        for (size_t i = 0; i < branches.size(); ++i) {
            if (i > 0) out += " | ";
            out += branches[i];
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// Tool markup parsing helpers (ATEM XML, opensource XML, ChatML XML/JSON, bracket calls)
// -----------------------------------------------------------------------------


}  // namespace

bool choice_to_gbnf(const std::vector<std::string>& choices, std::string& out_gbnf, std::string& out_err) {
    out_gbnf.clear();
    if (choices.empty()) {
        out_err = "guided_choice: at least one choice";
        return false;
    }
    std::string body;
    for (size_t i = 0; i < choices.size(); ++i) {
        if (choices[i].empty()) {
            out_err = "guided_choice: each choice must be a non-empty string";
            return false;
        }
        if (i > 0) body += " | ";
        body += gbnf_literal(choices[i]);
    }
    out_gbnf = "root ::= " + body + "\n";
    return true;
}

bool regex_to_gbnf(const std::string& pattern, std::string& out_gbnf, std::string& out_err) {
    out_gbnf.clear();
    if (pattern.empty()) {
        out_err = "guided_regex: pattern must be a non-empty string";
        return false;
    }
    std::string p = pattern;
    if (!p.empty() && p.front() == '^') p.erase(0, 1);
    if (!p.empty() && p.back() == '$' && (p.size() < 2 || p[p.size() - 2] != '\\')) p.pop_back();
    RegexToGbnf conv{p, 0, {}};
    std::string expr = conv.parse_alt();
    if (!conv.err.empty()) {
        out_err = conv.err;
        return false;
    }
    if (conv.pos != conv.pat.size()) {
        out_err = "guided_regex: unexpected trailing characters in pattern";
        return false;
    }
    out_gbnf = "root ::= " + expr + "\n";
    return true;
}

bool build_grammar_wire(const moengine::Json& body, bool grammar_enabled, std::string& out_wire, std::string& out_err) {
    out_wire.clear();
    // 1. Check guided_* and structured_outputs (vLLM spelling)
    std::string guided_key;
    const moengine::Json* guided_val = nullptr;
    int guided_count = 0;

    if (const moengine::Json* so = body.get("structured_outputs"); so && !so->is_null()) {
        if (!so->is_object()) {
            out_err = "structured_outputs: expected an object";
            return false;
        }
        for (const auto& [k, v] : so->members) {
            if (v.is_null()) continue;
            std::string mapped;
            if (k == "json") mapped = "guided_json";
            else if (k == "regex") mapped = "guided_regex";
            else if (k == "choice") mapped = "guided_choice";
            else if (k == "grammar") mapped = "guided_grammar";
            else {
                out_err = "structured_outputs: unknown field '" + k + "' (json, regex, choice, grammar)";
                return false;
            }
            guided_key = mapped;
            guided_val = &v;
            ++guided_count;
        }
    }
    for (const char* k : {"guided_json", "guided_regex", "guided_choice", "guided_grammar"}) {
        if (const moengine::Json* v = body.get(k); v && !v->is_null()) {
            ++guided_count;
            guided_key = k;
            guided_val = v;
        }
    }
    if (guided_count > 1) {
        out_err = "send only one guided decoding field per request";
        return false;
    }

    const moengine::Json* rf = body.get("response_format");
    const bool has_rf_json = rf && rf->is_object() && rf->get("type") && rf->get("type")->is_string() &&
                             (rf->get("type")->s == "json_schema" || rf->get("type")->s == "json_object");
    if (guided_count == 1 && has_rf_json) {
        out_err = guided_key + " and response_format cannot both be set";
        return false;
    }

    if (guided_count == 1) {
        if (!grammar_enabled) {
            out_err = guided_key + ": this server has no grammar guard";
            return false;
        }
        if (guided_key == "guided_json") {
            moengine::Json schema;
            if (guided_val->is_object()) {
                schema = *guided_val;
            } else if (guided_val->is_string()) {
                std::string jerr;
                if (!moengine::parse_json(guided_val->s, schema, jerr) || !schema.is_object()) {
                    out_err = "guided_json: expected a JSON schema object or string holding one";
                    return false;
                }
            } else {
                out_err = "guided_json: expected a JSON schema object";
                return false;
            }
            out_wire = encode_grammar_json(moengine::Json::make_object({
                {"kind", moengine::Json::make_string("json_schema")},
                {"schema", std::move(schema)},
            }));
            return true;
        }
        if (guided_key == "guided_grammar") {
            if (!guided_val->is_string() || trim_copy(guided_val->s).empty()) {
                out_err = "guided_grammar: expected a non-empty GBNF string";
                return false;
            }
            out_wire = encode_grammar_json(moengine::Json::make_object({
                {"kind", moengine::Json::make_string("gbnf")},
                {"bnf", moengine::Json::make_string(guided_val->s)},
            }));
            return true;
        }
        if (guided_key == "guided_regex") {
            if (!guided_val->is_string()) {
                out_err = "guided_regex: expected a regex string";
                return false;
            }
            std::string bnf;
            if (!regex_to_gbnf(guided_val->s, bnf, out_err)) return false;
            out_wire = encode_grammar_json(moengine::Json::make_object({
                {"kind", moengine::Json::make_string("gbnf")},
                {"bnf", moengine::Json::make_string(std::move(bnf))},
            }));
            return true;
        }
        // guided_choice
        moengine::Json parsed_choices;
        const moengine::Json* arr = guided_val;
        if (guided_val->is_string()) {
            std::string jerr;
            if (!moengine::parse_json(guided_val->s, parsed_choices, jerr) || !parsed_choices.is_array()) {
                out_err = "guided_choice: expected a JSON array of strings";
                return false;
            }
            arr = &parsed_choices;
        }
        if (!arr->is_array()) {
            out_err = "guided_choice: expected a list of strings";
            return false;
        }
        std::vector<std::string> choices;
        for (const auto& el : arr->items) {
            if (!el.is_string()) {
                out_err = "guided_choice: each choice must be a non-empty string";
                return false;
            }
            choices.push_back(el.s);
        }
        std::string bnf;
        if (!choice_to_gbnf(choices, bnf, out_err)) return false;
        out_wire = encode_grammar_json(moengine::Json::make_object({
            {"kind", moengine::Json::make_string("gbnf")},
            {"bnf", moengine::Json::make_string(std::move(bnf))},
        }));
        return true;
    }

    // 2. OpenAI response_format + tools / tool_choice
    moengine::Json answer_spec;
    bool has_answer = false;
    if (rf && !rf->is_null()) {
        if (!rf->is_object()) {
            out_err = "response_format: expected an object";
            return false;
        }
        const moengine::Json* rtype = rf->get("type");
        if (!rtype || !rtype->is_string()) {
            out_err = "response_format.type: expected a string";
            return false;
        }
        if (rtype->s == "json_schema") {
            const moengine::Json* js = rf->get("json_schema");
            if (!js || !js->is_object() || !js->get("schema") || !js->get("schema")->is_object()) {
                out_err = "response_format.json_schema.schema: expected a JSON schema object";
                return false;
            }
            const bool strict = js->get("strict") && js->get("strict")->is_bool() && js->get("strict")->b;
            if (!grammar_enabled && !strict) {
                out_err = "response_format json_schema requires grammar enabled or strict: true";
                return false;
            }
            answer_spec = moengine::Json::make_object({
                {"kind", moengine::Json::make_string("json_schema")},
                {"schema", *js->get("schema")},
            });
            has_answer = true;
        } else if (rtype->s == "json_object") {
            if (!grammar_enabled) {
                out_err = "response_format json_object requires grammar enabled";
                return false;
            }
            answer_spec = moengine::Json::make_object({{"kind", moengine::Json::make_string("json_object")}});
            has_answer = true;
        } else if (rtype->s != "text") {
            out_err = "response_format.type: unsupported type '" + rtype->s + "'";
            return false;
        }
    }

    const moengine::Json* tools = body.get("tools");
    const moengine::Json* tc = body.get("tool_choice");
    const bool tools_present = tools && tools->is_array() && !tools->items.empty() && !tool_choice_is_none(tc);
    if (!tools_present) {
        if (has_answer) out_wire = encode_grammar_json(answer_spec);
        return true;
    }

    moengine::Json calls = moengine::Json::make_array();
    for (const auto& t : tools->items) calls.items.push_back(normalize_tool_obj(t));
    const bool tc_auto = !tc || tc->is_null() || (tc->is_string() && tc->s == "auto");
    if (has_answer && tc_auto) {
        answer_spec.members["tools"] = std::move(calls);
        out_wire = encode_grammar_json(answer_spec);
        return true;
    }
    if (grammar_enabled || has_strict_flag(tools)) {
        moengine::Json tc_val = (!tc || tc->is_null()) ? moengine::Json::make_string("auto") : *tc;
        out_wire = encode_grammar_json(moengine::Json::make_object({
            {"kind", moengine::Json::make_string("tools")},
            {"tools", std::move(calls)},
            {"tool_choice", std::move(tc_val)},
        }));
    }
    return true;
}

bool build_logit_bias_wire(const moengine::Json& lb_obj, std::string& out_wire, std::string& out_err) {
    out_wire.clear();
    if (!lb_obj.is_object()) {
        out_err = "logit_bias: expected a JSON object mapping token ids to [-100, 100]";
        return false;
    }
    bool first = true;
    for (const auto& [k, v] : lb_obj.members) {
        if (k.empty()) {
            out_err = "logit_bias: empty token id";
            return false;
        }
        for (unsigned char c : k) {
            if (!std::isdigit(c)) {
                out_err = "logit_bias: invalid token id '" + k + "'";
                return false;
            }
        }
        errno = 0;
        char* ep = nullptr;
        const long long tid = std::strtoll(k.c_str(), &ep, 10);
        if (errno == ERANGE || !ep || *ep != '\0' || tid < 0 || tid > std::numeric_limits<int32_t>::max()) {
            out_err = "logit_bias: invalid token id '" + k + "'";
            return false;
        }
        if (!v.is_number()) {
            out_err = "logit_bias: bias value must be a number";
            return false;
        }
        const double bv = v.as_double();
        if (!std::isfinite(bv) || bv < -100.0 || bv > 100.0) {
            out_err = "logit_bias: bias value must be in [-100, 100]";
            return false;
        }
        if (!first) out_wire.push_back(',');
        first = false;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%lld:%.6g", tid, bv);
        out_wire += buf;
    }
    return true;
}


}  // namespace moengine::program::serve_cpp
