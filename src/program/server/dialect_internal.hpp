// src/program/server/dialect_internal.hpp - shared helpers across dialect templates, stream parser, and grammar wire.
#pragma once

#include "dialect.hpp"
#include "multimodal.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <functional>
#include <set>
#include <sstream>

namespace moengine::program::serve_cpp {
namespace dialect_detail {

inline std::string to_lower_copy(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline std::string trim_copy(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

/// Returns the length of the longest suffix of `buf` that is a non-empty proper prefix of any marker in `markers`.
inline size_t partial_marker_tail(const std::string& buf, const std::vector<std::string_view>& markers) {
    size_t keep = 0;
    for (std::string_view m : markers) {
        if (m.size() <= 1) continue;
        const size_t max_len = std::min(buf.size(), m.size() - 1);
        for (size_t len = max_len; len > keep; --len) {
            if (buf.compare(buf.size() - len, len, m.data(), len) == 0) {
                keep = len;
                break;
            }
        }
    }
    return keep;
}

inline std::string html_unescape(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '&') {
            auto match = [&](std::string_view ent, char ch) -> bool {
                if (in.substr(i, ent.size()) == ent) {
                    out.push_back(ch);
                    i += ent.size() - 1;
                    return true;
                }
                return false;
            };
            if (match("&lt;", '<') || match("&gt;", '>') || match("&amp;", '&') ||
                match("&quot;", '"') || match("&#39;", '\'') || match("&apos;", '\'')) {
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

inline std::string html_escape_attr(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    for (char c : in) {
        if (c == '&') out += "&amp;";
        else if (c == '"') out += "&quot;";
        else if (c == '<') out += "&lt;";
        else if (c == '>') out += "&gt;";
        else out.push_back(c);
    }
    return out;
}

inline std::string escape_atem_ctrl(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (i + 1 < s.size() && s[i] == '<' && s[i + 1] == '|') {
            out += "< |";
            ++i;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

inline std::string dialect_image_placeholder(DialectKind dialect) {
    switch (dialect) {
        case DialectKind::InstBracket: return "[IMG]";
        case DialectKind::AddressedAtem: return "<|image_start|><|patch|><|image_end|>";
        case DialectKind::OpensourceXml:
            return "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>";
        case DialectKind::MessageBlock:
            return "<|content_image|><|unused_200054|><|end_message|>";
        case DialectKind::ChatML:
        default: return "<|vision_start|><|image_pad|><|vision_end|>";
    }
}

inline bool extract_text_content(DialectKind dialect, const moengine::Json* content, const std::string& image_dir,
                          std::string& out, std::string& err,
                          std::vector<DecodedAttachment>* out_images = nullptr,
                          bool escape_atem_text = false) {
    out.clear();
    if (!content || content->is_null()) return true;
    if (content->is_string()) {
        out = escape_atem_text ? escape_atem_ctrl(content->s) : content->s;
        return true;
    }
    if (content->is_array()) {
        for (const moengine::Json& part : content->items) {
            if (part.is_string()) {
                out += escape_atem_text ? escape_atem_ctrl(part.s) : part.s;
                continue;
            }
            if (!part.is_object()) {
                err = "message content array elements must be objects";
                return false;
            }
            const moengine::Json* type = part.get("type");
            const std::string t = (type && type->is_string()) ? type->s : "";
            if (t == "text" || t == "input_text" || t == "output_text") {
                const moengine::Json* txt = part.get("text");
                if (txt && txt->is_string()) out += escape_atem_text ? escape_atem_ctrl(txt->s) : txt->s;
            } else if (t == "image_url" || t == "input_image") {
                std::string url;
                if (const moengine::Json* iu = part.get("image_url")) {
                    if (iu->is_string()) url = iu->s;
                    else if (iu->is_object() && iu->get("url") && iu->get("url")->is_string()) url = iu->get("url")->s;
                }
                if (url.empty()) {
                    err = "image part missing image_url";
                    return false;
                }
                DecodedAttachment att;
                if (url.rfind("data:", 0) == 0) {
                    if (!parse_data_uri(url, att, err) || !att.is_image) {
                        if (err.empty()) err = "image_url data URI is not a supported image";
                        return false;
                    }
                } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
                    if (!fetch_remote_image(url, att, err)) return false;
                } else {
                    if (!load_confined_image_file(url, image_dir, att, err)) return false;
                }
                if (out_images) out_images->push_back(std::move(att));
                out += dialect_image_placeholder(dialect);
            } else if (t == "input_file" || t == "file") {
                std::string fdata;
                if (const moengine::Json* fd = part.get("file_data"); fd && fd->is_string()) fdata = fd->s;
                else if (const moengine::Json* fo = part.get("file"); fo && fo->is_object() &&
                         fo->get("file_data") && fo->get("file_data")->is_string()) {
                    fdata = fo->get("file_data")->s;
                }
                if (fdata.empty()) {
                    err = "input_file requires inline file_data (data: URI)";
                    return false;
                }
                DecodedAttachment att;
                if (!parse_data_uri(fdata, att, err) || !att.is_document) {
                    if (err.empty()) err = "unsupported inline document format";
                    return false;
                }
                if (!out.empty() && out.back() != '\n') out.push_back('\n');
                out += escape_atem_text ? escape_atem_ctrl(att.text_extracted) : att.text_extracted;
            } else {
                err = "unsupported message content part type '" + t + "'";
                return false;
            }
        }
        return true;
    }
    err = "message content must be a string or array of content parts";
    return false;
}

inline moengine::Json parse_or_string_json(const std::string& raw) {
    const std::string trimmed = trim_copy(raw);
    if (!trimmed.empty()) {
        moengine::Json v;
        std::string jerr;
        if (moengine::parse_json(trimmed, v, jerr)) return v;
    }
    return moengine::Json::make_string(raw);
}

inline std::string normalize_args_json(const moengine::Json* arg_val) {
    if (!arg_val || arg_val->is_null()) return "{}";
    if (arg_val->is_object()) return dump_json(*arg_val);
    if (arg_val->is_string()) {
        const std::string t = trim_copy(arg_val->s);
        if (t.empty()) return "{}";
        moengine::Json parsed;
        std::string jerr;
        if (moengine::parse_json(t, parsed, jerr) && parsed.is_object()) {
            return dump_json(parsed);
        }
        return t;
    }
    return "{}";
}

inline moengine::Json normalize_tool_obj(const moengine::Json& t) {
    if (t.is_object() && t.get("type") && t.get("type")->is_string()) {
        const std::string& tt = t.get("type")->s;
        if (tt == "function" && t.get("function") && t.get("function")->is_object()) {
            return t;
        }
        if (tt == "namespace") {
            moengine::Json copy = t;
            if (const moengine::Json* members = t.get("tools"); members && members->is_array()) {
                moengine::Json norm_members = moengine::Json::make_array();
                norm_members.items.reserve(members->items.size());
                for (const auto& mt : members->items) {
                    norm_members.items.push_back(normalize_tool_obj(mt));
                }
                copy.members["tools"] = std::move(norm_members);
            }
            return copy;
        }
    }
    return moengine::Json::make_object({
        {"type", moengine::Json::make_string("function")},
        {"function", t},
    });
}

inline bool tool_choice_is_none(const moengine::Json* tc) {
    return tc && tc->is_string() && tc->s == "none";
}

inline bool has_strict_flag(const moengine::Json* v) {
    if (!v) return false;
    if (v->is_object()) {
        if (const moengine::Json* s = v->get("strict"); s && s->is_bool() && s->b) return true;
        if (has_strict_flag(v->get("function"))) return true;
        if (has_strict_flag(v->get("tools"))) return true;
    } else if (v->is_array()) {
        for (const auto& item : v->items) {
            if (has_strict_flag(&item)) return true;
        }
    }
    return false;
}


}  // namespace dialect_detail
using namespace dialect_detail;
}  // namespace moengine::program::serve_cpp
