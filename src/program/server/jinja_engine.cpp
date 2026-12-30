// src/program/server/jinja_engine.cpp - Exact Jinja2 (minja) and Qwen4 chat protocol prompt renderer.
#include "jinja_engine.hpp"
#include "dialect_internal.hpp"

#include <minja/minja.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

namespace moengine::program::serve_cpp {

namespace {

using OJson = nlohmann::ordered_json;

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

std::string today_iso_date() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
    gmtime_r(&tt, &tm_utc);
    char buf[32];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02d", tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday);
    return buf;
}

std::string extract_token_str(const moengine::Json* v) {
    if (!v) return {};
    if (v->is_string()) return v->s;
    if (v->is_object()) {
        if (const moengine::Json* c = v->get("content"); c && c->is_string()) return c->s;
    }
    return {};
}

OJson to_nlohmann(const moengine::Json& j) {
    if (j.is_null()) return OJson(nullptr);
    if (j.is_bool()) return OJson(j.b);
    if (j.is_int()) return OJson(j.i64());
    if (j.is_number()) return OJson(j.as_double());
    if (j.is_string()) return OJson(j.s);
    if (j.is_array()) {
        OJson arr = OJson::array();
        for (const auto& el : j.items) arr.push_back(to_nlohmann(el));
        return arr;
    }
    if (j.is_object()) {
        OJson obj = OJson::object();
        for (const auto& [k, v] : j.members) obj[k] = to_nlohmann(v);
        return obj;
    }
    return OJson(nullptr);
}

std::string lstrip_copy(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return s.substr(i);
}

std::string rstrip_copy(const std::string& s) {
    size_t n = s.size();
    while (n > 0 && std::isspace(static_cast<unsigned char>(s[n - 1]))) --n;
    return s.substr(0, n);
}

std::string strip_copy(const std::string& s) {
    return rstrip_copy(lstrip_copy(s));
}

// Validate multimodal parts and extract inline documents across messages before Jinja/Qwen4 rendering.
bool validate_and_preprocess_messages(DialectKind dialect, const moengine::Json& messages_arr,
                                      const ChatPromptOptions& opts, moengine::Json& out_msgs, std::string& out_err) {
    out_msgs = moengine::Json::make_array();
    if (!messages_arr.is_array() || messages_arr.items.empty()) {
        out_err = "messages: expected a non-empty array";
        return false;
    }
    for (const moengine::Json& m : messages_arr.items) {
        if (!m.is_object()) {
            out_err = "messages: each item must be an object";
            return false;
        }
        const moengine::Json* role = m.get("role");
        if (!role || !role->is_string() || role->s.empty()) {
            out_err = "messages: missing role";
            return false;
        }
        moengine::Json copy = m;
        const moengine::Json* content = copy.get("content");
        if (!content) {
            copy.members["content"] = moengine::Json::make_string("");
        } else if (!content->is_null() && !content->is_string() && !content->is_array()) {
            out_err = "message content must be a string, array of content parts, or null";
            return false;
        }
        if (content && content->is_array()) {
            moengine::Json clean_parts = moengine::Json::make_array();
            for (const moengine::Json& part : content->items) {
                if (part.is_string()) {
                    clean_parts.items.push_back(moengine::Json::make_object({
                        {"type", moengine::Json::make_string("text")},
                        {"text", part},
                    }));
                    continue;
                }
                if (!part.is_object()) {
                    out_err = "message content array elements must be objects";
                    return false;
                }
                const moengine::Json* type = part.get("type");
                const std::string t = (type && type->is_string()) ? type->s : "";
                if (t == "text" || t == "input_text" || t == "output_text") {
                    const moengine::Json* txt = part.get("text");
                    clean_parts.items.push_back(moengine::Json::make_object({
                        {"type", moengine::Json::make_string("text")},
                        {"text", moengine::Json::make_string((txt && txt->is_string()) ? txt->s : "")},
                    }));
                } else if (t == "image_url" || t == "input_image" || t == "image") {
                    std::string url;
                    if (const moengine::Json* iu = part.get("image_url")) {
                        if (iu->is_string()) url = iu->s;
                        else if (iu->is_object() && iu->get("url") && iu->get("url")->is_string()) url = iu->get("url")->s;
                    }
                    if (!url.empty()) {
                        DecodedAttachment att;
                        if (url.rfind("data:", 0) == 0) {
                            if (!parse_data_uri(url, att, out_err) || !att.is_image) {
                                if (out_err.empty()) out_err = "image_url data URI is not a supported image";
                                return false;
                            }
                        } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
                            if (!fetch_remote_image(url, att, out_err)) return false;
                        } else {
                            if (!load_confined_image_file(url, opts.image_dir, att, out_err)) return false;
                        }
                        if (opts.out_images) opts.out_images->push_back(std::move(att));
                    }
                    clean_parts.items.push_back(moengine::Json::make_object({
                        {"type", moengine::Json::make_string("image")},
                    }));
                } else if (t == "video" || t == "video_url") {
                    clean_parts.items.push_back(moengine::Json::make_object({
                        {"type", moengine::Json::make_string("video")},
                    }));
                } else if (t == "audio" || t == "audio_url") {
                    clean_parts.items.push_back(moengine::Json::make_object({
                        {"type", moengine::Json::make_string("audio")},
                    }));
                } else if (t == "input_file" || t == "file") {
                    std::string fdata;
                    if (const moengine::Json* fd = part.get("file_data"); fd && fd->is_string()) fdata = fd->s;
                    else if (const moengine::Json* fo = part.get("file"); fo && fo->is_object() &&
                             fo->get("file_data") && fo->get("file_data")->is_string()) {
                        fdata = fo->get("file_data")->s;
                    }
                    if (fdata.empty()) {
                        out_err = "input_file requires inline file_data (data: URI)";
                        return false;
                    }
                    DecodedAttachment att;
                    if (!parse_data_uri(fdata, att, out_err) || !att.is_document) {
                        if (out_err.empty()) out_err = "unsupported inline document format";
                        return false;
                    }
                    clean_parts.items.push_back(moengine::Json::make_object({
                        {"type", moengine::Json::make_string("text")},
                        {"text", moengine::Json::make_string(att.text_extracted)},
                    }));
                } else {
                    out_err = "unsupported message content part type '" + t + "'";
                    return false;
                }
            }
            for (auto& [k, v] : copy.members) {
                if (k == "content") v = std::move(clean_parts);
            }
        }
        (void) dialect;
        out_msgs.items.push_back(std::move(copy));
    }
    return true;
}

// Reorder consecutive tool result messages to match preceding assistant tool_calls order by tool_call_id.
void reorder_tool_results_inplace(OJson& msgs) {
    if (!msgs.is_array()) return;
    OJson out = OJson::array();
    std::unordered_map<std::string, std::pair<int, std::string>> id_index;
    const size_t n = msgs.size();
    size_t i = 0;
    while (i < n) {
        const auto& m = msgs[i];
        const std::string role = (m.is_object() && m.contains("role") && m["role"].is_string())
                                     ? m["role"].get<std::string>()
                                     : "";
        if (role == "assistant") {
            id_index.clear();
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                int pos = 1;
                for (const auto& tc : m["tool_calls"]) {
                    if (tc.is_object() && tc.contains("id") && !tc["id"].is_null()) {
                        const std::string key = tc["id"].is_string() ? tc["id"].get<std::string>() : tc["id"].dump();
                        if (id_index.find(key) == id_index.end()) {
                            std::string name;
                            if (tc.contains("function") && tc["function"].is_object() &&
                                tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                                name = tc["function"]["name"].get<std::string>();
                            } else if (tc.contains("name") && tc["name"].is_string()) {
                                name = tc["name"].get<std::string>();
                            }
                            id_index[key] = {pos, name};
                        }
                    }
                    ++pos;
                }
            }
            out.push_back(m);
            ++i;
            continue;
        }
        if (role != "tool") {
            out.push_back(m);
            ++i;
            continue;
        }
        struct ToolRunItem {
            int pos = 0;
            size_t off = 0;
            OJson msg;
            std::string name;
        };
        std::vector<ToolRunItem> run;
        bool unresolved = false;
        size_t off = 0;
        while (i < n && msgs[i].is_object() && msgs[i].contains("role") && msgs[i]["role"] == "tool") {
            const auto& tm = msgs[i];
            std::string cid;
            bool has_cid = false;
            if (tm.contains("tool_call_id") && !tm["tool_call_id"].is_null()) {
                cid = tm["tool_call_id"].is_string() ? tm["tool_call_id"].get<std::string>() : tm["tool_call_id"].dump();
                has_cid = true;
            } else if (tm.contains("id") && !tm["id"].is_null()) {
                cid = tm["id"].is_string() ? tm["id"].get<std::string>() : tm["id"].dump();
                has_cid = true;
            }
            auto it = has_cid ? id_index.find(cid) : id_index.end();
            if (it == id_index.end()) {
                unresolved = true;
                run.push_back(ToolRunItem{0, off, tm, {}});
            } else {
                run.push_back(ToolRunItem{it->second.first, off, tm, it->second.second});
            }
            ++off;
            ++i;
        }
        if (unresolved) {
            for (auto& r : run) out.push_back(std::move(r.msg));
        } else {
            std::sort(run.begin(), run.end(), [](const ToolRunItem& a, const ToolRunItem& b) {
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.off < b.off;
            });
            for (auto& r : run) {
                if (!r.name.empty()) {
                    r.msg["tool"] = r.name;
                    if (r.msg.contains("name")) r.msg["name"] = r.name;
                }
                out.push_back(std::move(r.msg));
            }
        }
    }
    msgs = std::move(out);
}

// Fill missing tool message `name` from preceding assistant tool_calls (required by AddressedAtem Jinja template).
// Resolves by `tool_call_id` first (exact match even for partial/out-of-order tool results), then positional fallback.
void name_tool_messages_for_atem(OJson& msgs) {
    std::unordered_map<std::string, std::string> id_to_name;
    std::vector<std::string> pending;
    for (auto& m : msgs) {
        if (!m.is_object()) continue;
        const std::string role = (m.contains("role") && m["role"].is_string()) ? m["role"].get<std::string>() : "";
        if (role == "assistant" && m.contains("tool_calls") && m["tool_calls"].is_array()) {
            pending.clear();
            for (const auto& tc : m["tool_calls"]) {
                if (!tc.is_object()) continue;
                std::string fname;
                if (tc.contains("function") && tc["function"].is_object() &&
                    tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                    fname = tc["function"]["name"].get<std::string>();
                } else if (tc.contains("name") && tc["name"].is_string()) {
                    fname = tc["name"].get<std::string>();
                }
                if (fname.empty()) continue;
                pending.push_back(fname);
                if (tc.contains("id") && !tc["id"].is_null()) {
                    const std::string cid = tc["id"].is_string() ? tc["id"].get<std::string>() : tc["id"].dump();
                    id_to_name[cid] = fname;
                }
            }
        } else if (role == "tool") {
            const bool has_name = m.contains("name") && m["name"].is_string() && !m["name"].get<std::string>().empty();
            if (!has_name) {
                std::string resolved;
                if (m.contains("tool_call_id") && !m["tool_call_id"].is_null()) {
                    const std::string cid = m["tool_call_id"].is_string()
                                                ? m["tool_call_id"].get<std::string>()
                                                : m["tool_call_id"].dump();
                    if (auto it = id_to_name.find(cid); it != id_to_name.end()) resolved = it->second;
                }
                if (resolved.empty() && m.contains("tool") && m["tool"].is_string() && !m["tool"].get<std::string>().empty()) {
                    resolved = m["tool"].get<std::string>();
                }
                if (resolved.empty() && !pending.empty()) {
                    resolved = pending.front();
                    pending.erase(pending.begin());
                } else if (!resolved.empty()) {
                    if (auto pit = std::find(pending.begin(), pending.end(), resolved); pit != pending.end()) {
                        pending.erase(pit);
                    }
                }
                m["name"] = resolved.empty() ? "tool" : resolved;
            }
        } else {
            pending.clear();
        }
    }
}

// Normalize tool_calls entries to `{type: "function", function: {name, arguments: {...}}}` (required by HF/vLLM/Glimmer Jinja templates).
void normalize_tool_call_args_to_objects(OJson& msgs) {
    for (auto& m : msgs) {
        if (!m.is_object()) continue;
        if (!m.contains("tool_calls") || !m["tool_calls"].is_array()) continue;
        for (auto& tc : m["tool_calls"]) {
            if (!tc.is_object()) continue;
            auto fix = [](OJson& holder) {
                if (!holder.contains("name") || !holder["name"].is_string()) {
                    holder["name"] = "";
                }
                if (!holder.contains("arguments") || holder["arguments"].is_null()) {
                    holder["arguments"] = OJson::object();
                } else if (holder["arguments"].is_string()) {
                    const std::string s = strip_copy(holder["arguments"].get<std::string>());
                    if (s.empty()) {
                        holder["arguments"] = OJson::object();
                    } else {
                        try {
                            OJson parsed = OJson::parse(s);
                            if (parsed.is_object()) holder["arguments"] = std::move(parsed);
                            else holder["arguments"] = OJson::object();
                        } catch (...) {
                            holder["arguments"] = OJson::object();
                        }
                    }
                } else if (!holder["arguments"].is_object()) {
                    holder["arguments"] = OJson::object();
                }
            };
            if (!tc.contains("function") || !tc["function"].is_object()) {
                OJson fn = OJson::object();
                if (tc.contains("name")) fn["name"] = tc["name"];
                if (tc.contains("arguments")) fn["arguments"] = tc["arguments"];
                tc["type"] = "function";
                tc["function"] = std::move(fn);
            }
            fix(tc["function"]);
        }
    }
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::vector<std::string> default_stops_for(DialectKind dialect, const TemplateContext& ctx) {
    switch (dialect) {
        case DialectKind::InstBracket:
            return {"</s>"};
        case DialectKind::AddressedAtem:
            return {"<|eot|>", "<|end_of_text|>"};
        case DialectKind::OpensourceXml:
            return {"<｜hy_end:opensource｜>"};
        case DialectKind::MessageBlock:
            return {"<|content_model_end_sampling|>"};
        case DialectKind::ChatML:
        default: {
            std::vector<std::string> s = {"<|im_end|>", "<|endoftext|>"};
            if (!ctx.eos_token.empty() && ctx.eos_token != "<|im_end|>" && ctx.eos_token != "<|endoftext|>") {
                s.push_back(ctx.eos_token);
            }
            return s;
        }
    }
}

// Qwen4 helper: JSON stringification matching Python `json.dumps(v, ensure_ascii=False)` (with ", " and ": ").
std::string py_json_dumps(const OJson& v) {
    if (v.is_string()) return v.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) out += ", ";
            out += py_json_dumps(v[i]);
        }
        out += "]";
        return out;
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += OJson(it.key()).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
            out += ": ";
            out += py_json_dumps(it.value());
        }
        out += "}";
        return out;
    }
    return v.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string qwen4_as_text(const OJson& v) {
    if (v.is_string()) return v.get<std::string>();
    return py_json_dumps(v);
}

std::string minja_to_json_str(minja::Value v, bool sort_keys, const std::string& item_sep,
                              const std::string& kv_sep) {
    if (v.is_null()) return "null";
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
    if (v.is_number_float()) {
        return OJson(v.get<double>()).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    }
    if (v.is_string()) {
        return OJson(v.get<std::string>()).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    }
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) out += item_sep;
            out += minja_to_json_str(v.at(i), sort_keys, item_sep, kv_sep);
        }
        out.push_back(']');
        return out;
    }
    if (v.is_object()) {
        std::vector<std::string> keys;
        for (const auto& k : v.keys()) keys.push_back(k.get<std::string>());
        if (sort_keys) std::sort(keys.begin(), keys.end());
        std::string out = "{";
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i > 0) out += item_sep;
            out += OJson(keys[i]).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
            out += kv_sep;
            out += minja_to_json_str(v.at(keys[i]), sort_keys, item_sep, kv_sep);
        }
        out.push_back('}');
        return out;
    }
    return v.dump(-1, /* to_json= */ true);
}

}  // namespace

void load_template_context_from_dir(const std::string& model_dir, TemplateContext& ctx) {
    if (model_dir.empty()) return;
    std::error_code ec;
    const std::filesystem::path dir(model_dir);
    if (!std::filesystem::is_directory(dir, ec)) return;

    // 1. chat_template.jinja
    if (ctx.chat_template.empty()) {
        const std::filesystem::path jp = dir / "chat_template.jinja";
        if (std::filesystem::is_regular_file(jp, ec)) {
            ctx.chat_template = read_text_file(jp);
        }
    }

    // 2. tokenizer_config.json
    const std::filesystem::path tc_path = dir / "tokenizer_config.json";
    if (std::filesystem::is_regular_file(tc_path, ec)) {
        const std::string raw = read_text_file(tc_path);
        moengine::Json tc;
        std::string jerr;
        if (!raw.empty() && moengine::parse_json(raw, tc, jerr) && tc.is_object()) {
            if (ctx.chat_template.empty()) {
                if (const moengine::Json* ct = tc.get("chat_template"); ct && ct->is_string()) {
                    ctx.chat_template = ct->s;
                }
            }
            if (ctx.chat_protocol.empty()) {
                if (const moengine::Json* cp = tc.get("chat_protocol"); cp && cp->is_string()) {
                    ctx.chat_protocol = cp->s;
                }
            }
            if (ctx.bos_token.empty()) ctx.bos_token = extract_token_str(tc.get("bos_token"));
            if (ctx.eos_token.empty()) ctx.eos_token = extract_token_str(tc.get("eos_token"));
        }
    }

    // 3. Detect Qwen4 protocol from config.json model_type (official HF checkpoints omit chat_template) or Jinja probe
    if (ctx.chat_protocol.empty()) {
        const std::filesystem::path cfg_path = dir / "config.json";
        if (std::filesystem::is_regular_file(cfg_path, ec)) {
            const std::string raw = read_text_file(cfg_path);
            moengine::Json cfg;
            std::string jerr;
            if (!raw.empty() && moengine::parse_json(raw, cfg, jerr) && cfg.is_object()) {
                if (const moengine::Json* mt = cfg.get("model_type"); mt && mt->is_string()) {
                    const std::string low = to_lower_copy(mt->s);
                    if (low == "qwen4" || low.rfind("qwen4_", 0) == 0) {
                        ctx.chat_protocol = "qwen4";
                    }
                }
            }
        }
    }
    if (ctx.chat_protocol.empty() && !ctx.chat_template.empty() && is_qwen4_jinja_template(ctx.chat_template)) {
        ctx.chat_protocol = "qwen4";
    }
}

bool is_qwen4_jinja_template(const std::string& template_source) {
    if (template_source.empty()) return false;
    if (template_source.find("<|im_start|>") == std::string::npos ||
        template_source.find("<think>") == std::string::npos) {
        return false;
    }
    try {
        auto root = minja::Parser::parse(template_source, {});
        OJson ctx_obj = OJson::object();
        ctx_obj["messages"] = OJson::array({OJson::object({{"role", "user"}, {"content", "x"}})});
        ctx_obj["add_generation_prompt"] = true;
        ctx_obj["enable_thinking"] = false;
        auto ctx = minja::Context::make(minja::Value(ctx_obj));
        const std::string rendered = root->render(ctx);
        static constexpr std::string_view kSuffix = "<think></think>";
        return rendered.size() >= kSuffix.size() &&
               rendered.compare(rendered.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0;
    } catch (...) {
        return false;
    }
}

bool render_qwen4_protocol(const moengine::Json& messages_arr, const ChatPromptOptions& opts,
                           std::string& out_prompt, std::vector<std::string>& out_stops, std::string& out_err) {
    out_prompt.clear();
    out_stops.clear();

    moengine::Json clean_msgs;
    if (!validate_and_preprocess_messages(DialectKind::ChatML, messages_arr, opts, clean_msgs, out_err)) {
        return false;
    }

    // 1. Normalize thinking controls (parity with Qwen4ChatEncoder.normalize_thinking_controls)
    std::string req_effort = to_lower_copy(trim_copy(opts.reasoning_effort));
    if (req_effort == "max") req_effort = "xhigh";
    else if (req_effort == "medium") req_effort = "high";
    else if (req_effort == "none" || req_effort == "no_think" || req_effort == "disabled" || req_effort == "false") {
        req_effort = "off";
    } else if (req_effort == "minimal") {
        req_effort = "low";
    }
    if (!req_effort.empty() && req_effort != "xhigh" && req_effort != "high" && req_effort != "low" && req_effort != "off") {
        out_err = "unsupported reasoning_effort value '" + opts.reasoning_effort + "' (expected xhigh, high, low, or off)";
        return false;
    }
    std::string eff;
    if (!opts.has_enable_thinking) {
        eff = req_effort.empty() ? "high" : req_effort;
    } else if (!opts.enable_thinking) {
        if (!req_effort.empty() && req_effort != "off") {
            out_err = "conflict thinking settings: enable_thinking=false with reasoning_effort=" + req_effort;
            return false;
        }
        eff = "off";
    } else {
        if (req_effort == "off") {
            out_err = "conflict thinking settings: enable_thinking=true with reasoning_effort=off";
            return false;
        }
        eff = req_effort.empty() ? "high" : req_effort;
    }

    // 2. Convert & normalize messages
    OJson msgs = to_nlohmann(clean_msgs);
    for (auto& m : msgs) {
        std::string role = m["role"].get<std::string>();
        if (role == "developer") {
            role = "system";
            m["role"] = "system";
        }
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            out_err = "unsupported message role '" + role + "'";
            return false;
        }
        if (!m.contains("reasoning_content") && m.contains("reasoning")) {
            m["reasoning_content"] = m["reasoning"];
            m.erase("reasoning");
        }
    }
    reorder_tool_results_inplace(msgs);

    // 3. Normalize tools
    OJson tools_norm = OJson::array();
    if (opts.tools && opts.tools->is_array() && !opts.tools->items.empty() && !tool_choice_is_none(opts.tool_choice)) {
        for (const auto& t : opts.tools->items) {
            if (!t.is_object()) {
                out_err = "unsupported tool spec: expected object";
                return false;
            }
            OJson tj = to_nlohmann(t);
            OJson fn_obj = tj.contains("function") ? tj["function"] : tj;
            OJson norm_tool = OJson::object();
            norm_tool["type"] = "function";
            norm_tool["function"] = std::move(fn_obj);
            tools_norm.push_back(std::move(norm_tool));
        }
    }

    // 4. Prepend reasoning effort instruction system turn
    OJson effort_msg = OJson::object({
        {"role", "system"},
        {"content", "Reasoning effort is set to " + eff + "."},
    });
    msgs.insert(msgs.begin(), std::move(effort_msg));

    const int tools_target = !tools_norm.empty() ? 0 : -1;

    struct Seg {
        std::string text;
        bool allow_special = false;
    };
    auto render_content = [&](std::vector<Seg>& segs, const OJson& content) -> bool {
        if (content.is_null()) return true;
        if (content.is_string()) {
            const std::string s = content.get<std::string>();
            if (!s.empty()) segs.push_back({s, false});
            return true;
        }
        if (content.is_array()) {
            for (const auto& part : content) {
                if (part.is_string()) {
                    const std::string s = part.get<std::string>();
                    if (!s.empty()) segs.push_back({s, false});
                    continue;
                }
                const std::string pt = (part.is_object() && part.contains("type") && part["type"].is_string())
                                           ? part["type"].get<std::string>()
                                           : "";
                if (pt == "text") {
                    const std::string s = (part.contains("text") && part["text"].is_string())
                                              ? part["text"].get<std::string>()
                                              : "";
                    if (!s.empty()) segs.push_back({s, false});
                } else if (pt == "image" || pt == "image_url") {
                    segs.push_back({"<|vision_start|><|image_pad|><|vision_end|>", true});
                } else if (pt == "video" || pt == "video_url") {
                    segs.push_back({"<|vision_start|><|video_pad|><|vision_end|>", true});
                } else if (pt == "audio" || pt == "audio_url") {
                    segs.push_back({"<|audio_start|><|audio_pad|><|audio_end|>", true});
                } else {
                    out_err = "unsupported content part type '" + pt + "'";
                    return false;
                }
            }
            return true;
        }
        segs.push_back({qwen4_as_text(content), false});
        return true;
    };

    std::string out;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string role = m["role"].get<std::string>();
        const OJson content = m.contains("content") ? m["content"] : OJson(nullptr);
        if (role == "system") {
            out += "<|im_start|>system\n";
            std::vector<Seg> csegs;
            if (!render_content(csegs, content)) return false;
            bool has_text = false;
            for (const auto& s : csegs) {
                if (!s.text.empty()) has_text = true;
                out += s.text;
            }
            if (static_cast<int>(i) == tools_target && !tools_norm.empty()) {
                if (has_text) out += "\n\n";
                out += "# Tools\n\n"
                       "You may call one or more functions to assist with the user query.\n\n"
                       "You are provided with function signatures within <tools></tools> XML tags:\n"
                       "<tools>\n";
                for (const auto& t : tools_norm) {
                    out += py_json_dumps(t) + "\n";
                }
                out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                       "<tool_call>\n"
                       "<function={function-name}>\n"
                       "<parameter={parameter-name}>\n"
                       "{parameter-value}\n"
                       "</parameter>\n"
                       "</function>\n"
                       "</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (role == "user") {
            out += "<|im_start|>user\n";
            std::vector<Seg> csegs;
            if (!render_content(csegs, content)) return false;
            for (const auto& s : csegs) out += s.text;
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n";
            std::vector<Seg> csegs;
            if (!render_content(csegs, content)) return false;
            for (const auto& s : csegs) out += s.text;
            out += "\n<|im_end|>\n";
        } else if (role == "assistant") {
            out += "<|im_start|>assistant\n";
            std::vector<Seg> cblock;
            if (!render_content(cblock, content)) return false;
            for (auto& s : cblock) {
                if (s.text.empty()) continue;
                if (s.allow_special) break;
                s.text = lstrip_copy(s.text);
                if (!s.text.empty()) break;
            }
            for (auto it = cblock.rbegin(); it != cblock.rend(); ++it) {
                if (it->text.empty()) continue;
                if (it->allow_special) break;
                it->text = rstrip_copy(it->text);
                if (!it->text.empty()) break;
            }
            std::string reasoning_txt;
            if (m.contains("reasoning_content") && !m["reasoning_content"].is_null()) {
                const auto& rc = m["reasoning_content"];
                if (rc.is_string()) {
                    reasoning_txt = rc.get<std::string>();
                } else if (rc.is_array()) {
                    for (const auto& p : rc) {
                        if (p.is_string()) reasoning_txt += p.get<std::string>();
                        else if (p.is_object() && (!p.contains("type") || p["type"] == "text") && p.contains("text") && p["text"].is_string()) {
                            reasoning_txt += p["text"].get<std::string>();
                        } else {
                            reasoning_txt += qwen4_as_text(p);
                        }
                    }
                } else {
                    reasoning_txt = qwen4_as_text(rc);
                }
            }
            out += "<think>" + strip_copy(reasoning_txt) + "</think>";
            for (const auto& s : cblock) out += s.text;
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    if (!tc.is_object()) continue;
                    std::string fn_name;
                    OJson args_raw = nullptr;
                    if (tc.contains("function") && tc["function"].is_object()) {
                        const auto& fn = tc["function"];
                        if (fn.contains("name") && fn["name"].is_string()) fn_name = fn["name"].get<std::string>();
                        if (fn.contains("arguments")) args_raw = fn["arguments"];
                    } else {
                        if (tc.contains("name") && tc["name"].is_string()) fn_name = tc["name"].get<std::string>();
                        if (tc.contains("arguments")) args_raw = tc["arguments"];
                    }
                    OJson args_parsed = args_raw;
                    if (args_parsed.is_string()) {
                        const std::string s = strip_copy(args_parsed.get<std::string>());
                        if (s.empty()) {
                            args_parsed = OJson::object();
                        } else {
                            try {
                                args_parsed = OJson::parse(s);
                            } catch (...) {
                                out_err = "tool arguments not valid JSON";
                                return false;
                            }
                        }
                    }
                    out += "<tool_call>\n<function=" + fn_name + ">\n";
                    if (args_parsed.is_object()) {
                        for (auto it = args_parsed.begin(); it != args_parsed.end(); ++it) {
                            out += "<parameter=" + it.key() + ">\n" + qwen4_as_text(it.value()) + "\n</parameter>\n";
                        }
                    } else if (args_parsed.is_array()) {
                        for (const auto& item : args_parsed) {
                            if (item.is_object()) {
                                for (auto it = item.begin(); it != item.end(); ++it) {
                                    out += "<parameter=" + it.key() + ">\n" + qwen4_as_text(it.value()) + "\n</parameter>\n";
                                }
                            }
                        }
                    }
                    out += "</function>\n</tool_call>";
                }
            }
            out += "<|im_end|>\n";
        }
    }

    out += "<|im_start|>assistant\n<think>";
    if (eff == "off") out += "</think>";
    out_prompt = std::move(out);
    out_stops = {"<|im_end|>", "<|endoftext|>"};
    return true;
}

bool render_chat_prompt_exact(DialectKind dialect, const TemplateContext& ctx, const moengine::Json& messages_arr,
                              const ChatPromptOptions& opts, bool& out_used, std::string& out_prompt,
                              std::vector<std::string>& out_stops, std::string& out_err) {
    out_used = false;
    out_prompt.clear();
    out_stops.clear();

    if (ctx.chat_protocol == "qwen4") {
        out_used = true;
        return render_qwen4_protocol(messages_arr, opts, out_prompt, out_stops, out_err);
    }

    if (ctx.chat_template.empty()) {
        return true;  // Caller falls back to built-in dialect renderer
    }

    moengine::Json clean_msgs;
    if (!validate_and_preprocess_messages(dialect, messages_arr, opts, clean_msgs, out_err)) {
        out_used = true;
        return false;
    }

    OJson msgs = to_nlohmann(clean_msgs);
    reorder_tool_results_inplace(msgs);
    normalize_tool_call_args_to_objects(msgs);

    OJson tools_json = nullptr;
    if (opts.tools && opts.tools->is_array() && !opts.tools->items.empty() && !tool_choice_is_none(opts.tool_choice)) {
        tools_json = OJson::array();
        for (const auto& t : opts.tools->items) {
            tools_json.push_back(to_nlohmann(normalize_tool_obj(t)));
        }
    }

    OJson ctx_obj = OJson::object();
    ctx_obj["add_generation_prompt"] = true;
    if (!tools_json.is_null()) ctx_obj["tools"] = std::move(tools_json);
    if (opts.response_format && opts.response_format->is_object()) {
        ctx_obj["response_format"] = to_nlohmann(*opts.response_format);
    }
    if (!ctx.bos_token.empty()) ctx_obj["bos_token"] = ctx.bos_token;
    if (!ctx.eos_token.empty()) ctx_obj["eos_token"] = ctx.eos_token;

    bool has_et = opts.has_enable_thinking;
    bool et_val = opts.enable_thinking;
    std::string effort_raw = opts.reasoning_effort;
    if (opts.chat_template_kwargs && opts.chat_template_kwargs->is_object()) {
        if (!has_et) {
            if (const moengine::Json* ket = opts.chat_template_kwargs->get("enable_thinking"); ket && ket->is_bool()) {
                has_et = true;
                et_val = ket->b;
            }
        }
        if (effort_raw.empty()) {
            if (const moengine::Json* kre = opts.chat_template_kwargs->get("reasoning_effort"); kre && kre->is_string()) {
                effort_raw = kre->s;
            }
        }
    }

    const std::string effort_lo = to_lower_copy(trim_copy(effort_raw));
    const bool thinking_off = (has_et && !et_val) ||
                              effort_lo == "none" || effort_lo == "no_think" || effort_lo == "off" ||
                              effort_lo == "disabled" || effort_lo == "false";

    if (dialect == DialectKind::AddressedAtem) {
        name_tool_messages_for_atem(msgs);
        std::string eff = "xhigh";
        if (thinking_off || effort_lo == "low" || effort_lo == "minimal") {
            eff = "low";
        } else if (effort_lo == "medium") {
            eff = "medium";
        } else if (effort_lo == "high") {
            eff = "high";
        } else if (effort_lo == "xhigh" || effort_lo == "max") {
            eff = "xhigh";
        }
        ctx_obj["reasoning_effort"] = eff;
        ctx_obj["cutoff_date"] = "2026-02-28";
        ctx_obj["current_date"] = today_iso_date();
        if (!ctx_obj.contains("bos_token")) ctx_obj["bos_token"] = "<|begin_of_text|>";
    } else if (dialect == DialectKind::OpensourceXml) {
        ctx_obj["reasoning_effort"] = thinking_off ? "no_think" : "high";
        ctx_obj["preserved_thinking"] = true;
    } else if (dialect == DialectKind::MessageBlock) {
        for (auto& m : msgs) {
            if (m.is_object() && m.contains("role") && m["role"].is_string() && m["role"] == "developer") {
                m["role"] = "system";
            }
        }
        bool set_numeric = false;
        if (effort_lo.empty() && opts.chat_template_kwargs && opts.chat_template_kwargs->is_object()) {
            if (const moengine::Json* kre = opts.chat_template_kwargs->get("reasoning_effort"); kre && kre->is_number()) {
                ctx_obj["reasoning_effort"] = kre->as_double();
                set_numeric = true;
            }
        }
        if (!set_numeric) {
            if (thinking_off) {
                ctx_obj["reasoning_effort"] = "none";
            } else if (!effort_lo.empty()) {
                char* ep = nullptr;
                const double parsed = std::strtod(effort_lo.c_str(), &ep);
                if (ep != effort_lo.c_str() && *ep == '\0' && std::isfinite(parsed)) {
                    ctx_obj["reasoning_effort"] = parsed;
                } else {
                    ctx_obj["reasoning_effort"] = effort_lo;
                }
            }
        }
    } else {
        if (has_et) ctx_obj["enable_thinking"] = et_val;
        if (!effort_lo.empty()) ctx_obj["reasoning_effort"] = effort_lo;
    }

    // Forward additional chat_template_kwargs (e.g. cutoff_date, current_date, preserved_thinking, deferred_render_mode)
    // without allowing callers to clobber validated messages, tools, or normalized reasoning_effort.
    if (opts.chat_template_kwargs && opts.chat_template_kwargs->is_object()) {
        for (const auto& [k, v] : opts.chat_template_kwargs->members) {
            if (k == "messages" || k == "tools" || k == "reasoning_effort" || k == "enable_thinking") continue;
            ctx_obj[k] = to_nlohmann(v);
        }
    }

    ctx_obj["messages"] = std::move(msgs);

    try {
        auto root = minja::Parser::parse(ctx.chat_template, {});
        auto mctx = minja::Context::make(minja::Value(ctx_obj));
        mctx->set(
            "float",
            minja::simple_function("float", {"value", "default"},
                                   [](const std::shared_ptr<minja::Context>&, minja::Value& args) -> minja::Value {
                                       double def_val = 0.0;
                                       if (args.contains("default") && args.at("default").is_number()) {
                                           def_val = args.at("default").get<double>();
                                       }
                                       if (!args.contains("value")) return minja::Value(def_val);
                                       const auto& v = args.at("value");
                                       if (v.is_number_float()) return v;
                                       if (v.is_number_integer()) return minja::Value(static_cast<double>(v.get<int64_t>()));
                                       if (v.is_boolean()) return minja::Value(v.get<bool>() ? 1.0 : 0.0);
                                       if (v.is_string()) {
                                           const std::string s = v.get<std::string>();
                                           char* ep = nullptr;
                                           const double d = std::strtod(s.c_str(), &ep);
                                           if (ep != s.c_str() && *ep == '\0' && std::isfinite(d)) return minja::Value(d);
                                       }
                                       return minja::Value(def_val);
                                   }));
        mctx->set(
            "tojson",
            minja::simple_function("tojson", {"value", "indent", "ensure_ascii", "sort_keys", "separators"},
                                   [](const std::shared_ptr<minja::Context>&, minja::Value& args) {
                                       const int64_t indent = args.get<int64_t>("indent", -1);
                                       const bool sort_keys = args.get<bool>("sort_keys", false);
                                       bool has_seps = false;
                                       std::string item_sep = ", ";
                                       std::string kv_sep = ": ";
                                       if (args.contains("separators")) {
                                           const auto& seps = args.at("separators");
                                           if (seps.is_array() && seps.size() == 2) {
                                               item_sep = seps.at(0).get<std::string>();
                                               kv_sep = seps.at(1).get<std::string>();
                                               has_seps = true;
                                           }
                                       }
                                       if (indent < 0 && (sort_keys || has_seps)) {
                                           return minja::Value(
                                               minja_to_json_str(args.at("value"), sort_keys, item_sep, kv_sep));
                                       }
                                       return minja::Value(args.at("value").dump(indent, /* to_json= */ true));
                                   }));
        std::string rendered = root->render(mctx);
        if (dialect == DialectKind::AddressedAtem &&
            rendered.find("<|patch|>") != std::string::npos &&
            rendered.find("<|image_start|><|patch|>") == std::string::npos) {
            rendered = replace_all(std::move(rendered), "<|patch|>", "<|image_start|><|patch|><|image_end|>");
        }
        out_used = true;
        out_prompt = std::move(rendered);
        out_stops = default_stops_for(dialect, ctx);
        return true;
    } catch (const std::exception& e) {
        out_used = true;
        out_err = std::string("chat template render failed: ") + e.what();
        return false;
    }
}

}  // namespace moengine::program::serve_cpp
