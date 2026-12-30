// src/program/server/dialect_templates.cpp - dialect detection and chat prompt rendering.
#include "dialect_internal.hpp"

namespace moengine::program::serve_cpp {

std::string dialect_image_pad_token(DialectKind dialect) {
    switch (dialect) {
        case DialectKind::InstBracket: return "[IMG]";
        case DialectKind::AddressedAtem: return "<|patch|>";
        case DialectKind::OpensourceXml: return "<｜hy_image▁pad:opensource｜>";
        case DialectKind::MessageBlock: return "<|unused_200054|>";
        case DialectKind::ChatML:
        default: return "<|image_pad|>";
    }
}

bool expand_prompt_image_pads(DialectKind dialect, std::string& prompt, const std::vector<int>& pad_counts,
                              std::string& out_err) {
    out_err.clear();
    if (pad_counts.empty()) return true;
    const std::string pad = dialect_image_pad_token(dialect);
    std::string expanded;
    expanded.reserve(prompt.size() + pad.size() * 256);
    size_t pos = 0;
    size_t img_idx = 0;
    while (pos < prompt.size()) {
        const size_t hit = prompt.find(pad, pos);
        if (hit == std::string::npos) {
            expanded.append(prompt, pos, prompt.size() - pos);
            break;
        }
        expanded.append(prompt, pos, hit - pos);
        if (img_idx >= pad_counts.size()) {
            out_err = "prompt contains more image placeholders than attached images";
            return false;
        }
        const int n = pad_counts[img_idx++];
        if (n < 1) {
            out_err = "vision encoder returned zero image tokens";
            return false;
        }
        for (int k = 0; k < n; ++k) expanded += pad;
        pos = hit + pad.size();
    }
    if (img_idx != pad_counts.size()) {
        out_err = "prompt image placeholders (" + std::to_string(img_idx) + ") do not match attached images (" +
                  std::to_string(pad_counts.size()) + ")";
        return false;
    }
    prompt = std::move(expanded);
    return true;
}

const char* dialect_name(DialectKind kind) {
    switch (kind) {
        case DialectKind::InstBracket: return "inst_bracket";
        case DialectKind::AddressedAtem: return "addressed_atem";
        case DialectKind::OpensourceXml: return "opensource_xml";
        case DialectKind::MessageBlock: return "message_block";
        case DialectKind::ChatML:
        default: return "chatml";
    }
}

DialectKind detect_dialect(const std::string& chat_template) {
    if (chat_template.find(":opensource") != std::string::npos) {
        return DialectKind::OpensourceXml;
    }
    if (chat_template.find("<|message_user|>") != std::string::npos &&
        chat_template.find("<|content_text|>") != std::string::npos &&
        chat_template.find("<|end_message|>") != std::string::npos) {
        return DialectKind::MessageBlock;
    }
    if (chat_template.find("<|start|>") != std::string::npos &&
        chat_template.find("<|message|>") != std::string::npos) {
        return DialectKind::AddressedAtem;
    }
    if (chat_template.find("[INST]") != std::string::npos &&
        chat_template.find("<|im_start|>") == std::string::npos) {
        return DialectKind::InstBracket;
    }
    return DialectKind::ChatML;
}

bool render_chat_prompt(DialectKind dialect, const moengine::Json& messages_arr, const ChatPromptOptions& opts,
                        std::string& out_prompt, std::vector<std::string>& out_stops, std::string& out_err) {
    out_prompt.clear();
    out_stops.clear();
    if (!messages_arr.is_array() || messages_arr.items.empty()) {
        out_err = "messages: expected a non-empty array";
        return false;
    }

    const bool tools_active = opts.tools && opts.tools->is_array() && !opts.tools->items.empty() &&
                              !tool_choice_is_none(opts.tool_choice);
    const std::string effort_lo = to_lower_copy(trim_copy(opts.reasoning_effort));
    const bool thinking_off = (opts.has_enable_thinking && !opts.enable_thinking) ||
                              effort_lo == "none" || effort_lo == "no_think" || effort_lo == "off" ||
                              effort_lo == "disabled" || effort_lo == "false";

    // Pre-validate every message and extract text.
    struct Msg {
        std::string role;
        std::string content;
        std::string reasoning;
        std::string name;
        std::string tool_call_id;
        const moengine::Json* tool_calls = nullptr;
    };
    std::vector<Msg> msgs;
    msgs.reserve(messages_arr.items.size());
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
        Msg item;
        item.role = role->s;
        if (!extract_text_content(dialect, m.get("content"), opts.image_dir, item.content, out_err, opts.out_images,
                                  dialect == DialectKind::AddressedAtem)) {
            return false;
        }
        if (const moengine::Json* rc = m.get("reasoning_content"); rc && rc->is_string()) item.reasoning = rc->s;
        if (const moengine::Json* nm = m.get("name"); nm && nm->is_string()) item.name = nm->s;
        if (const moengine::Json* tid = m.get("tool_call_id"); tid && tid->is_string()) item.tool_call_id = tid->s;
        if (const moengine::Json* tc = m.get("tool_calls"); tc && tc->is_array() && !tc->items.empty()) item.tool_calls = tc;
        msgs.push_back(std::move(item));
    }

    if (dialect == DialectKind::InstBracket) {
        out_prompt = "<s>";
        std::string sys;
        for (const auto& m : msgs) {
            if (m.role == "system" || m.role == "developer") {
                if (!sys.empty()) sys += "\n\n";
                sys += m.content;
            }
        }
        if (!sys.empty()) out_prompt += "[SYSTEM_PROMPT]" + sys + "[/SYSTEM_PROMPT]";
        if (tools_active) {
            moengine::Json norm = moengine::Json::make_array();
            for (const auto& t : opts.tools->items) norm.items.push_back(normalize_tool_obj(t));
            out_prompt += "[AVAILABLE_TOOLS]" + dump_json(norm) + "[/AVAILABLE_TOOLS]";
        }
        std::string eff = "high";
        if (thinking_off || effort_lo == "low" || effort_lo == "minimal") eff = "low";
        else if (effort_lo == "xhigh" || effort_lo == "max") eff = "max";
        out_prompt += "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + eff + "\"}[/MODEL_SETTINGS]";

        for (const auto& m : msgs) {
            if (m.role == "system" || m.role == "developer") continue;
            if (m.role == "user") {
                out_prompt += "[INST]" + m.content + "[/INST]";
            } else if (m.role == "tool") {
                out_prompt += "[TOOL_RESULTS]" + m.content + "[/TOOL_RESULTS]";
            } else if (m.role == "assistant") {
                if (!m.reasoning.empty()) out_prompt += "[THINK]" + m.reasoning + "[/THINK]";
                out_prompt += m.content;
                if (m.tool_calls) {
                    for (const moengine::Json& c : m.tool_calls->items) {
                        const moengine::Json* fn = (c.get("function") && c.get("function")->is_object()) ? c.get("function") : &c;
                        const moengine::Json* fn_name = fn->get("name");
                        if (fn_name && fn_name->is_string()) {
                            out_prompt += "[TOOL_CALLS]" + fn_name->s + "[ARGS]" + normalize_args_json(fn->get("arguments"));
                        }
                    }
                }
                out_prompt += "</s>";
            } else {
                out_prompt += "[INST]" + m.content + "[/INST]";
            }
        }
        out_stops.push_back("</s>");
        return true;
    }

    if (dialect == DialectKind::AddressedAtem) {
        auto esc_ctrl = [](const std::string& s) { return escape_atem_ctrl(s); };
        out_prompt = "<|begin_of_text|>";
        std::string sys;
        for (const auto& m : msgs) {
            if (m.role == "system" || m.role == "developer") {
                if (!sys.empty()) sys += "\n\n";
                sys += m.content;
            }
        }
        int strength = 512;
        if (thinking_off || effort_lo == "low" || effort_lo == "minimal") strength = 8;
        else if (effort_lo == "medium") strength = 32;
        else if (effort_lo == "high") strength = 256;
        if (!sys.empty()) sys += "\n\n";
        sys += "Reasoning strength: " + std::to_string(strength) + ".";
        if (tools_active) {
            moengine::Json norm = moengine::Json::make_array();
            for (const auto& t : opts.tools->items) norm.items.push_back(normalize_tool_obj(t));
            sys += "\n\n# Tools\n" + dump_json(norm);
        }
        out_prompt += "<|start|>system<|message|>" + sys + "<|eot|>";

        for (const auto& m : msgs) {
            if (m.role == "system" || m.role == "developer") continue;
            if (m.role == "user") {
                out_prompt += "<|start|>user<|message|>" + m.content + "<|eot|>";
            } else if (m.role == "tool") {
                const std::string tname = m.name.empty() ? "tool" : m.name;
                out_prompt += "<|start|>tool " + esc_ctrl(tname) + "<|message|><tool_output name=\"" +
                              html_escape_attr(tname) + "\">\n" + m.content + "\n</tool_output><|eot|>";
            } else if (m.role == "assistant") {
                if (!m.reasoning.empty()) {
                    out_prompt += "<|start|>assistant to=self<|message|>" + esc_ctrl(m.reasoning) + "<|eom|>";
                }
                if (m.tool_calls) {
                    std::string calls = "<atem:function_calls>";
                    for (const moengine::Json& c : m.tool_calls->items) {
                        const moengine::Json* fn = (c.get("function") && c.get("function")->is_object()) ? c.get("function") : &c;
                        const moengine::Json* fn_name = fn->get("name");
                        if (!fn_name || !fn_name->is_string()) continue;
                        calls += "<atem:invoke name=\"" + html_escape_attr(fn_name->s) + "\">";
                        moengine::Json arg_obj;
                        std::string jerr;
                        const std::string ajson = normalize_args_json(fn->get("arguments"));
                        if (moengine::parse_json(ajson, arg_obj, jerr) && arg_obj.is_object()) {
                            for (const auto& [k, v] : arg_obj.members) {
                                std::string vs = v.is_string() ? v.s : dump_json(v);
                                for (size_t pos = 0; (pos = vs.find("</atem:", pos)) != std::string::npos; pos += 4) {
                                    vs.replace(pos, 2, "&lt;/");
                                }
                                calls += "<atem:parameter name=\"" + html_escape_attr(k) + "\">" + vs + "</atem:parameter>";
                            }
                        }
                        calls += "</atem:invoke>";
                    }
                    calls += "</atem:function_calls>";
                    out_prompt += "<|start|>assistant to=tool<|message|>" + calls + "<|eom|>";
                }
                if (!m.content.empty() || !m.tool_calls) {
                    out_prompt += "<|start|>assistant to=user<|message|>" + m.content + "<|eot|>";
                }
            }
        }
        out_prompt += "<|start|>assistant";
        out_stops.push_back("<|eot|>");
        out_stops.push_back("<|end_of_text|>");
        return true;
    }

    if (dialect == DialectKind::OpensourceXml) {
        static const std::string kS = "<｜hy_start:opensource｜>";
        static const std::string kM = "<｜hy_middle:opensource｜>";
        static const std::string kE = "<｜hy_end:opensource｜>";
        std::string sys;
        for (const auto& m : msgs) {
            if (m.role == "system" || m.role == "developer") {
                if (!sys.empty()) sys += "\n\n";
                sys += m.content;
            }
        }
        if (tools_active) {
            moengine::Json norm = moengine::Json::make_array();
            for (const auto& t : opts.tools->items) norm.items.push_back(normalize_tool_obj(t));
            if (!sys.empty()) sys += "\n\n";
            sys += "# Tools\n" + dump_json(norm);
        }
        if (!sys.empty()) out_prompt += kS + "system" + kM + sys + kE;
        for (const auto& m : msgs) {
            if (m.role == "system" || m.role == "developer") continue;
            if (m.role == "user") {
                out_prompt += kS + "user" + kM + m.content + kE;
            } else if (m.role == "tool") {
                out_prompt += kS + "tool" + kM + m.content + kE;
            } else if (m.role == "assistant") {
                std::string body;
                if (!m.reasoning.empty()) body += "<think:opensource>" + m.reasoning + "</think:opensource>";
                body += m.content;
                if (m.tool_calls) {
                    body += "<tool_calls:opensource>";
                    for (const moengine::Json& c : m.tool_calls->items) {
                        const moengine::Json* fn = (c.get("function") && c.get("function")->is_object()) ? c.get("function") : &c;
                        const moengine::Json* fn_name = fn->get("name");
                        if (!fn_name || !fn_name->is_string()) continue;
                        body += "<tool_call:opensource>" + fn_name->s;
                        moengine::Json arg_obj;
                        std::string jerr;
                        const std::string ajson = normalize_args_json(fn->get("arguments"));
                        if (moengine::parse_json(ajson, arg_obj, jerr) && arg_obj.is_object()) {
                            for (const auto& [k, v] : arg_obj.members) {
                                std::string vs = v.is_string() ? v.s : dump_json(v);
                                for (size_t pos = 0; (pos = vs.find("</arg_value:opensource>", pos)) != std::string::npos; pos += 4) {
                                    vs.replace(pos, 2, "&lt;/");
                                }
                                body += "<arg_key:opensource>" + k + "</arg_key:opensource><arg_value:opensource>" + vs +
                                        "</arg_value:opensource>";
                            }
                        }
                        body += "</tool_call:opensource>";
                    }
                    body += "</tool_calls:opensource>";
                }
                out_prompt += kS + "assistant" + kM + body + kE;
            }
        }
        out_prompt += kS + "assistant" + kM;
        if (thinking_off) out_prompt += "<think:opensource></think:opensource>";
        else out_prompt += "<think:opensource>";
        out_stops.push_back(kE);
        return true;
    }

    if (dialect == DialectKind::MessageBlock) {
        static const std::string kMsgUser = "<|message_user|>";
        static const std::string kMsgModel = "<|message_model|>";
        static const std::string kMsgSystem = "<|message_system|>";
        static const std::string kMsgTool = "<|message_tool|>";
        static const std::string kContentText = "<|content_text|>";
        static const std::string kContentThinking = "<|content_thinking|>";
        static const std::string kContentImage = "<|content_image|>";
        static const std::string kContentXml = "<|content_xml|>";
        static const std::string kContentToolJson = "<|content_invoke_tool_json|>";
        static const std::string kImagePad = "<|unused_200054|>";
        static const std::string kEndMsg = "<|end_message|>";
        static const std::string kEndSamp = "<|content_model_end_sampling|>";

        std::function<std::string(const moengine::Json&, bool)> dump_compact =
            [&](const moengine::Json& v, bool sort_keys) -> std::string {
            if (v.is_object()) {
                std::vector<std::string> keys;
                keys.reserve(v.members.size());
                for (const auto& [k, _] : v.members) keys.push_back(k);
                if (sort_keys) std::sort(keys.begin(), keys.end());
                std::string out = "{";
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    out += dump_json(moengine::Json::make_string(keys[i]));
                    out.push_back(':');
                    const moengine::Json* child = v.get(keys[i]);
                    out += child ? dump_compact(*child, sort_keys) : "null";
                }
                out.push_back('}');
                return out;
            }
            if (v.is_array()) {
                std::string out = "[";
                for (size_t i = 0; i < v.items.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    out += dump_compact(v.items[i], sort_keys);
                }
                out.push_back(']');
                return out;
            }
            return dump_json(v);
        };

        auto emit_thinking_effort = [&](std::string& dst) -> bool {
            double num = 0.9;
            bool has_num = false;
            std::string eff_raw = trim_copy(opts.reasoning_effort);
            if (eff_raw.empty() && opts.chat_template_kwargs && opts.chat_template_kwargs->is_object()) {
                if (const moengine::Json* kre = opts.chat_template_kwargs->get("reasoning_effort")) {
                    if (kre->is_number()) {
                        num = kre->as_double();
                        has_num = true;
                    } else if (kre->is_string()) {
                        eff_raw = trim_copy(kre->s);
                    }
                }
            }
            bool et_off = (opts.has_enable_thinking && !opts.enable_thinking);
            if (!opts.has_enable_thinking && opts.chat_template_kwargs && opts.chat_template_kwargs->is_object()) {
                if (const moengine::Json* ket = opts.chat_template_kwargs->get("enable_thinking"); ket && ket->is_bool()) {
                    et_off = !ket->b;
                }
            }
            if (!has_num) {
                const std::string key = to_lower_copy(eff_raw);
                if (et_off && key.empty()) {
                    num = 0.0;
                } else if (key.empty()) {
                    num = 0.9;
                } else if (key == "none" || key == "no_think" || key == "off" || key == "disabled" || key == "false") {
                    num = 0.0;
                } else if (key == "minimal") {
                    num = 0.1;
                } else if (key == "low") {
                    num = 0.2;
                } else if (key == "medium") {
                    num = 0.7;
                } else if (key == "high") {
                    num = 0.9;
                } else if (key == "xhigh" || key == "max") {
                    num = 0.99;
                } else {
                    char* ep = nullptr;
                    const double parsed = std::strtod(key.c_str(), &ep);
                    if (ep != key.c_str() && *ep == '\0' && std::isfinite(parsed)) {
                        num = parsed;
                    } else {
                        out_err = "Unknown reasoning_effort: " + eff_raw;
                        return false;
                    }
                }
            }
            if (!std::isfinite(num) || num < 0.0 || num > 0.99) {
                out_err = "reasoning_effort must be in [0.0, 0.99]";
                return false;
            }
            char nbuf[32];
            if (num == 0.0) {
                std::snprintf(nbuf, sizeof(nbuf), "0");
            } else {
                std::snprintf(nbuf, sizeof(nbuf), "%g", num);
            }
            dst += kMsgSystem + kContentText + "Thinking effort level: " + nbuf + kEndMsg;
            return true;
        };

        if (tools_active) {
            moengine::Json specs = moengine::Json::make_array();
            for (const auto& t : opts.tools->items) {
                const moengine::Json norm = normalize_tool_obj(t);
                const moengine::Json* fn = norm.get("function");
                const moengine::Json* nm = fn ? fn->get("name") : nullptr;
                const moengine::Json* desc = fn ? fn->get("description") : nullptr;
                const moengine::Json* params = fn ? fn->get("parameters") : nullptr;
                const moengine::Json* tt = norm.get("type");
                specs.items.push_back(moengine::Json::make_object({
                    {"description", moengine::Json::make_string(desc && desc->is_string() ? desc->s : "")},
                    {"name", moengine::Json::make_string(nm && nm->is_string() ? nm->s : "")},
                    {"parameters", params && params->is_object() ? *params : moengine::Json::make_object()},
                    {"type", moengine::Json::make_string(tt && tt->is_string() ? tt->s : "function")},
                }));
            }
            out_prompt += kMsgSystem + "tool_declare" + kContentXml + dump_compact(specs, true) + kEndMsg;
        }

        // Map tool_call_id -> function name for tool messages missing explicit `name`.
        std::vector<std::pair<std::string, std::string>> call_id_to_name;
        for (const auto& m : msgs) {
            if (m.role == "assistant" && m.tool_calls) {
                for (const moengine::Json& tc : m.tool_calls->items) {
                    const moengine::Json* id = tc.get("id");
                    const moengine::Json* fn = (tc.get("function") && tc.get("function")->is_object()) ? tc.get("function") : &tc;
                    const moengine::Json* fn_name = fn ? fn->get("name") : nullptr;
                    if (id && id->is_string() && fn_name && fn_name->is_string()) {
                        call_id_to_name.emplace_back(id->s, fn_name->s);
                    }
                }
            }
        }

        bool effort_emitted = false;
        for (size_t mi = 0; mi < msgs.size(); ++mi) {
            const auto& m = msgs[mi];
            const std::string role = (m.role == "developer") ? "system" : m.role;
            std::string rtok;
            if (role == "user") rtok = kMsgUser;
            else if (role == "assistant") rtok = kMsgModel;
            else if (role == "system") rtok = kMsgSystem;
            else if (role == "tool") rtok = kMsgTool;
            else {
                out_err = "Unknown message role: " + m.role;
                return false;
            }
            if (!effort_emitted && role != "system") {
                if (!emit_thinking_effort(out_prompt)) return false;
                effort_emitted = true;
            }
            if (role == "tool") {
                std::string tname = m.name;
                if (tname.empty() && !m.tool_call_id.empty()) {
                    for (const auto& [cid, fnm] : call_id_to_name) {
                        if (cid == m.tool_call_id) tname = fnm;
                    }
                }
                rtok += tname;
            } else if (role == "assistant" && !m.name.empty()) {
                rtok += m.name;
            }

            if (role == "assistant" && !m.reasoning.empty()) {
                out_prompt += rtok + kContentThinking + m.reasoning + kEndMsg;
            }

            const moengine::Json* raw_content = messages_arr.items[mi].get("content");
            if (raw_content && raw_content->is_array()) {
                // Split into per-part blocks (text vs image) matching the message-block wire format.
                const std::string img_ph = dialect_image_placeholder(DialectKind::MessageBlock);
                size_t p = 0;
                while (p < m.content.size()) {
                    const size_t hit = m.content.find(img_ph, p);
                    if (hit == std::string::npos) {
                        out_prompt += rtok + kContentText + m.content.substr(p) + kEndMsg;
                        break;
                    }
                    if (hit > p) {
                        out_prompt += rtok + kContentText + m.content.substr(p, hit - p) + kEndMsg;
                    }
                    if (role != "user" && role != "tool") {
                        out_err = "Image content is only supported for user and tool messages";
                        return false;
                    }
                    out_prompt += rtok + kContentImage + kImagePad + kEndMsg;
                    p = hit + img_ph.size();
                }
            } else if (!m.content.empty() || !(role == "assistant" && (m.tool_calls || !m.reasoning.empty()))) {
                out_prompt += rtok + kContentText + m.content + kEndMsg;
            }

            if (role == "assistant" && m.tool_calls) {
                for (const moengine::Json& c : m.tool_calls->items) {
                    const moengine::Json* fn = (c.get("function") && c.get("function")->is_object()) ? c.get("function") : &c;
                    const moengine::Json* fn_name = fn ? fn->get("name") : nullptr;
                    if (!fn_name || !fn_name->is_string()) continue;
                    moengine::Json args_v;
                    std::string jerr;
                    const std::string ajson = normalize_args_json(fn->get("arguments"));
                    if (!moengine::parse_json(ajson, args_v, jerr) || !args_v.is_object()) {
                        args_v = moengine::Json::make_object();
                    }
                    // Top-level args sorted (case-sensitive), nested values compact.
                    std::vector<std::string> akeys;
                    akeys.reserve(args_v.members.size());
                    for (const auto& [k, _] : args_v.members) akeys.push_back(k);
                    std::sort(akeys.begin(), akeys.end());
                    std::string args_str = "{";
                    for (size_t i = 0; i < akeys.size(); ++i) {
                        if (i > 0) args_str.push_back(',');
                        args_str += dump_json(moengine::Json::make_string(akeys[i])) + ":" +
                                    dump_compact(*args_v.get(akeys[i]), false);
                    }
                    args_str.push_back('}');
                    out_prompt += kMsgModel + fn_name->s + kContentToolJson +
                                  "{\"name\":" + dump_json(moengine::Json::make_string(fn_name->s)) +
                                  ",\"args\":" + args_str + "}" + kEndMsg;
                }
            }
            if (role == "assistant") {
                out_prompt += kEndSamp;
            }
        }
        if (!effort_emitted) {
            if (!emit_thinking_effort(out_prompt)) return false;
        }
        out_stops.push_back(kEndSamp);
        return true;
    }

    // Default: ChatML (standard)
    std::string sys;
    for (const auto& m : msgs) {
        if (m.role == "system" || m.role == "developer") {
            if (!sys.empty()) sys += "\n\n";
            sys += m.content;
        }
    }
    if (tools_active) {
        moengine::Json norm = moengine::Json::make_array();
        for (const auto& t : opts.tools->items) norm.items.push_back(normalize_tool_obj(t));
        if (!sys.empty()) sys += "\n\n";
        sys += "# Tools\n\nYou may call one or more functions to assist with the user query.\n"
               "<tools>\n" + dump_json(norm) + "\n</tools>\n"
               "For each function call, return a json object with function name and arguments within "
               "<tool_call></tool_call> XML tags.";
    }
    if (!sys.empty()) {
        out_prompt += "<|im_start|>system\n" + sys + "<|im_end|>\n";
    }
    for (const auto& m : msgs) {
        if (m.role == "system" || m.role == "developer") continue;
        if (m.role == "tool") {
            out_prompt += "<|im_start|>user\n<tool_response>\n" + m.content + "\n</tool_response><|im_end|>\n";
        } else if (m.role == "assistant") {
            std::string body;
            if (!m.reasoning.empty()) body += "<think>\n" + m.reasoning + "\n</think>\n";
            body += m.content;
            if (m.tool_calls) {
                for (const moengine::Json& c : m.tool_calls->items) {
                    const moengine::Json* fn = (c.get("function") && c.get("function")->is_object()) ? c.get("function") : &c;
                    const moengine::Json* fn_name = fn->get("name");
                    if (!fn_name || !fn_name->is_string()) continue;
                    moengine::Json args_v;
                    std::string jerr;
                    const std::string ajson = normalize_args_json(fn->get("arguments"));
                    if (!moengine::parse_json(ajson, args_v, jerr)) args_v = moengine::Json::make_object();
                    moengine::Json call_obj = moengine::Json::make_object({
                        {"name", moengine::Json::make_string(fn_name->s)},
                        {"arguments", std::move(args_v)},
                    });
                    if (!body.empty() && body.back() != '\n') body.push_back('\n');
                    body += "<tool_call>\n" + dump_json(call_obj) + "\n</tool_call>";
                }
            }
            out_prompt += "<|im_start|>assistant\n" + body + "<|im_end|>\n";
        } else {
            out_prompt += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
    }
    out_prompt += "<|im_start|>assistant\n";
    if (thinking_off) out_prompt += "<think>\n</think>\n";
    out_stops.push_back("<|im_end|>");
    return true;
}

// -----------------------------------------------------------------------------
// StreamParser
// -----------------------------------------------------------------------------


}  // namespace moengine::program::serve_cpp
