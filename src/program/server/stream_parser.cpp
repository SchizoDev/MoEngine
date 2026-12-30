// src/program/server/stream_parser.cpp - incremental 1-byte-safe reasoning/content/tool-call stream parser.
#include "dialect_internal.hpp"

namespace moengine::program::serve_cpp {
namespace {

void parse_atem_calls(const std::string& body, std::vector<ParsedToolCall>& out,
                      std::function<std::string()> make_id) {
    size_t pos = 0;
    while (true) {
        const size_t open = body.find("<atem:invoke", pos);
        if (open == std::string::npos) break;
        const size_t gt = body.find('>', open);
        if (gt == std::string::npos) break;
        const size_t close = body.find("</atem:invoke>", gt + 1);
        if (close == std::string::npos) break;

        const std::string tag = body.substr(open, gt - open);
        std::string name;
        const size_t nm = tag.find("name=");
        if (nm != std::string::npos) {
            const size_t q1 = tag.find('"', nm + 5);
            const size_t q2 = (q1 == std::string::npos) ? std::string::npos : tag.find('"', q1 + 1);
            if (q1 != std::string::npos && q2 != std::string::npos) {
                name = html_unescape(std::string_view(tag).substr(q1 + 1, q2 - q1 - 1));
            }
        }
        const std::string inner = body.substr(gt + 1, close - gt - 1);
        moengine::Json args = moengine::Json::make_object();
        size_t p = 0;
        while (true) {
            const size_t po = inner.find("<atem:parameter", p);
            if (po == std::string::npos) break;
            const size_t pgt = inner.find('>', po);
            if (pgt == std::string::npos) break;
            const size_t pc = inner.find("</atem:parameter>", pgt + 1);
            if (pc == std::string::npos) break;
            const std::string ptag = inner.substr(po, pgt - po);
            std::string pname;
            const size_t pnm = ptag.find("name=");
            if (pnm != std::string::npos) {
                const size_t q1 = ptag.find('"', pnm + 5);
                const size_t q2 = (q1 == std::string::npos) ? std::string::npos : ptag.find('"', q1 + 1);
                if (q1 != std::string::npos && q2 != std::string::npos) {
                    pname = html_unescape(std::string_view(ptag).substr(q1 + 1, q2 - q1 - 1));
                }
            }
            const std::string pval = inner.substr(pgt + 1, pc - pgt - 1);
            if (!pname.empty()) args.members[pname] = parse_or_string_json(pval);
            p = pc + 17;
        }
        if (!name.empty()) {
            out.push_back(ParsedToolCall{make_id(), name, dump_json(args)});
        }
        pos = close + 14;
    }
}

void parse_opensource_xml_call_block(const std::string& inner, std::vector<ParsedToolCall>& out,
                          std::function<std::string()> make_id) {
    static const std::string kKeyOpen = "<arg_key:opensource>";
    static const std::string kKeyClose = "</arg_key:opensource>";
    static const std::string kValOpen = "<arg_value:opensource>";
    static const std::string kValClose = "</arg_value:opensource>";

    const size_t first_arg = inner.find(kKeyOpen);
    const std::string name = trim_copy(first_arg == std::string::npos ? inner : inner.substr(0, first_arg));
    if (name.empty()) return;

    moengine::Json args = moengine::Json::make_object();
    size_t p = (first_arg == std::string::npos) ? inner.size() : first_arg;
    while (p < inner.size()) {
        const size_t ko = inner.find(kKeyOpen, p);
        if (ko == std::string::npos) break;
        const size_t kc = inner.find(kKeyClose, ko + kKeyOpen.size());
        if (kc == std::string::npos) break;
        const size_t vo = inner.find(kValOpen, kc + kKeyClose.size());
        if (vo == std::string::npos) break;
        const size_t vc = inner.find(kValClose, vo + kValOpen.size());
        if (vc == std::string::npos) break;
        const std::string k = trim_copy(std::string_view(inner).substr(ko + kKeyOpen.size(), kc - ko - kKeyOpen.size()));
        const std::string v = inner.substr(vo + kValOpen.size(), vc - vo - kValOpen.size());
        if (!k.empty()) args.members[k] = parse_or_string_json(v);
        p = vc + kValClose.size();
    }
    out.push_back(ParsedToolCall{make_id(), name, dump_json(args)});
}

bool parse_chatml_tool_call(const std::string& inner, ParsedToolCall& out, std::function<std::string()> make_id) {
    const std::string trimmed = trim_copy(inner);
    if (trimmed.empty()) return false;

    // 1. JSON style: {"name": "foo", "arguments": {...}}
    moengine::Json j;
    std::string jerr;
    if (moengine::parse_json(trimmed, j, jerr) && j.is_object()) {
        const moengine::Json* nm = j.get("name");
        if (nm && nm->is_string() && !nm->s.empty()) {
            out.id = make_id();
            out.name = nm->s;
            out.arguments_json = normalize_args_json(j.get("arguments"));
            return true;
        }
    }

    // 2. XML function style: <function=NAME><parameter=K>V</parameter></function>
    const size_t fn_pos = trimmed.find("<function=");
    if (fn_pos != std::string::npos) {
        const size_t gt = trimmed.find('>', fn_pos + 10);
        if (gt == std::string::npos) return false;
        const std::string name = trim_copy(std::string_view(trimmed).substr(fn_pos + 10, gt - fn_pos - 10));
        if (name.empty()) return false;
        moengine::Json args = moengine::Json::make_object();
        size_t p = gt + 1;
        while (p < trimmed.size()) {
            const size_t po = trimmed.find("<parameter=", p);
            if (po == std::string::npos) break;
            const size_t pgt = trimmed.find('>', po + 11);
            if (pgt == std::string::npos) break;
            const size_t pc = trimmed.find("</parameter>", pgt + 1);
            if (pc == std::string::npos) break;
            const std::string k = trim_copy(std::string_view(trimmed).substr(po + 11, pgt - po - 11));
            std::string v = trimmed.substr(pgt + 1, pc - pgt - 1);
            if (!v.empty() && v.front() == '\n') v.erase(0, 1);
            if (!v.empty() && v.back() == '\n') v.pop_back();
            if (!k.empty()) args.members[k] = parse_or_string_json(v);
            p = pc + 12;
        }
        out.id = make_id();
        out.name = name;
        out.arguments_json = dump_json(args);
        return true;
    }
    return false;
}


bool parse_message_block_tool_call(const std::string& inner, ParsedToolCall& out, std::function<std::string()> make_id) {
    const std::string trimmed = trim_copy(inner);
    if (trimmed.empty()) return false;
    moengine::Json j;
    std::string jerr;
    if (!moengine::parse_json(trimmed, j, jerr) || !j.is_object()) return false;
    const moengine::Json* nm = j.get("name");
    if (!nm || !nm->is_string() || nm->s.empty()) return false;
    const moengine::Json* args = j.get("args");
    if (!args) args = j.get("arguments");
    if (!args) args = j.get("parameters");
    out.id = make_id();
    out.name = nm->s;
    out.arguments_json = normalize_args_json(args);
    return true;
}

}  // namespace

bool prompt_ends_in_thinking(DialectKind dialect, std::string_view prompt) {
    size_t end = prompt.size();
    while (end > 0 && std::isspace(static_cast<unsigned char>(prompt[end - 1]))) --end;
    const std::string_view tail = prompt.substr(0, end);
    auto ends_with = [&](std::string_view suf) {
        return tail.size() >= suf.size() && tail.compare(tail.size() - suf.size(), suf.size(), suf) == 0;
    };
    switch (dialect) {
        case DialectKind::OpensourceXml:
            return ends_with("<think:opensource>") || ends_with("<think>");
        case DialectKind::InstBracket:
            return ends_with("[THINK]");
        case DialectKind::AddressedAtem:
            return ends_with("to=self<|message|>");
        case DialectKind::MessageBlock:
            return ends_with("<|content_thinking|>");
        case DialectKind::ChatML:
        default:
            return ends_with("<think>");
    }
}

StreamParser::StreamParser(DialectKind dialect, bool allow_thinking, bool allow_tools,
                           std::optional<bool> start_in_reasoning)
    : dialect_(dialect), allow_thinking_(allow_thinking), allow_tools_(allow_tools) {
    if (start_in_reasoning.has_value()) {
        if (*start_in_reasoning) state_ = 1;
    } else if (dialect_ == DialectKind::OpensourceXml && allow_thinking_) {
        // Legacy default when caller did not inspect rendered prompt: OpensourceXml opens `<think:opensource>`.
        state_ = 1;
    }
}

std::string StreamParser::next_call_id() {
    ++tool_count_;
    return "call_" + std::to_string(tool_count_);
}

bool StreamParser::in_reasoning() const {
    return state_ == 1;
}

void StreamParser::feed(const std::string& piece, std::vector<StreamEvent>& out) {
    if (piece.empty()) return;
    buf_ += piece;
    switch (dialect_) {
        case DialectKind::InstBracket: step_inst_bracket(false, out); break;
        case DialectKind::AddressedAtem: step_addressed_atem(false, out); break;
        case DialectKind::OpensourceXml: step_opensource_xml(false, out); break;
        case DialectKind::MessageBlock: step_message_block(false, out); break;
        case DialectKind::ChatML:
        default: step_chatml(false, out); break;
    }
}

void StreamParser::finish(std::vector<StreamEvent>& out) {
    switch (dialect_) {
        case DialectKind::InstBracket: step_inst_bracket(true, out); break;
        case DialectKind::AddressedAtem: step_addressed_atem(true, out); break;
        case DialectKind::OpensourceXml: step_opensource_xml(true, out); break;
        case DialectKind::MessageBlock: step_message_block(true, out); break;
        case DialectKind::ChatML:
        default: step_chatml(true, out); break;
    }
}

void StreamParser::step_chatml(bool eof, std::vector<StreamEvent>& out) {
    // state_: 0 = Content, 1 = Reasoning (<think>), 2 = ToolCall (<tool_call>)
    if (ended_) {
        buf_.clear();
        return;
    }
    static const std::string kThinkOpen = "<think>";
    static const std::string kThinkClose = "</think>";
    static const std::string kCallOpen = "<tool_call>";
    static const std::string kCallClose = "</tool_call>";
    static const std::string kEos = "<|im_end|>";

    auto emit = [&](StreamEvent::Kind k, const std::string& s) {
        if (!s.empty()) out.push_back(StreamEvent{k, s, {}});
    };
    auto strip_eos_tail = [&](std::string& s) -> bool {
        const size_t ep = s.find(kEos);
        if (ep != std::string::npos) {
            s.resize(ep);
            ended_ = true;
            return true;
        }
        return false;
    };

    for (;;) {
        if (state_ == 0) {
            if (strip_leading_nl_ && !buf_.empty()) {
                if (buf_[0] == '\n') buf_.erase(0, 1);
                strip_leading_nl_ = false;
            }
            const size_t p_think = buf_.find(kThinkOpen);
            const size_t p_call = allow_tools_ ? buf_.find(kCallOpen) : std::string::npos;
            const size_t p_eos = buf_.find(kEos);
            const size_t pos = std::min({p_think, p_call, p_eos});
            if (pos != std::string::npos) {
                emit(StreamEvent::Kind::Content, buf_.substr(0, pos));
                if (pos == p_eos) {
                    buf_.clear();
                    ended_ = true;
                    return;
                }
                if (pos == p_think) {
                    buf_.erase(0, pos + kThinkOpen.size());
                    state_ = 1;
                    reasoning_started_ = true;
                } else {
                    buf_.erase(0, pos + kCallOpen.size());
                    state_ = 2;
                }
                continue;
            }
            if (eof) {
                strip_eos_tail(buf_);
                emit(StreamEvent::Kind::Content, buf_);
                buf_.clear();
                return;
            }
            std::vector<std::string_view> hold{kEos, kThinkOpen};
            if (allow_tools_) hold.push_back(kCallOpen);
            const size_t keep = partial_marker_tail(buf_, hold);
            if (buf_.size() > keep) {
                emit(StreamEvent::Kind::Content, buf_.substr(0, buf_.size() - keep));
                buf_.erase(0, buf_.size() - keep);
            }
            return;
        }
        if (state_ == 1) {
            if (!reasoning_started_) {
                if (buf_.rfind(kThinkOpen, 0) == 0) {
                    buf_.erase(0, kThinkOpen.size());
                    reasoning_started_ = true;
                    continue;
                }
                if (!eof && !buf_.empty() && kThinkOpen.rfind(buf_, 0) == 0) {
                    return;
                }
                if (!buf_.empty()) reasoning_started_ = true;
            }
            const size_t p_close = buf_.find(kThinkClose);
            const size_t p_eos1 = buf_.find(kEos);
            const size_t pos = std::min(p_close, p_eos1);
            if (pos != std::string::npos) {
                emit(StreamEvent::Kind::Reasoning, buf_.substr(0, pos));
                if (pos == p_eos1) {
                    buf_.clear();
                    ended_ = true;
                    state_ = 0;
                    return;
                }
                buf_.erase(0, pos + kThinkClose.size());
                strip_leading_nl_ = true;
                state_ = 0;
                continue;
            }
            if (eof) {
                strip_eos_tail(buf_);
                emit(StreamEvent::Kind::Reasoning, buf_);
                buf_.clear();
                state_ = 0;
                return;
            }
            const size_t keep = partial_marker_tail(buf_, {kThinkClose, kEos});
            if (buf_.size() > keep) {
                emit(StreamEvent::Kind::Reasoning, buf_.substr(0, buf_.size() - keep));
                buf_.erase(0, buf_.size() - keep);
            }
            return;
        }
        // state_ == 2 (inside <tool_call>...</tool_call>)
        const size_t pos = buf_.find(kCallClose);
        if (pos != std::string::npos) {
            const std::string inner = buf_.substr(0, pos);
            buf_.erase(0, pos + kCallClose.size());
            ParsedToolCall tc;
            if (parse_chatml_tool_call(inner, tc, [this] { return next_call_id(); })) {
                out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
            } else {
                emit(StreamEvent::Kind::Content, kCallOpen + inner + kCallClose);
            }
            state_ = 0;
            continue;
        }
        if (eof) {
            ParsedToolCall tc;
            if (parse_chatml_tool_call(buf_, tc, [this] { return next_call_id(); })) {
                out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
            } else if (!buf_.empty()) {
                emit(StreamEvent::Kind::Content, kCallOpen + buf_);
            }
            buf_.clear();
            state_ = 0;
            return;
        }
        return;
    }
}

void StreamParser::step_inst_bracket(bool eof, std::vector<StreamEvent>& out) {
    // state_: 0 = Content, 1 = Reasoning ([THINK]), 2 = ToolCall ([TOOL_CALLS]name[ARGS]{...})
    if (ended_) {
        buf_.clear();
        return;
    }
    static const std::string kThinkOpen = "[THINK]";
    static const std::string kThinkClose = "[/THINK]";
    static const std::string kCallOpen = "[TOOL_CALLS]";
    static const std::string kArgs = "[ARGS]";
    static const std::string kCallId = "[CALL_ID]";
    static const std::string kEos = "</s>";

    auto emit = [&](StreamEvent::Kind k, const std::string& s) {
        if (!s.empty()) out.push_back(StreamEvent{k, s, {}});
    };
    auto strip_eos_tail = [&](std::string& s) -> bool {
        const size_t ep = s.find(kEos);
        if (ep != std::string::npos) {
            s.resize(ep);
            ended_ = true;
            return true;
        }
        return false;
    };

    auto parse_one_bracket_call = [&](const std::string& raw) {
        const size_t args_pos = raw.find(kArgs);
        if (args_pos == std::string::npos) {
            // Bare JSON array fallback `[ {"name": ..., "arguments": ...} ]`
            moengine::Json arr;
            std::string jerr;
            if (moengine::parse_json(trim_copy(raw), arr, jerr) && arr.is_array()) {
                for (const auto& el : arr.items) {
                    if (el.is_object() && el.get("name") && el.get("name")->is_string()) {
                        out.push_back(StreamEvent{
                            StreamEvent::Kind::ToolCall,
                            {},
                            ParsedToolCall{next_call_id(), el.get("name")->s, normalize_args_json(el.get("arguments"))},
                        });
                    }
                }
                return;
            }
            return;
        }
        std::string head = raw.substr(0, args_pos);
        std::string call_id;
        if (const size_t cid_pos = head.find(kCallId); cid_pos != std::string::npos) {
            call_id = trim_copy(head.substr(cid_pos + kCallId.size()));
            head.resize(cid_pos);
        }
        const std::string name = trim_copy(head);
        const std::string arg_raw = trim_copy(raw.substr(args_pos + kArgs.size()));
        if (!name.empty()) {
            moengine::Json dummy = moengine::Json::make_string(arg_raw);
            out.push_back(StreamEvent{
                StreamEvent::Kind::ToolCall,
                {},
                ParsedToolCall{call_id.empty() ? next_call_id() : call_id, name, normalize_args_json(&dummy)},
            });
        }
    };

    for (;;) {
        if (state_ == 0) {
            if (strip_leading_nl_ && !buf_.empty()) {
                if (buf_[0] == '\n') buf_.erase(0, 1);
                strip_leading_nl_ = false;
            }
            const size_t p_think = buf_.find(kThinkOpen);
            const size_t p_call = allow_tools_ ? buf_.find(kCallOpen) : std::string::npos;
            const size_t p_eos = buf_.find(kEos);
            const size_t pos = std::min({p_think, p_call, p_eos});
            if (pos != std::string::npos) {
                emit(StreamEvent::Kind::Content, buf_.substr(0, pos));
                if (pos == p_eos) {
                    buf_.clear();
                    ended_ = true;
                    return;
                }
                if (pos == p_think) {
                    buf_.erase(0, pos + kThinkOpen.size());
                    state_ = 1;
                    reasoning_started_ = true;
                } else {
                    buf_.erase(0, pos + kCallOpen.size());
                    state_ = 2;
                }
                continue;
            }
            if (eof) {
                strip_eos_tail(buf_);
                emit(StreamEvent::Kind::Content, buf_);
                buf_.clear();
                return;
            }
            std::vector<std::string_view> hold{kEos, kThinkOpen};
            if (allow_tools_) hold.push_back(kCallOpen);
            const size_t keep = partial_marker_tail(buf_, hold);
            if (buf_.size() > keep) {
                emit(StreamEvent::Kind::Content, buf_.substr(0, buf_.size() - keep));
                buf_.erase(0, buf_.size() - keep);
            }
            return;
        }
        if (state_ == 1) {
            if (!reasoning_started_) {
                if (buf_.rfind(kThinkOpen, 0) == 0) {
                    buf_.erase(0, kThinkOpen.size());
                    reasoning_started_ = true;
                    continue;
                }
                if (!eof && !buf_.empty() && kThinkOpen.rfind(buf_, 0) == 0) {
                    return;
                }
                if (!buf_.empty()) reasoning_started_ = true;
            }
            const size_t p_close = buf_.find(kThinkClose);
            const size_t p_eos1 = buf_.find(kEos);
            const size_t pos = std::min(p_close, p_eos1);
            if (pos != std::string::npos) {
                emit(StreamEvent::Kind::Reasoning, buf_.substr(0, pos));
                if (pos == p_eos1) {
                    buf_.clear();
                    ended_ = true;
                    state_ = 0;
                    return;
                }
                buf_.erase(0, pos + kThinkClose.size());
                strip_leading_nl_ = true;
                state_ = 0;
                continue;
            }
            if (eof) {
                strip_eos_tail(buf_);
                emit(StreamEvent::Kind::Reasoning, buf_);
                buf_.clear();
                state_ = 0;
                return;
            }
            const size_t keep = partial_marker_tail(buf_, {kThinkClose, kEos});
            if (buf_.size() > keep) {
                emit(StreamEvent::Kind::Reasoning, buf_.substr(0, buf_.size() - keep));
                buf_.erase(0, buf_.size() - keep);
            }
            return;
        }
        // state_ == 2 (inside [TOOL_CALLS]...; ends at next [TOOL_CALLS], </s>, or EOF)
        const size_t next_call = buf_.find(kCallOpen);
        const size_t p_eos2 = buf_.find(kEos);
        if (p_eos2 != std::string::npos && (next_call == std::string::npos || p_eos2 < next_call)) {
            if (p_eos2 > 0) parse_one_bracket_call(buf_.substr(0, p_eos2));
            buf_.clear();
            ended_ = true;
            state_ = 0;
            return;
        }
        if (next_call != std::string::npos) {
            parse_one_bracket_call(buf_.substr(0, next_call));
            buf_.erase(0, next_call + kCallOpen.size());
            continue;
        }
        if (eof) {
            strip_eos_tail(buf_);
            if (!buf_.empty()) parse_one_bracket_call(buf_);
            buf_.clear();
            state_ = 0;
            return;
        }
        return;
    }
}

void StreamParser::step_addressed_atem(bool eof, std::vector<StreamEvent>& out) {
    // state_: 0 = header/between, 1 = reasoning (to=self), 2 = content (to=user/commentary), 3 = tool call
    if (ended_) {
        buf_.clear();
        return;
    }
    static const std::string kStart = "<|start|>";
    static const std::string kStartAsst = "<|start|>assistant";
    static const std::string kMsg = "<|message|>";
    static const std::string kEom = "<|eom|>";
    static const std::string kEot = "<|eot|>";
    static const std::string kEndTxt = "<|end_of_text|>";

    auto emit = [&](StreamEvent::Kind k, const std::string& s) {
        if (!s.empty()) out.push_back(StreamEvent{k, s, {}});
    };

    for (;;) {
        if (ended_) {
            buf_.clear();
            return;
        }
        if (state_ == 0) {
            const size_t p_eot0 = buf_.find(kEot);
            const size_t p_end0 = buf_.find(kEndTxt);
            const size_t msg = buf_.find(kMsg);
            const size_t early_end = std::min(p_eot0, p_end0);
            if (early_end != std::string::npos && (msg == std::string::npos || early_end < msg)) {
                ended_ = true;
                buf_.clear();
                return;
            }
            if (msg != std::string::npos) {
                std::string head = trim_copy(std::string_view(buf_).substr(0, msg));
                for (;;) {
                    if (head.rfind(kStartAsst, 0) == 0) {
                        head = trim_copy(std::string_view(head).substr(kStartAsst.size()));
                    } else if (head.rfind(kStart, 0) == 0) {
                        head = trim_copy(std::string_view(head).substr(kStart.size()));
                    } else if (head.rfind("assistant", 0) == 0 &&
                               (head.size() == 9 || std::isspace(static_cast<unsigned char>(head[9])))) {
                        head = trim_copy(std::string_view(head).substr(9));
                    } else {
                        break;
                    }
                }
                buf_.erase(0, msg + kMsg.size());
                if (head.rfind("to=", 0) == 0) {
                    const std::string recip = trim_copy(std::string_view(head).substr(3));
                    if (recip == "self") state_ = 1;
                    else if (recip == "user" || recip == "commentary" || !allow_tools_) state_ = 2;
                    else state_ = 3;
                } else {
                    state_ = 2;
                }
                continue;
            }
            if (eof) {
                // Fallback if a mock/model emitted plain text without addressed headers.
                if (!buf_.empty() && buf_.find(kStart) == std::string::npos) {
                    emit(StreamEvent::Kind::Content, buf_);
                }
                buf_.clear();
                return;
            }
            // If buffer does not look like a header prefix (`to=`, `assistant to=`, or `<|start|>`), treat as plain content fallback.
            const std::string tr = trim_copy(buf_);
            static constexpr std::string_view kAsst = "assistant";
            bool looks_like_asst_hdr = (kAsst.rfind(tr, 0) == 0);
            if (!looks_like_asst_hdr && tr.rfind(kAsst, 0) == 0 &&
                (tr.size() == kAsst.size() || std::isspace(static_cast<unsigned char>(tr[kAsst.size()])))) {
                const std::string after = trim_copy(std::string_view(tr).substr(kAsst.size()));
                looks_like_asst_hdr =
                    after.empty() || after.rfind("to=", 0) == 0 || std::string_view("to=").rfind(after, 0) == 0;
            }
            if (!tr.empty() && tr[0] != '<' && tr.rfind("to=", 0) != 0 &&
                std::string_view("to=").rfind(tr, 0) != 0 && kStart.rfind(tr, 0) != 0 && !looks_like_asst_hdr) {
                state_ = 2;
                continue;
            }
            return;
        }
        const size_t p_eom = buf_.find(kEom);
        const size_t p_eot = buf_.find(kEot);
        const size_t p_end = buf_.find(kEndTxt);
        const size_t pos = std::min({p_eom, p_eot, p_end});
        if (pos != std::string::npos) {
            const std::string chunk = buf_.substr(0, pos);
            const bool is_eom = (pos == p_eom);
            const size_t mlen = is_eom ? kEom.size() : (pos == p_eot) ? kEot.size() : kEndTxt.size();
            buf_.erase(0, pos + mlen);
            if (state_ == 1) emit(StreamEvent::Kind::Reasoning, chunk);
            else if (state_ == 2) emit(StreamEvent::Kind::Content, chunk);
            else if (state_ == 3) {
                std::vector<ParsedToolCall> parsed;
                parse_atem_calls(chunk, parsed, [this] { return next_call_id(); });
                for (auto& tc : parsed) out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
            }
            if (is_eom) {
                state_ = 0;
            } else {
                ended_ = true;
                buf_.clear();
                return;
            }
            continue;
        }
        if (eof) {
            if (state_ == 1) emit(StreamEvent::Kind::Reasoning, buf_);
            else if (state_ == 2) emit(StreamEvent::Kind::Content, buf_);
            else if (state_ == 3) {
                std::vector<ParsedToolCall> parsed;
                parse_atem_calls(buf_, parsed, [this] { return next_call_id(); });
                for (auto& tc : parsed) out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
            }
            buf_.clear();
            state_ = 0;
            return;
        }
        if (state_ == 3) return;  // wait for closing <|eom|>/<|eot|> before parsing ATEM XML
        const size_t keep = partial_marker_tail(buf_, {kEom, kEot, kEndTxt});
        if (buf_.size() > keep) {
            emit(state_ == 1 ? StreamEvent::Kind::Reasoning : StreamEvent::Kind::Content,
                 buf_.substr(0, buf_.size() - keep));
            buf_.erase(0, buf_.size() - keep);
        }
        return;
    }
}

void StreamParser::step_opensource_xml(bool eof, std::vector<StreamEvent>& out) {
    // state_: 0 = Content, 1 = Reasoning (<think:opensource> or <think>), 2 = ToolCalls (<tool_calls:opensource>)
    if (ended_) {
        buf_.clear();
        return;
    }
    static const std::string kThinkOpen = "<think:opensource>";
    static const std::string kThinkClose = "</think:opensource>";
    static const std::string kThinkPlainOpen = "<think>";
    static const std::string kThinkPlainClose = "</think>";
    static const std::string kCallsOpen = "<tool_calls:opensource>";
    static const std::string kCallsClose = "</tool_calls:opensource>";
    static const std::string kCallOpen = "<tool_call:opensource>";
    static const std::string kCallClose = "</tool_call:opensource>";
    static const std::string kHyEnd = "<｜hy_end:opensource｜>";

    auto emit = [&](StreamEvent::Kind k, const std::string& s) {
        if (!s.empty()) out.push_back(StreamEvent{k, s, {}});
    };

    for (;;) {
        if (ended_) {
            buf_.clear();
            return;
        }
        if (state_ == 0) {
            if (strip_leading_nl_ && !buf_.empty()) {
                if (buf_[0] == '\n') buf_.erase(0, 1);
                strip_leading_nl_ = false;
            }
            const size_t p_to = buf_.find(kThinkOpen);
            const size_t p_tp = buf_.find(kThinkPlainOpen);
            const size_t p_cs = allow_tools_ ? buf_.find(kCallsOpen) : std::string::npos;
            const size_t p_c1 = allow_tools_ ? buf_.find(kCallOpen) : std::string::npos;
            const size_t p_he = buf_.find(kHyEnd);
            const size_t pos = std::min({p_to, p_tp, p_cs, p_c1, p_he});
            if (pos != std::string::npos) {
                emit(StreamEvent::Kind::Content, buf_.substr(0, pos));
                if (pos == p_he) {
                    buf_.clear();
                    ended_ = true;
                    return;
                }
                if (pos == p_to) {
                    buf_.erase(0, pos + kThinkOpen.size());
                    state_ = 1;
                    reasoning_started_ = true;
                } else if (pos == p_tp) {
                    buf_.erase(0, pos + kThinkPlainOpen.size());
                    state_ = 1;
                    reasoning_started_ = true;
                } else if (pos == p_cs) {
                    buf_.erase(0, pos + kCallsOpen.size());
                    state_ = 2;
                } else {
                    buf_.erase(0, pos + kCallOpen.size());
                    state_ = 3;
                }
                continue;
            }
            if (eof) {
                emit(StreamEvent::Kind::Content, buf_);
                buf_.clear();
                return;
            }
            std::vector<std::string_view> hold{kHyEnd, kThinkOpen, kThinkPlainOpen};
            if (allow_tools_) {
                hold.push_back(kCallsOpen);
                hold.push_back(kCallOpen);
            }
            const size_t keep = partial_marker_tail(buf_, hold);
            if (buf_.size() > keep) {
                emit(StreamEvent::Kind::Content, buf_.substr(0, buf_.size() - keep));
                buf_.erase(0, buf_.size() - keep);
            }
            return;
        }
        if (state_ == 1) {
            if (!reasoning_started_) {
                if (buf_.rfind(kThinkOpen, 0) == 0) {
                    buf_.erase(0, kThinkOpen.size());
                    reasoning_started_ = true;
                    continue;
                }
                if (buf_.rfind(kThinkPlainOpen, 0) == 0) {
                    buf_.erase(0, kThinkPlainOpen.size());
                    reasoning_started_ = true;
                    continue;
                }
                if (!eof && !buf_.empty() &&
                    (kThinkOpen.rfind(buf_, 0) == 0 || kThinkPlainOpen.rfind(buf_, 0) == 0)) {
                    return;
                }
                if (!buf_.empty()) reasoning_started_ = true;
            }
            const size_t p1 = buf_.find(kThinkClose);
            const size_t p2 = buf_.find(kThinkPlainClose);
            const size_t p3 = buf_.find(kHyEnd);
            const size_t pos = std::min({p1, p2, p3});
            if (pos != std::string::npos) {
                emit(StreamEvent::Kind::Reasoning, buf_.substr(0, pos));
                if (pos == p3) {
                    buf_.clear();
                    ended_ = true;
                    state_ = 0;
                    return;
                }
                buf_.erase(0, pos + (pos == p1 ? kThinkClose.size() : kThinkPlainClose.size()));
                strip_leading_nl_ = true;
                state_ = 0;
                continue;
            }
            if (eof) {
                emit(StreamEvent::Kind::Reasoning, buf_);
                buf_.clear();
                state_ = 0;
                return;
            }
            const size_t keep = partial_marker_tail(buf_, {kThinkClose, kThinkPlainClose, kHyEnd});
            if (buf_.size() > keep) {
                emit(StreamEvent::Kind::Reasoning, buf_.substr(0, buf_.size() - keep));
                buf_.erase(0, buf_.size() - keep);
            }
            return;
        }
        if (state_ == 2) {
            // Inside <tool_calls:opensource>...</tool_calls:opensource>
            const size_t cend = buf_.find(kCallsClose);
            const size_t co = buf_.find(kCallOpen);
            if (co != std::string::npos && (cend == std::string::npos || co < cend)) {
                const size_t cc = buf_.find(kCallClose, co + kCallOpen.size());
                if (cc == std::string::npos) {
                    if (!eof) return;
                    std::vector<ParsedToolCall> parsed;
                    parse_opensource_xml_call_block(buf_.substr(co + kCallOpen.size()), parsed, [this] { return next_call_id(); });
                    for (auto& tc : parsed) out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
                    buf_.clear();
                    state_ = 0;
                    return;
                }
                std::vector<ParsedToolCall> parsed;
                parse_opensource_xml_call_block(buf_.substr(co + kCallOpen.size(), cc - co - kCallOpen.size()), parsed,
                                     [this] { return next_call_id(); });
                for (auto& tc : parsed) out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
                buf_.erase(0, cc + kCallClose.size());
                continue;
            }
            if (cend != std::string::npos) {
                buf_.erase(0, cend + kCallsClose.size());
                state_ = 0;
                continue;
            }
            if (eof) {
                buf_.clear();
                state_ = 0;
            }
            return;
        }
        // state_ == 3: bare <tool_call:opensource>...</tool_call:opensource>
        const size_t cc = buf_.find(kCallClose);
        if (cc != std::string::npos) {
            std::vector<ParsedToolCall> parsed;
            parse_opensource_xml_call_block(buf_.substr(0, cc), parsed, [this] { return next_call_id(); });
            for (auto& tc : parsed) out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
            buf_.erase(0, cc + kCallClose.size());
            state_ = 0;
            continue;
        }
        static constexpr size_t kMaxParserBlockBytes = 4u << 20;
        if (eof || buf_.size() > kMaxParserBlockBytes) {
            std::vector<ParsedToolCall> parsed;
            parse_opensource_xml_call_block(buf_, parsed, [this] { return next_call_id(); });
            for (auto& tc : parsed) out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
            buf_.clear();
            state_ = 0;
        }
        return;
    }
}

void StreamParser::step_message_block(bool eof, std::vector<StreamEvent>& out) {
    // state_: 0 = Content / between blocks, 1 = Reasoning (<|content_thinking|>),
    //         2 = ToolCall (<|content_invoke_tool_json|>), 3 = Message header (after <|message_model|>)
    if (ended_) {
        buf_.clear();
        return;
    }
    static const std::string kMsgModel = "<|message_model|>";
    static const std::string kThink = "<|content_thinking|>";
    static const std::string kText = "<|content_text|>";
    static const std::string kToolJson = "<|content_invoke_tool_json|>";
    static const std::string kToolText = "<|content_invoke_tool_text|>";
    static const std::string kToolErr = "<|content_tool_error|>";
    static const std::string kEndMsg = "<|end_message|>";
    static const std::string kEndSamp = "<|content_model_end_sampling|>";

    auto emit = [&](StreamEvent::Kind k, const std::string& s) {
        if (!s.empty()) out.push_back(StreamEvent{k, s, {}});
    };

    for (;;) {
        if (ended_) {
            buf_.clear();
            return;
        }
        if (state_ == 0) {
            const size_t p_mod = buf_.find(kMsgModel);
            const size_t p_thk = buf_.find(kThink);
            const size_t p_txt = buf_.find(kText);
            const size_t p_tjs = buf_.find(kToolJson);
            const size_t p_ttx = buf_.find(kToolText);
            const size_t p_ter = buf_.find(kToolErr);
            const size_t p_end = buf_.find(kEndMsg);
            const size_t p_eos = buf_.find(kEndSamp);
            const size_t pos = std::min({p_mod, p_thk, p_txt, p_tjs, p_ttx, p_ter, p_end, p_eos});
            if (pos != std::string::npos) {
                emit(StreamEvent::Kind::Content, buf_.substr(0, pos));
                if (pos == p_eos) {
                    buf_.clear();
                    ended_ = true;
                    return;
                }
                if (pos == p_mod) {
                    buf_.erase(0, pos + kMsgModel.size());
                    state_ = 3;
                } else if (pos == p_thk) {
                    buf_.erase(0, pos + kThink.size());
                    state_ = 1;
                    reasoning_started_ = true;
                } else if (pos == p_txt) {
                    buf_.erase(0, pos + kText.size());
                } else if (pos == p_tjs) {
                    buf_.erase(0, pos + kToolJson.size());
                    state_ = allow_tools_ ? 2 : 0;
                } else if (pos == p_ttx) {
                    buf_.erase(0, pos + kToolText.size());
                } else if (pos == p_ter) {
                    buf_.erase(0, pos + kToolErr.size());
                } else {
                    buf_.erase(0, pos + kEndMsg.size());
                }
                continue;
            }
            if (eof) {
                emit(StreamEvent::Kind::Content, buf_);
                buf_.clear();
                return;
            }
            const size_t keep = partial_marker_tail(
                buf_, {kMsgModel, kThink, kText, kToolJson, kToolText, kToolErr, kEndMsg, kEndSamp});
            if (buf_.size() > keep) {
                emit(StreamEvent::Kind::Content, buf_.substr(0, buf_.size() - keep));
                buf_.erase(0, buf_.size() - keep);
            }
            return;
        }
        if (state_ == 1) {
            const size_t p_end = buf_.find(kEndMsg);
            const size_t p_eos = buf_.find(kEndSamp);
            const size_t p_tjs = buf_.find(kToolJson);
            const size_t p_txt = buf_.find(kText);
            const size_t p_thk = buf_.find(kThink);
            const size_t pos = std::min({p_end, p_eos, p_tjs, p_txt, p_thk});
            if (pos != std::string::npos) {
                emit(StreamEvent::Kind::Reasoning, buf_.substr(0, pos));
                if (pos == p_eos) {
                    buf_.clear();
                    ended_ = true;
                    state_ = 0;
                    return;
                }
                if (pos == p_end) {
                    buf_.erase(0, pos + kEndMsg.size());
                    state_ = 0;
                } else if (pos == p_tjs) {
                    buf_.erase(0, pos + kToolJson.size());
                    state_ = allow_tools_ ? 2 : 0;
                } else if (pos == p_txt) {
                    buf_.erase(0, pos + kText.size());
                    state_ = 0;
                } else {
                    buf_.erase(0, pos + kThink.size());
                }
                continue;
            }
            if (eof) {
                emit(StreamEvent::Kind::Reasoning, buf_);
                buf_.clear();
                state_ = 0;
                return;
            }
            const size_t keep = partial_marker_tail(buf_, {kEndMsg, kEndSamp, kToolJson, kText, kThink});
            if (buf_.size() > keep) {
                emit(StreamEvent::Kind::Reasoning, buf_.substr(0, buf_.size() - keep));
                buf_.erase(0, buf_.size() - keep);
            }
            return;
        }
        if (state_ == 2) {
            // Inside <|content_invoke_tool_json|>...<|end_message|>
            const size_t p_end = buf_.find(kEndMsg);
            const size_t p_eos = buf_.find(kEndSamp);
            const size_t pos = std::min(p_end, p_eos);
            if (pos != std::string::npos) {
                const std::string inner = buf_.substr(0, pos);
                const bool is_eos = (pos == p_eos);
                buf_.erase(0, pos + (is_eos ? kEndSamp.size() : kEndMsg.size()));
                ParsedToolCall tc;
                if (parse_message_block_tool_call(inner, tc, [this] { return next_call_id(); })) {
                    out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
                } else if (!inner.empty()) {
                    emit(StreamEvent::Kind::Content, inner);
                }
                state_ = 0;
                if (is_eos) {
                    ended_ = true;
                    buf_.clear();
                    return;
                }
                continue;
            }
            static constexpr size_t kMaxParserBlockBytes = 4u << 20;
            if (eof || buf_.size() > kMaxParserBlockBytes) {
                ParsedToolCall tc;
                if (parse_message_block_tool_call(buf_, tc, [this] { return next_call_id(); })) {
                    out.push_back(StreamEvent{StreamEvent::Kind::ToolCall, {}, std::move(tc)});
                } else if (!buf_.empty()) {
                    emit(StreamEvent::Kind::Content, buf_);
                }
                buf_.clear();
                state_ = 0;
                return;
            }
            return;
        }
        // state_ == 3: message header after <|message_model|> (optional tool/author name metadata)
        const size_t p_mod = buf_.find(kMsgModel);
        const size_t p_thk = buf_.find(kThink);
        const size_t p_txt = buf_.find(kText);
        const size_t p_tjs = buf_.find(kToolJson);
        const size_t p_ttx = buf_.find(kToolText);
        const size_t p_ter = buf_.find(kToolErr);
        const size_t p_end = buf_.find(kEndMsg);
        const size_t p_eos = buf_.find(kEndSamp);
        const size_t pos = std::min({p_mod, p_thk, p_txt, p_tjs, p_ttx, p_ter, p_end, p_eos});
        if (pos != std::string::npos) {
            if (pos == p_end || pos == p_eos) {
                // Header closed without content opener: flush text defensively.
                emit(StreamEvent::Kind::Content, buf_.substr(0, pos));
                if (pos == p_eos) {
                    buf_.clear();
                    ended_ = true;
                    state_ = 0;
                    return;
                }
                buf_.erase(0, pos + kEndMsg.size());
                state_ = 0;
                continue;
            }
            if (pos == p_mod) {
                buf_.erase(0, pos + kMsgModel.size());
            } else if (pos == p_thk) {
                buf_.erase(0, pos + kThink.size());
                state_ = 1;
                reasoning_started_ = true;
            } else if (pos == p_txt) {
                buf_.erase(0, pos + kText.size());
                state_ = 0;
            } else if (pos == p_tjs) {
                buf_.erase(0, pos + kToolJson.size());
                state_ = allow_tools_ ? 2 : 0;
            } else if (pos == p_ttx) {
                buf_.erase(0, pos + kToolText.size());
                state_ = 0;
            } else {
                buf_.erase(0, pos + kToolErr.size());
                state_ = 0;
            }
            continue;
        }
        static constexpr size_t kMaxParserBlockBytes = 4u << 20;
        if (eof || buf_.size() > kMaxParserBlockBytes) {
            emit(StreamEvent::Kind::Content, buf_);
            buf_.clear();
            state_ = 0;
        }
        return;
    }
}

// -----------------------------------------------------------------------------
// Grammar / Guided / Logit-Bias Builders
// -----------------------------------------------------------------------------


bool parse_message_block_tool_call(const std::string& inner, ParsedToolCall& out, std::function<std::string()> make_id) {
    const std::string trimmed = trim_copy(inner);
    if (trimmed.empty()) return false;
    moengine::Json j;
    std::string jerr;
    if (!moengine::parse_json(trimmed, j, jerr) || !j.is_object()) return false;
    const moengine::Json* nm = j.get("name");
    if (!nm || !nm->is_string() || nm->s.empty()) return false;
    const moengine::Json* args = j.get("args");
    if (!args) args = j.get("arguments");
    if (!args) args = j.get("parameters");
    out.id = make_id();
    out.name = nm->s;
    out.arguments_json = normalize_args_json(args);
    return true;
}

}  // namespace moengine::program::serve_cpp
