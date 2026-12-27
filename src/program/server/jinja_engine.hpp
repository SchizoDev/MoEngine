// src/program/server/jinja_engine.hpp - Exact Jinja2 (minja) and Qwen4 chat protocol prompt renderer (Issue #202 Stage 7).
#pragma once

#include "dialect.hpp"
#include "moengine/json.hpp"

#include <string>
#include <vector>

namespace moengine::program::serve_cpp {

struct TemplateContext {
    std::string chat_template;   // Raw Jinja2 source from checkpoint (chat_template.jinja / tokenizer_config.json)
    std::string chat_protocol;   // Optional protocol override (e.g., "qwen4")
    std::string bos_token;
    std::string eos_token;
};

/// Loads `chat_template`, `chat_protocol`, `bos_token`, and `eos_token` from a checkpoint directory's
/// `chat_template.jinja`, `tokenizer_config.json`, and `config.json` (read-only; best-effort).
void load_template_context_from_dir(const std::string& model_dir, TemplateContext& ctx);

/// Returns true if the Jinja2 template emits compact `<think></think>` with `enable_thinking=false` (Qwen4 protocol).
bool is_qwen4_jinja_template(const std::string& template_source);

/// Renders OpenAI `messages` using the exact Qwen4 chat protocol encoder (C++ port of `encoding_qwen4.py`).
bool render_qwen4_protocol(const moengine::Json& messages_arr, const ChatPromptOptions& opts,
                           std::string& out_prompt, std::vector<std::string>& out_stops, std::string& out_err);

/// Renders OpenAI `messages` using the checkpoint's Jinja2 template via vendored MIT `minja`, or the Qwen4 protocol
/// encoder when `ctx.chat_protocol == "qwen4"`. Returns false with `out_err` on invalid input or template error.
/// Sets `out_used = false` and returns true if no template/protocol is available (caller falls back to built-in dialect).
bool render_chat_prompt_exact(DialectKind dialect, const TemplateContext& ctx, const moengine::Json& messages_arr,
                              const ChatPromptOptions& opts, bool& out_used, std::string& out_prompt,
                              std::vector<std::string>& out_stops, std::string& out_err);

}  // namespace moengine::program::serve_cpp
