// src/program/server/dialect.hpp - Model dialects, chat template rendering, streaming reasoning/tool parsers,
// grammar/guided decoding builders, and logit_bias encoding for `moengine serve` (Issue #202 Stage 3).
#pragma once

#include "moengine/json.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace moengine::program::serve_cpp {

struct DecodedAttachment;

enum class DialectKind {
    ChatML,
    InstBracket,
    AddressedAtem,
    OpensourceXml,
    MessageBlock,
};

const char* dialect_name(DialectKind kind);

/// Auto-detects the template/tool format from `chat_template` syntax markers (model-agnostic).
DialectKind detect_dialect(const std::string& chat_template);

struct ChatPromptOptions {
    std::string reasoning_effort;   // "", "none"/"no_think", "low", "medium", "high", "xhigh", "max"
    bool has_enable_thinking = false;
    bool enable_thinking = true;
    std::string image_dir;
    const moengine::Json* tools = nullptr;                // optional OpenAI `tools` array
    const moengine::Json* tool_choice = nullptr;          // optional OpenAI `tool_choice`
    const moengine::Json* response_format = nullptr;      // optional OpenAI `response_format` object
    const moengine::Json* chat_template_kwargs = nullptr; // optional vLLM/HF `chat_template_kwargs` object
    std::vector<DecodedAttachment>* out_images = nullptr; // optional collector for decoded image attachments
};

/// Returns the single image pad token string expected by `parse_image_blocks()` for each dialect.
std::string dialect_image_pad_token(DialectKind dialect);

/// Expands each single image pad token occurrence in `prompt` to `pad_counts[k]` consecutive copies so
/// the prompt's pad runs match the encoded image embedding records.
bool expand_prompt_image_pads(DialectKind dialect, std::string& prompt, const std::vector<int>& pad_counts,
                              std::string& out_err);

/// Renders OpenAI `messages` (including `system`, `developer`, `user`, `assistant` + `tool_calls`/`reasoning_content`,
/// and `tool` results) into a model-native prompt string plus dialect stop strings.
bool render_chat_prompt(DialectKind dialect, const moengine::Json& messages_arr, const ChatPromptOptions& opts,
                        std::string& out_prompt, std::vector<std::string>& out_stops, std::string& out_err);

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // valid JSON string (default "{}")
};

struct StreamEvent {
    enum class Kind { Content, Reasoning, ToolCall };
    Kind kind = Kind::Content;
    std::string text;         // for Content / Reasoning
    ParsedToolCall tool_call; // for ToolCall
};

/// Returns true if the rendered prompt's trailing assistant turn ends inside an unclosed thinking block
/// (e.g. `<think>`, `<think:opensource>`, `[THINK]`, or `to=self<|message|>`), so `StreamParser` starts
/// in reasoning state synchronized with the actual rendered prompt.
bool prompt_ends_in_thinking(DialectKind dialect, std::string_view prompt);

/// Stateful incremental output parser extracting reasoning, content, and parallel tool calls across all 5 built-in
/// formats (`ChatML`, `InstBracket`, `AddressedAtem`, `OpensourceXml`, `MessageBlock`) with marker-prefix lookahead buffering so
/// control tags never leak into SSE deltas even when split across token boundaries.
class StreamParser {
public:
    explicit StreamParser(DialectKind dialect, bool allow_thinking = true, bool allow_tools = true,
                          std::optional<bool> start_in_reasoning = std::nullopt);

    /// Feeds the next decoded UTF-8 piece and appends any ready events to `out`.
    void feed(const std::string& piece, std::vector<StreamEvent>& out);

    /// Flushes any buffered trailing text/tool blocks at end-of-stream.
    void finish(std::vector<StreamEvent>& out);

    bool in_reasoning() const;
    bool saw_tool_calls() const { return tool_count_ > 0; }
    int64_t tool_count() const { return tool_count_; }

private:
    std::string next_call_id();

    void step_chatml(bool eof, std::vector<StreamEvent>& out);
    void step_inst_bracket(bool eof, std::vector<StreamEvent>& out);
    void step_addressed_atem(bool eof, std::vector<StreamEvent>& out);
    void step_opensource_xml(bool eof, std::vector<StreamEvent>& out);
    void step_message_block(bool eof, std::vector<StreamEvent>& out);

    DialectKind dialect_;
    bool allow_thinking_ = true;
    bool allow_tools_ = true;
    bool strip_leading_nl_ = false;
    bool ended_ = false;
    bool reasoning_started_ = false;
    std::string buf_;
    int state_ = 0;
    int64_t tool_count_ = 0;
};

/// Builds the engine `grammar=<JSON>` wire value (spaces escaped as `\u0020`) from OpenAI `response_format`, `tools`/`tool_choice`, and vLLM `guided_*`/`structured_outputs`.
/// Returns false with `out_err` on invalid or conflicting fields; sets `out_wire` empty when no grammar is needed.
bool build_grammar_wire(const moengine::Json& body, bool grammar_enabled, std::string& out_wire, std::string& out_err);

/// Builds the engine `logit_bias=<id:val,id:val>` wire value from an OpenAI `logit_bias` JSON object.
bool build_logit_bias_wire(const moengine::Json& lb_obj, std::string& out_wire, std::string& out_err);

/// Converts a list of non-empty string choices into a GBNF alternation grammar.
bool choice_to_gbnf(const std::vector<std::string>& choices, std::string& out_gbnf, std::string& out_err);

/// Converts a supported ASCII regular expression into a GBNF grammar.
bool regex_to_gbnf(const std::string& pattern, std::string& out_gbnf, std::string& out_err);

}  // namespace moengine::program::serve_cpp
