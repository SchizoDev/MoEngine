// src/program/server/http_internal.hpp - shared helpers across HTTP transport and route modules.
#pragma once

#include "engine_client.hpp"
#include "moengine/json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace moengine::program::serve_cpp {
namespace detail {

inline std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline std::string trim_ws(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return std::string(s.substr(a, b - a));
}

inline std::string normalize_path(std::string_view target) {
    const size_t q = target.find('?');
    std::string p(q == std::string_view::npos ? target : target.substr(0, q));
    while (p.size() > 1 && p.back() == '/') p.pop_back();
    return p;
}

inline bool is_post_only_path(std::string_view path) {
    return path == "/v1/chat/completions" || path == "/v1/completions" || path == "/v1/responses" ||
           path == "/v1/answer_now" || path == "/tokenize" || path == "/detokenize" ||
           path == "/apply-template" || path == "/v1/cache/clear" || path == "/v1/vram" ||
           path == "/v1/trace" || path == "/sleep" || path == "/wake" || path == "/load" ||
           path == "/unload" || path == "/v1/load" || path == "/v1/unload" || path == "/models/load" ||
           path == "/models/unload" || path == "/api/pricing" || path == "/api/totals-reset" ||
           path == "/api/monitor/clear";
}

inline bool is_unimplemented_openai_family(std::string_view path) {
    static const char* const kFamilies[] = {
        "/v1/assistants", "/v1/audio", "/v1/batches", "/v1/chatkit", "/v1/containers", "/v1/conversations",
        "/v1/embeddings", "/v1/evals", "/v1/files", "/v1/fine-tunes", "/v1/fine_tuning", "/v1/images",
        "/v1/moderations", "/v1/organization", "/v1/realtime", "/v1/skills", "/v1/threads", "/v1/uploads",
        "/v1/vector_stores", "/v1/videos", "/v1/webhooks",
    };
    for (const char* f : kFamilies) {
        const std::string_view fv(f);
        if (path == fv || (path.size() > fv.size() && path.compare(0, fv.size(), fv) == 0 && path[fv.size()] == '/')) {
            return true;
        }
    }
    return false;
}

inline bool is_busy_control_error(std::string_view err) {
    return err.find("is busy") != std::string_view::npos ||
           err.find("while requests are active") != std::string_view::npos ||
           err.find("while requests are running") != std::string_view::npos;
}

inline int64_t unix_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

inline moengine::Json format_openai_logprobs(const std::vector<TokenLogprob>& lps, bool is_chat) {
    if (is_chat) {
        moengine::Json content = moengine::Json::make_array();
        for (const auto& lp : lps) {
            moengine::Json bytes = moengine::Json::make_array();
            for (unsigned char b : lp.token) bytes.items.push_back(moengine::Json::make_int(b));
            moengine::Json tops = moengine::Json::make_array();
            for (const auto& t : lp.top_logprobs) {
                moengine::Json tbytes = moengine::Json::make_array();
                for (unsigned char b : t.token) tbytes.items.push_back(moengine::Json::make_int(b));
                tops.items.push_back(moengine::Json::make_object({
                    {"token", moengine::Json::make_string(t.token)},
                    {"logprob", moengine::Json::make_float(t.logprob)},
                    {"bytes", std::move(tbytes)},
                }));
            }
            content.items.push_back(moengine::Json::make_object({
                {"token", moengine::Json::make_string(lp.token)},
                {"logprob", moengine::Json::make_float(lp.logprob)},
                {"bytes", std::move(bytes)},
                {"top_logprobs", std::move(tops)},
            }));
        }
        return moengine::Json::make_object({{"content", std::move(content)}});
    }
    moengine::Json tokens = moengine::Json::make_array();
    moengine::Json token_logprobs = moengine::Json::make_array();
    moengine::Json top_lps = moengine::Json::make_array();
    for (const auto& lp : lps) {
        tokens.items.push_back(moengine::Json::make_string(lp.token));
        token_logprobs.items.push_back(moengine::Json::make_float(lp.logprob));
        moengine::Json top_map = moengine::Json::make_object();
        for (const auto& t : lp.top_logprobs) {
            top_map.members[t.token] = moengine::Json::make_float(t.logprob);
        }
        top_lps.items.push_back(std::move(top_map));
    }
    return moengine::Json::make_object({
        {"tokens", std::move(tokens)},
        {"token_logprobs", std::move(token_logprobs)},
        {"top_logprobs", std::move(top_lps)},
    });
}


}  // namespace detail
using namespace detail;
}  // namespace moengine::program::serve_cpp
