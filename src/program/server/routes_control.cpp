// src/program/server/routes_control.cpp - health, tokenizer, template, and engine lifecycle control routes.
#include "http_server.hpp"
#include "http_internal.hpp"

#include "dialect.hpp"
#include "jinja_engine.hpp"
#include "moengine/json.hpp"
#include "moengine/log.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace moengine::program::serve_cpp {

void HttpServer::handle_health(int fd, const HttpRequest& req, const std::string& cors) {
    EngineClient& eng = active_engine_ref();
    const bool ok = eng.ready() && eng.alive();
    moengine::Json body = moengine::Json::make_object({
        {"status", moengine::Json::make_string(ok ? "ok" : "unavailable")},
        {"model", moengine::Json::make_string(eng.model_name())},
        {"frontend", moengine::Json::make_string("cpp")},
        {"dialect", moengine::Json::make_string(dialect_name(eng.dialect()))},
        {"loaded", moengine::Json::make_bool(ok)},
        {"asleep", moengine::Json::make_bool(eng.asleep())},
        {"context", moengine::Json::make_int(eng.info().context)},
        {"batch_slots", moengine::Json::make_int(eng.batch_slots())},
        {"active_slots", moengine::Json::make_int(eng.active_slots())},
        {"queue_depth", moengine::Json::make_int(eng.queue_depth())},
        {"models_configured", moengine::Json::make_int(static_cast<int64_t>(router_->model_count()))},
        {"parked_models", moengine::Json::make_int(static_cast<int64_t>(router_->parked_count()))},
        {"image_hash_dedup", moengine::Json::make_string("v1")},
        {"webui", moengine::Json::make_bool(!cfg_.web_dir.empty())},
    });
    const bool head_only = (req.method == "HEAD");
    if (ok) {
        send_json(fd, 200, "OK", dump_json(body), cors, {}, head_only);
    } else {
        send_json(fd, 503, "Service Unavailable", dump_json(body), cors, "Retry-After: 2\r\n", head_only);
    }
}


void HttpServer::handle_props(int fd, const HttpRequest&, const std::string& cors) {
    EngineClient& eng = active_engine_ref();
    moengine::Json body = moengine::Json::make_object({
        {"model_alias", moengine::Json::make_string(eng.model_name())},
        {"total_slots", moengine::Json::make_int(eng.batch_slots())},
        {"default_generation_settings", moengine::Json::make_object({
            {"n_ctx", moengine::Json::make_int(eng.info().context)},
        })},
        {"moengine", moengine::Json::make_object({
            {"frontend", moengine::Json::make_string("cpp")},
            {"dialect", moengine::Json::make_string(dialect_name(eng.dialect()))},
            {"grammar", moengine::Json::make_bool(eng.grammar_supported())},
            {"responses_api", moengine::Json::make_bool(true)},
            {"control_routes", moengine::Json::make_bool(true)},
            {"multi_model_router", moengine::Json::make_bool(true)},
        })},
    });
    send_json(fd, 200, "OK", dump_json(body), cors);
}

void HttpServer::handle_slots(int fd, const HttpRequest&, const std::string& cors) {
    EngineClient& eng = active_engine_ref();
    moengine::Json arr = moengine::Json::make_array();
    for (const auto& s : eng.slot_snapshots()) {
        arr.items.push_back(moengine::Json::make_object({
            {"id", moengine::Json::make_int(s.id)},
            {"is_processing", moengine::Json::make_bool(s.active)},
            {"admitting", moengine::Json::make_bool(s.admitting)},
            {"request_id", moengine::Json::make_int(static_cast<int64_t>(s.req_id))},
            {"n_ctx", moengine::Json::make_int(eng.info().context)},
            {"max_tokens", moengine::Json::make_int(s.max_tokens)},
        }));
    }
    send_json(fd, 200, "OK", dump_json(arr), cors);
}


void HttpServer::handle_tokenize(int fd, const HttpRequest& req, const std::string& cors) {
    moengine::Json body;
    std::string jerr;
    if (!moengine::parse_json(req.body, body, jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "body must be a JSON object", cors);
        return;
    }
    const moengine::Json* content = body.get("content");
    if (!content || !content->is_string()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "content: expected a string", cors);
        return;
    }
    bool parse_special = true;
    if (const moengine::Json* ps = body.get("parse_special"); ps && ps->is_bool()) parse_special = ps->b;
    else if (const moengine::Json* as = body.get("add_special"); as && as->is_bool()) parse_special = as->b;

    std::vector<int32_t> ids;
    std::string terr;
    if (!active_engine_ref().encode_text(content->s, parse_special, ids, terr)) {
        send_error(fd, 500, "Internal Server Error", "server_error", terr, cors);
        return;
    }
    moengine::Json arr = moengine::Json::make_array();
    arr.items.reserve(ids.size());
    for (int32_t id : ids) arr.items.push_back(moengine::Json::make_int(id));
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({{"tokens", std::move(arr)}})), cors);
}

void HttpServer::handle_detokenize(int fd, const HttpRequest& req, const std::string& cors) {
    moengine::Json body;
    std::string jerr;
    if (!moengine::parse_json(req.body, body, jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "body must be a JSON object", cors);
        return;
    }
    const moengine::Json* toks = body.get("tokens");
    if (!toks || !toks->is_array()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "tokens: expected an array of integers", cors);
        return;
    }
    std::string out;
    for (const auto& t : toks->items) {
        if (!t.is_int()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "tokens: each element must be an integer", cors);
            return;
        }
        bool spec = false;
        out += active_engine_ref().decode_token(static_cast<int32_t>(t.i64()), spec);
    }
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({{"content", moengine::Json::make_string(out)}})), cors);
}

void HttpServer::handle_apply_template(int fd, const HttpRequest& req, const std::string& cors) {
    moengine::Json body;
    std::string jerr;
    if (!moengine::parse_json(req.body, body, jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "body must be a JSON object", cors);
        return;
    }
    const moengine::Json* msgs = body.get("messages");
    if (!msgs || !msgs->is_array() || msgs->items.empty()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "messages: expected a non-empty array", cors);
        return;
    }
    ChatPromptOptions popts;
    popts.image_dir = cfg_.image_dir;
    popts.tools = body.get("tools");
    popts.tool_choice = body.get("tool_choice");
    popts.response_format = body.get("response_format");
    popts.chat_template_kwargs = body.get("chat_template_kwargs");
    if (const moengine::Json* re = body.get("reasoning_effort"); re && re->is_string()) popts.reasoning_effort = re->s;
    if (const moengine::Json* et = body.get("enable_thinking"); et && et->is_bool()) {
        popts.has_enable_thinking = true;
        popts.enable_thinking = et->b;
    } else if (popts.chat_template_kwargs && popts.chat_template_kwargs->is_object()) {
        if (const moengine::Json* ket = popts.chat_template_kwargs->get("enable_thinking"); ket && ket->is_bool()) {
            popts.has_enable_thinking = true;
            popts.enable_thinking = ket->b;
        }
        if (popts.reasoning_effort.empty()) {
            if (const moengine::Json* kre = popts.chat_template_kwargs->get("reasoning_effort"); kre && kre->is_string()) {
                popts.reasoning_effort = kre->s;
            }
        }
    }
    std::string prompt;
    std::vector<std::string> stops;
    std::string perr;
    EngineClient& eng = active_engine_ref();
    bool used_exact = false;
    if (!render_chat_prompt_exact(eng.dialect(), eng.template_ctx(), *msgs, popts, used_exact, prompt, stops, perr)) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", perr, cors);
        return;
    }
    if (!used_exact && !render_chat_prompt(eng.dialect(), *msgs, popts, prompt, stops, perr)) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", perr, cors);
        return;
    }
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({{"prompt", moengine::Json::make_string(prompt)}})), cors);
}


void HttpServer::handle_cache_clear(int fd, const HttpRequest& req, const std::string& cors) {
    if (!req.body.empty()) {
        moengine::Json parsed;
        std::string jerr;
        if (!moengine::parse_json(req.body, parsed, jerr) || !parsed.is_object()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "body must be a JSON object", cors);
            return;
        }
    }
    EngineClient& eng = active_engine_ref();
    if (eng.asleep()) {
        send_error(fd, 409, "Conflict", "conflict", "the engine is asleep", cors);
        return;
    }
    std::map<std::string, std::string> kv;
    std::string err;
    const auto rc = eng.run_control_command("CACHE CLEAR", "CACHE ", kv, err);
    if (rc == EngineClient::ControlResult::EngineDown) {
        send_error(fd, 503, "Service Unavailable", "server_error", err, cors);
        return;
    }
    if (rc != EngineClient::ControlResult::Ok) {
        send_error(fd, 409, "Conflict", "conflict", err, cors);
        return;
    }
    moengine::Json out = moengine::Json::make_object({{"status", moengine::Json::make_string("ok")}});
    for (const auto& [k, v] : kv) {
        char* ep = nullptr;
        const long long iv = std::strtoll(v.c_str(), &ep, 10);
        out.members[k] = (ep && *ep == '\0' && !v.empty()) ? moengine::Json::make_int(iv) : moengine::Json::make_string(v);
    }
    push_log("cache clear", "ctrl", "info");
    send_json(fd, 200, "OK", dump_json(out), cors);
}

void HttpServer::handle_vram(int fd, const HttpRequest& req, const std::string& cors) {
    moengine::Json body = moengine::Json::make_object();
    if (!req.body.empty()) {
        std::string jerr;
        if (!moengine::parse_json(req.body, body, jerr) || !body.is_object()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "body must be a JSON object", cors);
            return;
        }
    }
    std::string cmd = "VRAM";
    int64_t req_mib = -1;
    if (const moengine::Json* rv = body.get("reserve_mib"); rv && !rv->is_null()) {
        if (!rv->is_int() || rv->i64() < 0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "reserve_mib: expected non-negative integer or null", cors);
            return;
        }
        req_mib = rv->i64();
        cmd += " " + std::to_string(req_mib);
    }
    std::map<std::string, std::string> kv;
    std::string err;
    const auto rc = active_engine_ref().run_control_command(cmd, "VRAM ", kv, err);
    if (rc == EngineClient::ControlResult::EngineDown) {
        send_error(fd, 503, "Service Unavailable", "server_error", err, cors);
        return;
    }
    if (rc != EngineClient::ControlResult::Ok) {
        send_error(fd, 409, "Conflict", "conflict", err, cors);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        vram_reserve_mib_ = req_mib;
    }
    moengine::Json out = moengine::Json::make_object({{"status", moengine::Json::make_string("ok")}});
    for (const auto& [k, v] : kv) {
        char* ep = nullptr;
        const long long iv = std::strtoll(v.c_str(), &ep, 10);
        out.members[k] = (ep && *ep == '\0' && !v.empty()) ? moengine::Json::make_int(iv) : moengine::Json::make_string(v);
    }
    send_json(fd, 200, "OK", dump_json(out), cors);
}

void HttpServer::handle_trace(int fd, const HttpRequest&, const std::string& cors) {
    std::string path, err;
    const auto rc = active_engine_ref().run_trace_command(path, err);
    if (rc == EngineClient::ControlResult::EngineDown) {
        send_error(fd, 503, "Service Unavailable", "server_error", err, cors);
        return;
    }
    if (rc == EngineClient::ControlResult::Timeout) {
        send_error(fd, 504, "Gateway Timeout", "timeout", err, cors);
        return;
    }
    if (rc != EngineClient::ControlResult::Ok) {
        send_error(fd, 409, "Conflict", "conflict", err, cors);
        return;
    }
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({{"path", moengine::Json::make_string(path)}})), cors);
}

void HttpServer::handle_sleep_wake(int fd, const HttpRequest& req, const std::string& cors, bool wake) {
    std::string target_model;
    int64_t ram_keep_mib = -1;
    if (!req.body.empty()) {
        moengine::Json body;
        std::string jerr;
        if (!moengine::parse_json(req.body, body, jerr) || !body.is_object()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "body must be a JSON object", cors);
            return;
        }
        if (const moengine::Json* mv = body.get("model"); mv && !mv->is_null()) {
            if (!mv->is_string()) {
                send_error(fd, 400, "Bad Request", "invalid_request_error", "model: expected string", cors);
                return;
            }
            target_model = mv->s;
        }
        if (!wake) {
            if (const moengine::Json* rk = body.get("ram_keep_mib"); rk && !rk->is_null()) {
                if (!rk->is_int() || rk->i64() < 0) {
                    send_error(fd, 400, "Bad Request", "invalid_request_error", "ram_keep_mib: expected non-negative integer", cors);
                    return;
                }
                ram_keep_mib = rk->i64();
            }
        }
    }
    std::map<std::string, std::string> kv;
    std::string err;
    const bool ok = wake ? router_->wake_model(target_model, kv, err)
                         : router_->sleep_model(target_model, ram_keep_mib, kv, err);
    if (!ok) {
        const bool down = err.find("not running") != std::string::npos || err.find("disconnected") != std::string::npos;
        const bool nf = err.find("not found") != std::string::npos;
        const bool busy = !nf && !down && is_busy_control_error(err);
        send_error(fd, nf ? 404 : (down ? 503 : 409), nf ? "Not Found" : (down ? "Service Unavailable" : "Conflict"),
                   nf ? "not_found_error" : (down ? "server_error" : "conflict"), err, cors,
                   busy ? "Retry-After: 2\r\n" : "");
        return;
    }
    moengine::Json out = moengine::Json::make_object({
        {"status", moengine::Json::make_string(wake ? "awake" : "asleep")},
        {"asleep", moengine::Json::make_bool(!wake)},
    });
    for (const auto& [k, v] : kv) {
        char* ep = nullptr;
        const long long iv = std::strtoll(v.c_str(), &ep, 10);
        out.members[k] = (ep && *ep == '\0' && !v.empty()) ? moengine::Json::make_int(iv) : moengine::Json::make_string(v);
    }
    push_log(std::string(wake ? "wake " : "sleep ") + (target_model.empty() ? active_engine_ref().model_name() : target_model),
             "ctrl", "info");
    send_json(fd, 200, "OK", dump_json(out), cors);
}

void HttpServer::handle_load_unload(int fd, const HttpRequest& req, const std::string& cors, bool load) {
    std::string target_model;
    if (!req.body.empty()) {
        moengine::Json body;
        std::string jerr;
        if (!moengine::parse_json(req.body, body, jerr) || !body.is_object()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "body must be a JSON object", cors);
            return;
        }
        if (const moengine::Json* mv = body.get("model"); mv && !mv->is_null()) {
            if (!mv->is_string()) {
                send_error(fd, 400, "Bad Request", "invalid_request_error", "'model' must be a string", cors);
                return;
            }
            target_model = mv->s;
        }
    }
    std::string err;
    if (load) {
        push_log("loading " + (target_model.empty() ? std::string("default model") : target_model), "ctrl", "info");
        if (!router_->load_model(target_model, err)) {
            push_log("load failed: " + err, "ctrl", "err");
            const bool nf = err.find("not found") != std::string::npos;
            const bool busy = is_busy_control_error(err);
            if (nf) {
                send_error(fd, 404, "Not Found", "not_found_error", err, cors);
            } else if (busy) {
                send_error(fd, 409, "Conflict", "conflict", err, cors, "Retry-After: 2\r\n");
            } else {
                send_error(fd, 503, "Service Unavailable", "server_error", err, cors);
            }
            return;
        }
        push_log("loaded " + active_engine_ref().model_name(), "ctrl", "info");
        send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({
            {"status", moengine::Json::make_string("loaded")},
            {"model", moengine::Json::make_string(active_engine_ref().model_name())},
        })), cors);
        return;
    }
    const std::string unl_name = target_model.empty() ? active_engine_ref().model_name() : target_model;
    if (!router_->unload_model(target_model, err)) {
        push_log("unload failed: " + err, "ctrl", "err");
        const bool nf = err.find("not found") != std::string::npos;
        const bool busy = !nf && is_busy_control_error(err);
        send_error(fd, nf ? 404 : 409, nf ? "Not Found" : "Conflict",
                   nf ? "not_found_error" : "conflict", err, cors,
                   busy ? "Retry-After: 2\r\n" : "");
        return;
    }
    push_log("unloaded " + unl_name, "ctrl", "info");
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({
        {"status", moengine::Json::make_string("unloaded")},
        {"model", moengine::Json::make_string(unl_name)},
    })), cors);
}


void HttpServer::handle_answer_now(int fd, const HttpRequest&, const std::string& cors) {
    const uint64_t epoch = answer_now_epoch_.fetch_add(1) + 1;
    moengine::Json body = moengine::Json::make_object({
        {"status", moengine::Json::make_string("ok")},
        {"signalled", moengine::Json::make_int(static_cast<int64_t>(epoch))},
    });
    send_json(fd, 200, "OK", dump_json(body), cors);
}


}  // namespace moengine::program::serve_cpp
