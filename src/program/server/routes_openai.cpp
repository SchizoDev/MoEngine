// src/program/server/routes_openai.cpp - OpenAI /v1/models, /v1/chat/completions, /v1/completions, and /v1/responses.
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
#include <limits>
#include <memory>
#include <sstream>

namespace moengine::program::serve_cpp {

void HttpServer::handle_one_model(int fd, const HttpRequest&, const std::string& cors, const std::string& model_id) {
    ModelStatusRow r;
    if (router_->resolve_variant_row(model_id, r)) {
        moengine::Json mods = moengine::Json::make_array();
        for (const auto& m : r.modifiers) mods.items.push_back(moengine::Json::make_string(m));
        moengine::Json item = moengine::Json::make_object({
            {"id", moengine::Json::make_string(model_id)},
            {"base_model", moengine::Json::make_string(r.base_model)},
            {"modifiers", std::move(mods)},
            {"lossy", r.lossy.has_value() ? moengine::Json::make_bool(*r.lossy) : moengine::Json::make_null()},
            {"effect_summary", moengine::Json::make_string(r.effect_summary)},
            {"object", moengine::Json::make_string("model")},
            {"created", moengine::Json::make_int(unix_now_s())},
            {"owned_by", moengine::Json::make_string("moengine")},
            {"status", moengine::Json::make_object({{"value", moengine::Json::make_string(r.asleep ? "asleep" : (r.loaded ? "loaded" : "unloaded"))}})},
            {"asleep", moengine::Json::make_bool(r.asleep)},
            {"loaded", moengine::Json::make_bool(r.loaded)},
            {"parked_mib", r.parked_mib > 0 ? moengine::Json::make_int(r.parked_mib) : moengine::Json::make_null()},
        });
        send_json(fd, 200, "OK", dump_json(item), cors);
        return;
    }
    send_error(fd, 404, "Not Found", "not_found_error", "model '" + model_id + "' not found", cors);
}


void HttpServer::handle_responses(int fd, const HttpRequest& req, const std::string& cors) {
    moengine::Json body;
    std::string jerr;
    if (!moengine::parse_json(req.body, body, jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "request body must be a JSON object", cors);
        return;
    }
    for (const char* banned : {"previous_response_id", "conversation", "background", "prompt"}) {
        if (const moengine::Json* bv = body.get(banned); bv && !bv->is_null()) {
            if (std::string_view(banned) == "background" && bv->is_bool() && !bv->b) continue;
            moengine::Json err_obj = moengine::Json::make_object({
                {"type", moengine::Json::make_string("invalid_request_error")},
                {"param", moengine::Json::make_string(banned)},
                {"code", moengine::Json::make_string("unsupported_parameter")},
                {"message", moengine::Json::make_string(std::string(banned) + " is not supported by this stateless server")},
            });
            send_json(fd, 400, "Bad Request", dump_json(moengine::Json::make_object({{"error", std::move(err_obj)}})), cors);
            return;
        }
    }

    // Build normalized OpenAI messages from `instructions` + `input`.
    moengine::Json msgs = moengine::Json::make_array();
    if (const moengine::Json* ins = body.get("instructions"); ins && ins->is_string() && !ins->s.empty()) {
        msgs.items.push_back(moengine::Json::make_object({
            {"role", moengine::Json::make_string("system")},
            {"content", moengine::Json::make_string(ins->s)},
        }));
    }
    const moengine::Json* inp = body.get("input");
    if (!inp || inp->is_null()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "input: required", cors);
        return;
    }
    if (inp->is_string()) {
        msgs.items.push_back(moengine::Json::make_object({
            {"role", moengine::Json::make_string("user")},
            {"content", moengine::Json::make_string(inp->s)},
        }));
    } else if (inp->is_array()) {
        for (const auto& item : inp->items) {
            if (!item.is_object()) {
                send_error(fd, 400, "Bad Request", "invalid_request_error", "input items must be objects", cors);
                return;
            }
            const moengine::Json* itype = item.get("type");
            const std::string t = (itype && itype->is_string()) ? itype->s : "message";
            if (t == "function_call_output") {
                const moengine::Json* out_v = item.get("output");
                const moengine::Json* cid = item.get("call_id");
                msgs.items.push_back(moengine::Json::make_object({
                    {"role", moengine::Json::make_string("tool")},
                    {"tool_call_id", moengine::Json::make_string((cid && cid->is_string()) ? cid->s : "")},
                    {"content", moengine::Json::make_string((out_v && out_v->is_string()) ? out_v->s : "")},
                }));
            } else if (t == "function_call") {
                const moengine::Json* nm = item.get("name");
                const moengine::Json* args = item.get("arguments");
                const moengine::Json* cid = item.get("call_id");
                moengine::Json tc = moengine::Json::make_object({
                    {"id", moengine::Json::make_string((cid && cid->is_string()) ? cid->s : "call_0")},
                    {"type", moengine::Json::make_string("function")},
                    {"function", moengine::Json::make_object({
                        {"name", moengine::Json::make_string((nm && nm->is_string()) ? nm->s : "")},
                        {"arguments", moengine::Json::make_string((args && args->is_string()) ? args->s : "{}")},
                    })},
                });
                msgs.items.push_back(moengine::Json::make_object({
                    {"role", moengine::Json::make_string("assistant")},
                    {"content", moengine::Json::make_string("")},
                    {"tool_calls", moengine::Json::make_array({std::move(tc)})},
                }));
            } else {
                const moengine::Json* role = item.get("role");
                moengine::Json m = moengine::Json::make_object({
                    {"role", moengine::Json::make_string((role && role->is_string()) ? role->s : "user")},
                    {"content", item.get("content") ? *item.get("content") : moengine::Json::make_string("")},
                });
                msgs.items.push_back(std::move(m));
            }
        }
    } else {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "input: expected a string or array", cors);
        return;
    }

    std::string req_model;
    if (const moengine::Json* mv = body.get("model"); mv && mv->is_string()) req_model = mv->s;
    ModelLease model_lease;
    std::string aerr;
    AcquireStatus acq_st = AcquireStatus::Unavailable;
    if (!router_->acquire_model(req_model, model_lease, aerr, &acq_st) || !model_lease) {
        if (acq_st == AcquireStatus::NotFound) {
            send_error(fd, 404, "Not Found", "not_found_error", aerr, cors);
        } else if (acq_st == AcquireStatus::InvalidTag) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", aerr, cors);
        } else if (acq_st == AcquireStatus::Busy) {
            send_error(fd, 409, "Conflict", "conflict", aerr, cors, "Retry-After: 2\r\n");
        } else {
            send_error(fd, 503, "Service Unavailable", "server_error", aerr, cors);
        }
        return;
    }
    EngineClient* target_eng = model_lease.engine();
    const ResolvedModifier& resolved_mod = model_lease.modifier();

    bool stream = false;
    if (const moengine::Json* sv = body.get("stream"); sv && sv->is_bool()) stream = sv->b;

    SamplingConfig samp;
    samp.max_tokens = 256;
    samp.keep_special_tokens = true;
    samp.clip = target_eng->fit_max_tokens();
    samp.steering_profile = resolved_mod.steering_profile;
    samp.steering_alpha = resolved_mod.steering_alpha;
    samp.lora_adapter = resolved_mod.lora_adapter;
    samp.lora_scale = resolved_mod.lora_scale;
    if (const moengine::Json* mot = body.get("max_output_tokens"); mot && !mot->is_null()) {
        if (!mot->is_int() || mot->i64() < 1 || mot->i64() > std::numeric_limits<int>::max()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "max_output_tokens: expected an integer >= 1", cors);
            return;
        }
        const int64_t ctx = target_eng->info().context > 0 ? target_eng->info().context : std::numeric_limits<int>::max();
        samp.max_tokens = static_cast<int>(std::min<int64_t>(mot->i64(), std::min<int64_t>(ctx, std::numeric_limits<int>::max())));
    }
    if (const moengine::Json* tv = body.get("temperature"); tv && !tv->is_null()) {
        if (!tv->is_number() || !std::isfinite(tv->as_double()) || tv->as_double() < 0.0 || tv->as_double() > 10.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "temperature: expected a finite number in [0, 10]", cors);
            return;
        }
        samp.has_temperature = true;
        samp.temperature = tv->as_double();
    }
    if (const moengine::Json* pv = body.get("top_p"); pv && !pv->is_null()) {
        if (!pv->is_number() || !std::isfinite(pv->as_double()) || pv->as_double() <= 0.0 || pv->as_double() > 1.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "top_p: expected a finite number in (0, 1]", cors);
            return;
        }
        samp.has_top_p = true;
        samp.top_p = pv->as_double();
    }
    if (const moengine::Json* kv = body.get("top_k"); kv && !kv->is_null()) {
        if (!kv->is_int() || kv->i64() < 0 || kv->i64() > std::numeric_limits<int>::max()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "top_k: expected a non-negative integer", cors);
            return;
        }
        samp.has_top_k = true;
        samp.top_k = static_cast<int>(kv->i64());
    }
    if (const moengine::Json* mpv = body.get("min_p"); mpv && !mpv->is_null()) {
        if (!mpv->is_number() || !std::isfinite(mpv->as_double()) || mpv->as_double() < 0.0 || mpv->as_double() > 1.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "min_p: expected a finite number in [0, 1]", cors);
            return;
        }
        samp.has_min_p = true;
        samp.min_p = mpv->as_double();
    }
    if (const moengine::Json* fpv = body.get("frequency_penalty"); fpv && !fpv->is_null()) {
        if (!fpv->is_number() || !std::isfinite(fpv->as_double()) || fpv->as_double() < -2.0 || fpv->as_double() > 2.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "frequency_penalty: expected a finite number in [-2, 2]", cors);
            return;
        }
        samp.has_frequency_penalty = true;
        samp.frequency_penalty = fpv->as_double();
    }
    if (const moengine::Json* ppv = body.get("presence_penalty"); ppv && !ppv->is_null()) {
        if (!ppv->is_number() || !std::isfinite(ppv->as_double()) || ppv->as_double() < -2.0 || ppv->as_double() > 2.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "presence_penalty: expected a finite number in [-2, 2]", cors);
            return;
        }
        samp.has_presence_penalty = true;
        samp.presence_penalty = ppv->as_double();
    }
    if (const moengine::Json* rpv = body.get("repetition_penalty"); rpv && !rpv->is_null()) {
        if (!rpv->is_number() || !std::isfinite(rpv->as_double()) || rpv->as_double() <= 0.0 || rpv->as_double() > 10.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "repetition_penalty: expected a finite number in (0, 10]", cors);
            return;
        }
        samp.has_repetition_penalty = true;
        samp.repetition_penalty = rpv->as_double();
    }
    if (const moengine::Json* sv = body.get("seed"); sv && !sv->is_null()) {
        if (!sv->is_int() || sv->i64() < 0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "seed: expected an integer >= 0", cors);
            return;
        }
        samp.has_seed = true;
        samp.seed = static_cast<uint64_t>(sv->i64());
    }
    if (const moengine::Json* stopv = body.get("stop"); stopv && !stopv->is_null()) {
        if (stopv->is_string()) {
            if (!stopv->s.empty()) samp.stop.push_back(stopv->s);
        } else if (stopv->is_array()) {
            for (const moengine::Json& e : stopv->items) {
                if (!e.is_string()) {
                    send_error(fd, 400, "Bad Request", "invalid_request_error",
                               "stop: expected string or array of strings", cors);
                    return;
                }
                if (!e.s.empty()) samp.stop.push_back(e.s);
            }
        } else {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "stop: expected string or array of strings", cors);
            return;
        }
    }

    ChatPromptOptions popts;
    popts.image_dir = cfg_.image_dir;
    popts.tools = body.get("tools");
    popts.tool_choice = body.get("tool_choice");
    popts.response_format = body.get("response_format");
    popts.chat_template_kwargs = body.get("chat_template_kwargs");
    std::vector<DecodedAttachment> images;
    popts.out_images = &images;
    if (const moengine::Json* r = body.get("reasoning"); r && r->is_object()) {
        if (const moengine::Json* ef = r->get("effort"); ef && ef->is_string()) popts.reasoning_effort = ef->s;
    }
    const bool allow_tools = popts.tools && popts.tools->is_array() && !popts.tools->items.empty();

    {
        std::string gerr;
        if (!build_grammar_wire(body, target_eng->grammar_supported(), samp.grammar_wire, gerr)) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", gerr, cors);
            return;
        }
    }

    std::string prompt;
    std::vector<std::string> dialect_stops;
    std::string perr;
    bool used_exact = false;
    if (!render_chat_prompt_exact(target_eng->dialect(), target_eng->template_ctx(), msgs, popts, used_exact, prompt,
                                  dialect_stops, perr)) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", perr, cors);
        return;
    }
    if (!used_exact) {
        images.clear();
        if (!render_chat_prompt(target_eng->dialect(), msgs, popts, prompt, dialect_stops, perr)) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", perr, cors);
            return;
        }
    }
    struct EmbGuard {
        std::string path;
        ~EmbGuard() {
            if (!path.empty()) {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        }
    } emb_guard;
    if (!images.empty()) {
        std::string verr;
        if (!target_eng->prepare_vision_prompt(target_eng->dialect(), images, prompt, emb_guard.path, verr)) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", verr, cors);
            return;
        }
        samp.embeddings_path = emb_guard.path;
    }
    samp.parse_special = true;
    for (auto& ds : dialect_stops) samp.stop.push_back(std::move(ds));

    const uint64_t req_num = next_req_id_.fetch_add(1);
    const uint64_t eng_req_id = target_eng->alloc_request_id();
    const std::string rid = "resp_" + std::to_string(req_num);
    const std::string msg_id = "msg_" + std::to_string(req_num);
    const int64_t created = unix_now_s();
    const std::string model = req_model.empty() ? target_eng->model_name() : req_model;
    samp.client_req_id = rid;
    samp.endpoint = "/v1/responses";

    MonitorDetail mon_detail;
    mon_detail.model = model;
    mon_detail.input = req.body.size() > 65536 ? req.body.substr(0, 65536) : req.body;
    if (popts.tools && popts.tools->is_array()) {
        for (const auto& t : popts.tools->items) {
            const moengine::Json* fn = (t.get("function") && t.get("function")->is_object()) ? t.get("function") : &t;
            if (const moengine::Json* nm = fn->get("name"); nm && nm->is_string() && !nm->s.empty()) {
                mon_detail.tools.push_back(nm->s);
            }
        }
    }

    auto cancel = std::make_shared<std::atomic<bool>>(false);
    watch_disconnect(fd, [target_eng, cancel, eng_req_id] {
        cancel->store(true);
        target_eng->cancel_request(eng_req_id);
    });
    struct WatchGuard {
        HttpServer* srv;
        int fd;
        ~WatchGuard() { srv->unwatch_disconnect(fd); }
    } wguard{this, fd};

    StreamParser parser(target_eng->dialect(), true, allow_tools,
                        prompt_ends_in_thinking(target_eng->dialect(), prompt));
    std::string out_text;
    std::string out_reasoning;
    std::vector<ParsedToolCall> out_tools;

    auto make_response_obj = [&](const std::string& status_str, const GenerateStats* st) {
        moengine::Json output = moengine::Json::make_array();
        if (!out_reasoning.empty()) {
            output.items.push_back(moengine::Json::make_object({
                {"id", moengine::Json::make_string("rs_" + std::to_string(req_num))},
                {"type", moengine::Json::make_string("reasoning")},
                {"status", moengine::Json::make_string("completed")},
                {"content", moengine::Json::make_array({moengine::Json::make_object({
                    {"type", moengine::Json::make_string("reasoning_text")},
                    {"text", moengine::Json::make_string(out_reasoning)},
                })})},
            }));
        }
        if (!out_text.empty() || out_tools.empty()) {
            output.items.push_back(moengine::Json::make_object({
                {"id", moengine::Json::make_string(msg_id)},
                {"type", moengine::Json::make_string("message")},
                {"status", moengine::Json::make_string("completed")},
                {"role", moengine::Json::make_string("assistant")},
                {"content", moengine::Json::make_array({moengine::Json::make_object({
                    {"type", moengine::Json::make_string("output_text")},
                    {"text", moengine::Json::make_string(out_text)},
                    {"annotations", moengine::Json::make_array()},
                })})},
            }));
        }
        for (const auto& tc : out_tools) {
            output.items.push_back(moengine::Json::make_object({
                {"id", moengine::Json::make_string("fc_" + tc.id)},
                {"type", moengine::Json::make_string("function_call")},
                {"status", moengine::Json::make_string("completed")},
                {"call_id", moengine::Json::make_string(tc.id)},
                {"name", moengine::Json::make_string(tc.name)},
                {"arguments", moengine::Json::make_string(tc.arguments_json)},
            }));
        }
        moengine::Json obj = moengine::Json::make_object({
            {"id", moengine::Json::make_string(rid)},
            {"object", moengine::Json::make_string("response")},
            {"created_at", moengine::Json::make_int(created)},
            {"status", moengine::Json::make_string(status_str)},
            {"model", moengine::Json::make_string(model)},
            {"output", std::move(output)},
            {"output_text", moengine::Json::make_string(out_text)},
        });
        if (st) {
            const int64_t reasoning_toks = out_reasoning.empty() ? 0 : static_cast<int64_t>((out_reasoning.size() + 3) / 4);
            obj.members["usage"] = moengine::Json::make_object({
                {"input_tokens", moengine::Json::make_int(st->prompt_tokens)},
                {"input_tokens_details", moengine::Json::make_object({
                    {"cached_tokens", moengine::Json::make_int(st->cached_tokens)},
                })},
                {"output_tokens", moengine::Json::make_int(st->completion_tokens)},
                {"output_tokens_details", moengine::Json::make_object({
                    {"reasoning_tokens", moengine::Json::make_int(reasoning_toks)},
                })},
                {"total_tokens", moengine::Json::make_int(st->prompt_tokens + st->completion_tokens)},
            });
        }
        return obj;
    };

    if (stream) {
        if (!send_sse_headers(fd, cors)) return;
        (void) send_sse_event(fd, "response.created", dump_json(moengine::Json::make_object({
            {"type", moengine::Json::make_string("response.created")},
            {"response", make_response_obj("in_progress", nullptr)},
        })));
        (void) send_sse_event(fd, "response.in_progress", dump_json(moengine::Json::make_object({
            {"type", moengine::Json::make_string("response.in_progress")},
            {"response", make_response_obj("in_progress", nullptr)},
        })));

        auto emit_resp_tool_events = [&](const ParsedToolCall& tc) -> bool {
            const std::string item_id = "fc_" + tc.id;
            moengine::Json item_added = moengine::Json::make_object({
                {"id", moengine::Json::make_string(item_id)},
                {"type", moengine::Json::make_string("function_call")},
                {"status", moengine::Json::make_string("in_progress")},
                {"call_id", moengine::Json::make_string(tc.id)},
                {"name", moengine::Json::make_string(tc.name)},
                {"arguments", moengine::Json::make_string("")},
            });
            if (!send_sse_event(fd, "response.output_item.added", dump_json(moengine::Json::make_object({
                    {"type", moengine::Json::make_string("response.output_item.added")},
                    {"item", std::move(item_added)},
                })))) return false;
            if (!send_sse_event(fd, "response.function_call_arguments.delta", dump_json(moengine::Json::make_object({
                    {"type", moengine::Json::make_string("response.function_call_arguments.delta")},
                    {"item_id", moengine::Json::make_string(item_id)},
                    {"delta", moengine::Json::make_string(tc.arguments_json)},
                })))) return false;
            if (!send_sse_event(fd, "response.function_call_arguments.done", dump_json(moengine::Json::make_object({
                    {"type", moengine::Json::make_string("response.function_call_arguments.done")},
                    {"item_id", moengine::Json::make_string(item_id)},
                    {"arguments", moengine::Json::make_string(tc.arguments_json)},
                })))) return false;
            moengine::Json item_done = moengine::Json::make_object({
                {"id", moengine::Json::make_string(item_id)},
                {"type", moengine::Json::make_string("function_call")},
                {"status", moengine::Json::make_string("completed")},
                {"call_id", moengine::Json::make_string(tc.id)},
                {"name", moengine::Json::make_string(tc.name)},
                {"arguments", moengine::Json::make_string(tc.arguments_json)},
            });
            return send_sse_event(fd, "response.output_item.done", dump_json(moengine::Json::make_object({
                {"type", moengine::Json::make_string("response.output_item.done")},
                {"item", std::move(item_done)},
            })));
        };

        GenerateStats stats;
        const auto st = target_eng->generate(
            prompt, samp, *cancel,
            [&](const std::string& piece) -> bool {
                if (cancel->load()) return false;
                std::vector<StreamEvent> evs;
                parser.feed(piece, evs);
                for (auto& ev : evs) {
                    if (ev.kind == StreamEvent::Kind::Content) {
                        out_text += ev.text;
                        if (!send_sse_event(fd, "response.output_text.delta", dump_json(moengine::Json::make_object({
                                {"type", moengine::Json::make_string("response.output_text.delta")},
                                {"item_id", moengine::Json::make_string(msg_id)},
                                {"delta", moengine::Json::make_string(ev.text)},
                            })))) {
                            cancel->store(true);
                            target_eng->cancel_request(eng_req_id);
                            return false;
                        }
                    } else if (ev.kind == StreamEvent::Kind::Reasoning) {
                        out_reasoning += ev.text;
                        if (!send_sse_event(fd, "response.reasoning_text.delta", dump_json(moengine::Json::make_object({
                                {"type", moengine::Json::make_string("response.reasoning_text.delta")},
                                {"delta", moengine::Json::make_string(ev.text)},
                            })))) {
                            cancel->store(true);
                            target_eng->cancel_request(eng_req_id);
                            return false;
                        }
                    } else if (ev.kind == StreamEvent::Kind::ToolCall) {
                        out_tools.push_back(std::move(ev.tool_call));
                        if (!emit_resp_tool_events(out_tools.back())) {
                            cancel->store(true);
                            target_eng->cancel_request(eng_req_id);
                            return false;
                        }
                    }
                }
                return true;
            },
            stats, eng_req_id);
        if (st != EngineClient::SubmitStatus::Ok || !stats.error.empty()) {
            const std::string msg = !stats.error.empty() ? stats.error
                                    : (st == EngineClient::SubmitStatus::QueueFull ? "request queue is full" : "engine unavailable");
            (void) send_sse_event(fd, "response.failed", dump_json(moengine::Json::make_object({
                {"type", moengine::Json::make_string("response.failed")},
                {"error", moengine::Json::make_object({{"message", moengine::Json::make_string(msg)}})},
            })));
            return;
        }
        if (cancel->load()) return;
        std::vector<StreamEvent> tail;
        parser.finish(tail);
        for (auto& ev : tail) {
            if (ev.kind == StreamEvent::Kind::Content) {
                out_text += ev.text;
                (void) send_sse_event(fd, "response.output_text.delta", dump_json(moengine::Json::make_object({
                    {"type", moengine::Json::make_string("response.output_text.delta")},
                    {"item_id", moengine::Json::make_string(msg_id)},
                    {"delta", moengine::Json::make_string(ev.text)},
                })));
            } else if (ev.kind == StreamEvent::Kind::Reasoning) {
                out_reasoning += ev.text;
                (void) send_sse_event(fd, "response.reasoning_text.delta", dump_json(moengine::Json::make_object({
                    {"type", moengine::Json::make_string("response.reasoning_text.delta")},
                    {"delta", moengine::Json::make_string(ev.text)},
                })));
            } else if (ev.kind == StreamEvent::Kind::ToolCall) {
                out_tools.push_back(std::move(ev.tool_call));
                (void) emit_resp_tool_events(out_tools.back());
            }
        }
        mon_detail.reasoning = out_reasoning.size() > 65536 ? out_reasoning.substr(0, 65536) : out_reasoning;
    mon_detail.output = out_text.size() > 65536 ? out_text.substr(0, 65536) : out_text;
    for (const auto& tc : out_tools) mon_detail.tool_calls.push_back(MonitorToolCall{tc.id, tc.name, tc.arguments_json});
    record_monitor(rid, "/v1/responses", stats.prompt_tokens, stats.completion_tokens, stats.finish_reason,
                   stats.cached_tokens, stats.prompt_ms, stats.decode_ms, &mon_detail);
        const std::string fin_ev = (stats.finish_reason == "length") ? "response.incomplete"
                                 : (stats.finish_reason == "error" ? "response.failed"
                                 : (stats.finish_reason == "cancelled" ? "response.cancelled" : "response.completed"));
        const std::string fin_st = (stats.finish_reason == "length") ? "incomplete"
                                 : (stats.finish_reason == "error" ? "failed"
                                 : (stats.finish_reason == "cancelled" ? "cancelled" : "completed"));
        (void) send_sse_event(fd, fin_ev, dump_json(moengine::Json::make_object({
            {"type", moengine::Json::make_string(fin_ev)},
            {"response", make_response_obj(fin_st, &stats)},
        })));
        return;
    }

    GenerateStats stats;
    const auto st = target_eng->generate(
        prompt, samp, *cancel,
        [&](const std::string& piece) -> bool {
            if (cancel->load()) return false;
            std::vector<StreamEvent> evs;
            parser.feed(piece, evs);
            for (auto& ev : evs) {
                if (ev.kind == StreamEvent::Kind::Content) out_text += ev.text;
                else if (ev.kind == StreamEvent::Kind::Reasoning) out_reasoning += ev.text;
                else if (ev.kind == StreamEvent::Kind::ToolCall) out_tools.push_back(std::move(ev.tool_call));
            }
            return true;
        },
        stats, eng_req_id);
    if (cancel->load()) return;
    if (st == EngineClient::SubmitStatus::QueueFull) {
        send_error(fd, 429, "Too Many Requests", "rate_limit_error", "request queue is full", cors);
        return;
    }
    if (st == EngineClient::SubmitStatus::EngineDown) {
        send_error(fd, 503, "Service Unavailable", "server_error", "engine is not ready", cors);
        return;
    }
    if (!stats.error.empty()) {
        send_error(fd, 500, "Internal Server Error", "server_error", stats.error, cors);
        return;
    }
    std::vector<StreamEvent> tail;
    parser.finish(tail);
    for (auto& ev : tail) {
        if (ev.kind == StreamEvent::Kind::Content) out_text += ev.text;
        else if (ev.kind == StreamEvent::Kind::Reasoning) out_reasoning += ev.text;
        else if (ev.kind == StreamEvent::Kind::ToolCall) out_tools.push_back(std::move(ev.tool_call));
    }
    mon_detail.reasoning = out_reasoning.size() > 65536 ? out_reasoning.substr(0, 65536) : out_reasoning;
    mon_detail.output = out_text.size() > 65536 ? out_text.substr(0, 65536) : out_text;
    for (const auto& tc : out_tools) mon_detail.tool_calls.push_back(MonitorToolCall{tc.id, tc.name, tc.arguments_json});
    record_monitor(rid, "/v1/responses", stats.prompt_tokens, stats.completion_tokens, stats.finish_reason,
                   stats.cached_tokens, stats.prompt_ms, stats.decode_ms, &mon_detail);
    const std::string fin_st = (stats.finish_reason == "length") ? "incomplete"
                             : (stats.finish_reason == "error" ? "failed"
                             : (stats.finish_reason == "cancelled" ? "cancelled" : "completed"));
    send_json(fd, 200, "OK", dump_json(make_response_obj(fin_st, &stats)), cors);
}


void HttpServer::handle_models(int fd, const HttpRequest& req, const std::string& cors) {
    moengine::Json data = moengine::Json::make_array();
    auto push_entry = [&](const std::string& id, const ModelStatusRow& r) {
        moengine::Json mods = moengine::Json::make_array();
        for (const auto& m : r.modifiers) mods.items.push_back(moengine::Json::make_string(m));
        data.items.push_back(moengine::Json::make_object({
            {"id", moengine::Json::make_string(id)},
            {"base_model", moengine::Json::make_string(r.base_model)},
            {"modifiers", std::move(mods)},
            {"lossy", r.lossy.has_value() ? moengine::Json::make_bool(*r.lossy) : moengine::Json::make_null()},
            {"effect_summary", moengine::Json::make_string(r.effect_summary)},
            {"object", moengine::Json::make_string("model")},
            {"created", moengine::Json::make_int(unix_now_s())},
            {"owned_by", moengine::Json::make_string("moengine")},
            {"status", moengine::Json::make_object({{"value", moengine::Json::make_string(r.asleep ? "asleep" : (r.loaded ? "loaded" : "unloaded"))}})},
            {"asleep", moengine::Json::make_bool(r.asleep)},
            {"parked_mib", r.parked_mib > 0 ? moengine::Json::make_int(r.parked_mib) : moengine::Json::make_null()},
        }));
    };
    for (const auto& r : router_->list_models()) {
        push_entry(r.id, r);
        for (const auto& al : r.aliases) {
            if (!al.empty() && al != r.id) {
                ModelStatusRow vr;
                if (router_->resolve_variant_row(al, vr)) push_entry(al, vr);
                else push_entry(al, r);
            }
        }
    }
    moengine::Json root = moengine::Json::make_object({
        {"object", moengine::Json::make_string("list")},
        {"data", std::move(data)},
    });
    send_json(fd, 200, "OK", dump_json(root), cors, {}, req.method == "HEAD");
}

void HttpServer::handle_completions(int fd, const HttpRequest& req, const std::string& cors, bool is_chat) {
    moengine::Json body;
    std::string jerr;
    if (!moengine::parse_json(req.body, body, jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error",
                   jerr.empty() ? "request body must be a JSON object" : jerr, cors);
        return;
    }

    // Validate `n` (only n == 1 supported by the native server).
    if (const moengine::Json* nv = body.get("n"); nv && !nv->is_null()) {
        if (!nv->is_int() || nv->i64() != 1) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "n: only 1 choice per request", cors);
            return;
        }
    }

    // Validate `stream` and `stream_options.include_usage`.
    bool stream = false;
    if (const moengine::Json* sv = body.get("stream"); sv && !sv->is_null()) {
        if (!sv->is_bool()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "stream: expected a boolean", cors);
            return;
        }
        stream = sv->b;
    }
    bool include_usage = false;
    if (const moengine::Json* so = body.get("stream_options"); so && !so->is_null()) {
        if (!so->is_object()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "stream_options: expected an object", cors);
            return;
        }
        if (const moengine::Json* iu = so->get("include_usage"); iu && !iu->is_null()) {
            if (!iu->is_bool()) {
                send_error(fd, 400, "Bad Request", "invalid_request_error",
                           "stream_options.include_usage: expected a boolean", cors);
                return;
            }
            include_usage = iu->b && stream;
        }
    }

    // Resolve & acquire target model lease (may drain/park outgoing model and wake/load incoming model).
    std::string req_model;
    if (const moengine::Json* mv = body.get("model"); mv && mv->is_string()) req_model = mv->s;
    ModelLease model_lease;
    std::string aerr;
    AcquireStatus acq_st = AcquireStatus::Unavailable;
    if (!router_->acquire_model(req_model, model_lease, aerr, &acq_st) || !model_lease) {
        if (acq_st == AcquireStatus::NotFound) {
            send_error(fd, 404, "Not Found", "not_found_error", aerr, cors);
        } else if (acq_st == AcquireStatus::InvalidTag) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", aerr, cors);
        } else if (acq_st == AcquireStatus::Busy) {
            send_error(fd, 409, "Conflict", "conflict", aerr, cors, "Retry-After: 2\r\n");
        } else {
            send_error(fd, 503, "Service Unavailable", "server_error", aerr, cors);
        }
        return;
    }
    EngineClient* target_eng = model_lease.engine();
    const ResolvedModifier& resolved_mod = model_lease.modifier();

    SamplingConfig samp;
    samp.max_tokens = 256;
    samp.keep_special_tokens = is_chat;
    samp.steering_profile = resolved_mod.steering_profile;
    samp.steering_alpha = resolved_mod.steering_alpha;
    samp.lora_adapter = resolved_mod.lora_adapter;
    samp.lora_scale = resolved_mod.lora_scale;
    auto valid_modifier_name = [](std::string_view s) {
        if (s.empty() || s.size() > 128) return false;
        for (unsigned char c : s) {
            if (c <= 0x20 || c >= 0x7f || c == '=') return false;
        }
        return true;
    };
    if (const moengine::Json* sp = body.get("steering_profile"); sp && !sp->is_null()) {
        if (!sp->is_string() || (!sp->s.empty() && !valid_modifier_name(sp->s))) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "steering_profile: invalid profile identifier", cors);
            return;
        }
        if (!sp->s.empty()) {
            samp.steering_profile = sp->s;
            samp.steering_alpha = 1.0;
        }
    }
    if (const moengine::Json* sa = body.get("steering_alpha"); sa && !sa->is_null()) {
        if (!sa->is_number() || !std::isfinite(sa->as_double()) || sa->as_double() < -4.0 || sa->as_double() > 4.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "steering_alpha: expected a finite number in [-4, 4]", cors);
            return;
        }
        samp.steering_alpha = sa->as_double();
    }
    if (const moengine::Json* la = body.get("lora_adapter"); la && !la->is_null()) {
        if (!la->is_string() || (!la->s.empty() && !valid_modifier_name(la->s))) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "lora_adapter: invalid adapter identifier", cors);
            return;
        }
        if (!la->s.empty()) {
            samp.lora_adapter = la->s;
            samp.lora_scale = 1.0;
        }
    }
    if (const moengine::Json* ls = body.get("lora_scale"); ls && !ls->is_null()) {
        if (!ls->is_number() || !std::isfinite(ls->as_double()) || ls->as_double() < 0.0 || ls->as_double() > 4.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "lora_scale: expected a finite number in [0, 4]", cors);
            return;
        }
        samp.lora_scale = ls->as_double();
    }
    bool has_explicit_max = false;
    auto parse_max = [&](const char* key) -> bool {
        const moengine::Json* mv = body.get(key);
        if (!mv || mv->is_null()) return true;
        if (!mv->is_int() || mv->i64() < -1 || mv->i64() == 0 || mv->i64() > std::numeric_limits<int>::max()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       std::string(key) + ": expected -1 or an integer in [1, 2147483647]", cors);
            return false;
        }
        if (mv->i64() > 0) {
            has_explicit_max = true;
            const int64_t ctx = target_eng->info().context > 0 ? target_eng->info().context : std::numeric_limits<int>::max();
            samp.max_tokens = static_cast<int>(std::min<int64_t>(mv->i64(), std::min<int64_t>(ctx, std::numeric_limits<int>::max())));
        }
        return true;
    };
    if (!parse_max("max_tokens") || !parse_max("max_completion_tokens")) return;
    samp.clip = target_eng->fit_max_tokens() || !has_explicit_max;

    if (const moengine::Json* tv = body.get("temperature"); tv && !tv->is_null()) {
        if (!tv->is_number() || !std::isfinite(tv->as_double()) || tv->as_double() < 0.0 || tv->as_double() > 10.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "temperature: expected a finite number in [0, 10]", cors);
            return;
        }
        samp.has_temperature = true;
        samp.temperature = tv->as_double();
    }
    if (const moengine::Json* pv = body.get("top_p"); pv && !pv->is_null()) {
        if (!pv->is_number() || !std::isfinite(pv->as_double()) || pv->as_double() <= 0.0 || pv->as_double() > 1.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "top_p: expected a finite number in (0, 1]", cors);
            return;
        }
        samp.has_top_p = true;
        samp.top_p = pv->as_double();
    }
    if (const moengine::Json* kv = body.get("top_k"); kv && !kv->is_null()) {
        if (!kv->is_int() || kv->i64() < 0 || kv->i64() > std::numeric_limits<int>::max()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "top_k: expected an integer in [0, 2147483647]", cors);
            return;
        }
        samp.has_top_k = true;
        samp.top_k = static_cast<int>(kv->i64());
    }
    if (const moengine::Json* mpv = body.get("min_p"); mpv && !mpv->is_null()) {
        if (!mpv->is_number() || !std::isfinite(mpv->as_double()) || mpv->as_double() < 0.0 || mpv->as_double() > 1.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "min_p: expected a finite number in [0, 1]", cors);
            return;
        }
        samp.has_min_p = true;
        samp.min_p = mpv->as_double();
    }
    if (const moengine::Json* seedv = body.get("seed"); seedv && !seedv->is_null()) {
        if (!seedv->is_int() || seedv->i64() < 0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "seed: expected an integer >= 0", cors);
            return;
        }
        samp.has_seed = true;
        samp.seed = static_cast<uint64_t>(seedv->i64());
    }
    if (const moengine::Json* fpv = body.get("frequency_penalty"); fpv && !fpv->is_null()) {
        if (!fpv->is_number() || !std::isfinite(fpv->as_double()) || fpv->as_double() < -2.0 || fpv->as_double() > 2.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "frequency_penalty: expected [-2, 2]", cors);
            return;
        }
        samp.has_frequency_penalty = true;
        samp.frequency_penalty = fpv->as_double();
    }
    if (const moengine::Json* ppv = body.get("presence_penalty"); ppv && !ppv->is_null()) {
        if (!ppv->is_number() || !std::isfinite(ppv->as_double()) || ppv->as_double() < -2.0 || ppv->as_double() > 2.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "presence_penalty: expected [-2, 2]", cors);
            return;
        }
        samp.has_presence_penalty = true;
        samp.presence_penalty = ppv->as_double();
    }
    if (const moengine::Json* rpv = body.get("repetition_penalty"); rpv && !rpv->is_null()) {
        if (!rpv->is_number() || !std::isfinite(rpv->as_double()) || rpv->as_double() <= 0.0 || rpv->as_double() > 10.0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "repetition_penalty: expected a finite number in (0, 10]", cors);
            return;
        }
        samp.has_repetition_penalty = true;
        samp.repetition_penalty = rpv->as_double();
    }
    if (const moengine::Json* pln = body.get("penalty_last_n"); pln && !pln->is_null()) {
        if (!pln->is_int() || pln->i64() < 0 || pln->i64() > 4096) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "penalty_last_n: expected integer 0..4096", cors);
            return;
        }
        samp.has_penalty_last_n = true;
        samp.penalty_last_n = static_cast<int>(pln->i64());
    }
    if (const moengine::Json* lpv = body.get("logprobs"); lpv && !lpv->is_null()) {
        if (is_chat) {
            if (!lpv->is_bool()) {
                send_error(fd, 400, "Bad Request", "invalid_request_error", "logprobs: expected a boolean", cors);
                return;
            }
            samp.has_logprobs = lpv->b;
        } else {
            if (!lpv->is_int() || lpv->i64() < 0 || lpv->i64() > 20) {
                send_error(fd, 400, "Bad Request", "invalid_request_error", "logprobs: expected integer 0..20", cors);
                return;
            }
            samp.has_logprobs = true;
            samp.top_logprobs = static_cast<int>(lpv->i64());
        }
    }
    if (const moengine::Json* tlp = body.get("top_logprobs"); tlp && !tlp->is_null()) {
        if (!tlp->is_int() || tlp->i64() < 0 || tlp->i64() > 20) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "top_logprobs: expected integer 0..20", cors);
            return;
        }
        if (!samp.has_logprobs) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "top_logprobs requires logprobs=true", cors);
            return;
        }
        samp.top_logprobs = static_cast<int>(tlp->i64());
    }
    if (const moengine::Json* lbv = body.get("logit_bias"); lbv && !lbv->is_null()) {
        std::string lberr;
        if (!build_logit_bias_wire(*lbv, samp.logit_bias_wire, lberr)) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", lberr, cors);
            return;
        }
    }
    {
        std::string gerr;
        if (!build_grammar_wire(body, target_eng->grammar_supported(), samp.grammar_wire, gerr)) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", gerr, cors);
            return;
        }
    }
    if (const moengine::Json* stopv = body.get("stop"); stopv && !stopv->is_null()) {
        if (stopv->is_string()) {
            if (!stopv->s.empty()) samp.stop.push_back(stopv->s);
        } else if (stopv->is_array()) {
            for (const moengine::Json& e : stopv->items) {
                if (!e.is_string()) {
                    send_error(fd, 400, "Bad Request", "invalid_request_error", "stop: expected string or array of strings", cors);
                    return;
                }
                if (!e.s.empty()) samp.stop.push_back(e.s);
            }
        } else {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "stop: expected string or array of strings", cors);
            return;
        }
    }

    int64_t reasoning_budget_chars = -1;
    if (const moengine::Json* rbv = body.get("reasoning_budget_tokens"); rbv && !rbv->is_null()) {
        if (!rbv->is_int() || rbv->i64() < 0 || rbv->i64() > std::numeric_limits<int64_t>::max() / 4) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "reasoning_budget_tokens: expected integer >= 0 within range", cors);
            return;
        }
        reasoning_budget_chars = rbv->i64() * 4;
    }

    struct EmbGuard {
        std::string path;
        ~EmbGuard() {
            if (!path.empty()) {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        }
    } emb_guard;

    std::string prompt;
    bool allow_tools = false;
    bool allow_thinking = true;
    if (is_chat) {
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
        std::vector<DecodedAttachment> images;
        popts.out_images = &images;
        allow_tools = popts.tools && popts.tools->is_array() && !popts.tools->items.empty() &&
                      !(popts.tool_choice && popts.tool_choice->is_string() && popts.tool_choice->s == "none");
        if (const moengine::Json* re = body.get("reasoning_effort"); re && !re->is_null()) {
            if (!re->is_string()) {
                send_error(fd, 400, "Bad Request", "invalid_request_error", "reasoning_effort: expected a string", cors);
                return;
            }
            popts.reasoning_effort = re->s;
        }
        if (const moengine::Json* et = body.get("enable_thinking"); et && et->is_bool()) {
            popts.has_enable_thinking = true;
            popts.enable_thinking = et->b;
            allow_thinking = et->b;
        } else if (popts.chat_template_kwargs && popts.chat_template_kwargs->is_object()) {
            if (const moengine::Json* ket = popts.chat_template_kwargs->get("enable_thinking"); ket && ket->is_bool()) {
                popts.has_enable_thinking = true;
                popts.enable_thinking = ket->b;
                allow_thinking = ket->b;
            }
            if (popts.reasoning_effort.empty()) {
                if (const moengine::Json* kre = popts.chat_template_kwargs->get("reasoning_effort"); kre && kre->is_string()) {
                    popts.reasoning_effort = kre->s;
                }
            }
        }
        std::vector<std::string> dialect_stops;
        std::string perr_msg;
        bool used_exact = false;
        if (!render_chat_prompt_exact(target_eng->dialect(), target_eng->template_ctx(), *msgs, popts, used_exact,
                                      prompt, dialect_stops, perr_msg)) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", perr_msg, cors);
            return;
        }
        if (!used_exact) {
            images.clear();
            if (!render_chat_prompt(target_eng->dialect(), *msgs, popts, prompt, dialect_stops, perr_msg)) {
                send_error(fd, 400, "Bad Request", "invalid_request_error", perr_msg, cors);
                return;
            }
        }
        if (!images.empty()) {
            std::string verr;
            if (!target_eng->prepare_vision_prompt(target_eng->dialect(), images, prompt, emb_guard.path, verr)) {
                send_error(fd, 400, "Bad Request", "invalid_request_error", verr, cors);
                return;
            }
            samp.embeddings_path = emb_guard.path;
        }
        samp.parse_special = true;
        for (auto& ds : dialect_stops) samp.stop.push_back(std::move(ds));
    } else {
        const moengine::Json* pr = body.get("prompt");
        if (!pr || !pr->is_string() || pr->s.empty()) {
            send_error(fd, 400, "Bad Request", "invalid_request_error", "prompt: expected a non-empty string", cors);
            return;
        }
        prompt = pr->s;
        samp.parse_special = false;
    }

    const uint64_t req_num = next_req_id_.fetch_add(1);
    const uint64_t eng_req_id = target_eng->alloc_request_id();
    const uint64_t start_answer_epoch = answer_now_epoch_.load();
    const std::string cid = (is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(req_num);
    const int64_t created = unix_now_s();
    const std::string model = req_model.empty() ? target_eng->model_name() : req_model;
    samp.client_req_id = cid;
    samp.endpoint = is_chat ? "/v1/chat/completions" : "/v1/completions";

    MonitorDetail mon_detail;
    mon_detail.model = model;
    mon_detail.input = req.body.size() > 65536 ? req.body.substr(0, 65536) : req.body;
    if (is_chat) {
        if (const moengine::Json* tv = body.get("tools"); tv && tv->is_array()) {
            for (const auto& t : tv->items) {
                const moengine::Json* fn = (t.get("function") && t.get("function")->is_object()) ? t.get("function") : &t;
                if (const moengine::Json* nm = fn->get("name"); nm && nm->is_string() && !nm->s.empty()) {
                    mon_detail.tools.push_back(nm->s);
                }
            }
        }
    }

    auto cancel = std::make_shared<std::atomic<bool>>(false);
    watch_disconnect(fd, [target_eng, cancel, eng_req_id] {
        cancel->store(true);
        target_eng->cancel_request(eng_req_id);
    });
    struct WatchGuard {
        HttpServer* srv;
        int fd;
        ~WatchGuard() { srv->unwatch_disconnect(fd); }
    } wguard{this, fd};

    StreamParser parser(target_eng->dialect(), allow_thinking, allow_tools,
                        is_chat ? std::optional<bool>(prompt_ends_in_thinking(target_eng->dialect(), prompt))
                                : std::optional<bool>(false));
    int64_t reasoning_chars_seen = 0;
    bool budget_stopped = false;

    if (stream) {
        if (!send_sse_headers(fd, cors)) return;
        if (is_chat) {
            moengine::Json role_chunk = moengine::Json::make_object({
                {"id", moengine::Json::make_string(cid)},
                {"object", moengine::Json::make_string("chat.completion.chunk")},
                {"created", moengine::Json::make_int(created)},
                {"model", moengine::Json::make_string(model)},
                {"choices", moengine::Json::make_array({moengine::Json::make_object({
                    {"index", moengine::Json::make_int(0)},
                    {"delta", moengine::Json::make_object({{"role", moengine::Json::make_string("assistant")},
                                                      {"content", moengine::Json::make_string("")}})},
                    {"finish_reason", moengine::Json::make_null()},
                })})},
            });
            if (!send_sse_data(fd, dump_json(role_chunk))) {
                cancel->store(true);
                return;
            }
        }

        int tool_stream_idx = 0;
        auto emit_sse_events = [&](const std::vector<StreamEvent>& evs) -> bool {
            for (const auto& ev : evs) {
                moengine::Json delta = moengine::Json::make_object();
                if (ev.kind == StreamEvent::Kind::Content) {
                    if (mon_detail.output.size() < 65536) mon_detail.output += ev.text;
                    delta.members["content"] = moengine::Json::make_string(ev.text);
                } else if (ev.kind == StreamEvent::Kind::Reasoning) {
                    reasoning_chars_seen += static_cast<int64_t>(ev.text.size());
                    if (mon_detail.reasoning.size() < 65536) mon_detail.reasoning += ev.text;
                    delta.members["reasoning_content"] = moengine::Json::make_string(ev.text);
                } else if (ev.kind == StreamEvent::Kind::ToolCall) {
                    if (mon_detail.tool_calls.size() < 64) {
                        mon_detail.tool_calls.push_back(MonitorToolCall{ev.tool_call.id, ev.tool_call.name, ev.tool_call.arguments_json});
                    }
                    moengine::Json tc_obj = moengine::Json::make_object({
                        {"index", moengine::Json::make_int(tool_stream_idx++)},
                        {"id", moengine::Json::make_string(ev.tool_call.id)},
                        {"type", moengine::Json::make_string("function")},
                        {"function", moengine::Json::make_object({
                            {"name", moengine::Json::make_string(ev.tool_call.name)},
                            {"arguments", moengine::Json::make_string(ev.tool_call.arguments_json)},
                        })},
                    });
                    delta.members["tool_calls"] = moengine::Json::make_array({std::move(tc_obj)});
                }
                moengine::Json chunk = moengine::Json::make_object({
                    {"id", moengine::Json::make_string(cid)},
                    {"object", moengine::Json::make_string("chat.completion.chunk")},
                    {"created", moengine::Json::make_int(created)},
                    {"model", moengine::Json::make_string(model)},
                    {"choices", moengine::Json::make_array({moengine::Json::make_object({
                        {"index", moengine::Json::make_int(0)},
                        {"delta", std::move(delta)},
                        {"finish_reason", moengine::Json::make_null()},
                    })})},
                });
                if (!send_sse_data(fd, dump_json(chunk))) {
                    cancel->store(true);
                    target_eng->cancel_request(eng_req_id);
                    return false;
                }
            }
            return true;
        };

        GenerateStats stats;
        const auto status = target_eng->generate(
            prompt, samp, *cancel,
            [&](const std::string& piece) -> bool {
                if (cancel->load()) return false;
                append_slot_tail(cid, piece);
                if (is_chat) {
                    std::vector<StreamEvent> evs;
                    parser.feed(piece, evs);
                    if (!emit_sse_events(evs)) return false;
                    if (parser.in_reasoning() &&
                        ((reasoning_budget_chars >= 0 && reasoning_chars_seen >= reasoning_budget_chars) ||
                         answer_now_epoch_.load() != start_answer_epoch)) {
                        budget_stopped = true;
                        target_eng->cancel_request(eng_req_id);
                        return false;
                    }
                    return true;
                }
                if (mon_detail.output.size() < 65536) mon_detail.output += piece;
                moengine::Json chunk = moengine::Json::make_object({
                    {"id", moengine::Json::make_string(cid)},
                    {"object", moengine::Json::make_string("text_completion")},
                    {"created", moengine::Json::make_int(created)},
                    {"model", moengine::Json::make_string(model)},
                    {"choices", moengine::Json::make_array({moengine::Json::make_object({
                        {"index", moengine::Json::make_int(0)},
                        {"text", moengine::Json::make_string(piece)},
                        {"finish_reason", moengine::Json::make_null()},
                    })})},
                });
                if (!send_sse_data(fd, dump_json(chunk))) {
                    cancel->store(true);
                    target_eng->cancel_request(eng_req_id);
                    return false;
                }
                return true;
            },
            stats, eng_req_id);

        if (status == EngineClient::SubmitStatus::QueueFull) {
            moengine::Json err_c = moengine::Json::make_object({
                {"error", moengine::Json::make_object({
                    {"type", moengine::Json::make_string("rate_limit_error")},
                    {"message", moengine::Json::make_string("request queue is full; try again shortly")},
                })},
            });
            (void) send_sse_data(fd, dump_json(err_c));
            (void) send_sse_data(fd, "[DONE]");
            return;
        }
        if (status == EngineClient::SubmitStatus::EngineDown) {
            moengine::Json err_c = moengine::Json::make_object({
                {"error", moengine::Json::make_object({
                    {"type", moengine::Json::make_string("server_error")},
                    {"message", moengine::Json::make_string("engine is not ready")},
                })},
            });
            (void) send_sse_data(fd, dump_json(err_c));
            (void) send_sse_data(fd, "[DONE]");
            return;
        }
        if (!stats.error.empty()) {
            moengine::Json err_c = moengine::Json::make_object({
                {"error", moengine::Json::make_object({
                    {"type", moengine::Json::make_string("server_error")},
                    {"message", moengine::Json::make_string(stats.error)},
                })},
            });
            (void) send_sse_data(fd, dump_json(err_c));
            (void) send_sse_data(fd, "[DONE]");
            return;
        }
        if (!cancel->load()) {
            if (is_chat) {
                std::vector<StreamEvent> tail_evs;
                parser.finish(tail_evs);
                (void) emit_sse_events(tail_evs);
            }
            std::string fin_reason =
                (is_chat && parser.saw_tool_calls() && stats.finish_reason != "length" && stats.finish_reason != "error")
                    ? "tool_calls"
                    : stats.finish_reason;
            if (budget_stopped && (fin_reason == "stop" || fin_reason == "cancelled") &&
                reasoning_budget_chars >= 0 && reasoning_chars_seen >= reasoning_budget_chars) {
                fin_reason = "length";
            }
            record_monitor(cid, is_chat ? "/v1/chat/completions" : "/v1/completions",
                           stats.prompt_tokens, stats.completion_tokens, fin_reason,
                           stats.cached_tokens, stats.prompt_ms, stats.decode_ms, &mon_detail);
            moengine::Json usage = moengine::Json::make_object({
                {"prompt_tokens", moengine::Json::make_int(stats.prompt_tokens)},
                {"prompt_tokens_details", moengine::Json::make_object({
                    {"cached_tokens", moengine::Json::make_int(stats.cached_tokens)},
                })},
                {"completion_tokens", moengine::Json::make_int(stats.completion_tokens)},
                {"total_tokens", moengine::Json::make_int(stats.prompt_tokens + stats.completion_tokens)},
            });
            moengine::Json fin;
            if (is_chat) {
                moengine::Json choice = moengine::Json::make_object({
                    {"index", moengine::Json::make_int(0)},
                    {"delta", moengine::Json::make_object()},
                    {"finish_reason", moengine::Json::make_string(fin_reason)},
                });
                if (samp.has_logprobs && !stats.logprobs.empty()) {
                    choice.members["logprobs"] = format_openai_logprobs(stats.logprobs, true);
                }
                fin = moengine::Json::make_object({
                    {"id", moengine::Json::make_string(cid)},
                    {"object", moengine::Json::make_string("chat.completion.chunk")},
                    {"created", moengine::Json::make_int(created)},
                    {"model", moengine::Json::make_string(model)},
                    {"choices", moengine::Json::make_array({std::move(choice)})},
                });
            } else {
                moengine::Json choice = moengine::Json::make_object({
                    {"index", moengine::Json::make_int(0)},
                    {"text", moengine::Json::make_string("")},
                    {"finish_reason", moengine::Json::make_string(fin_reason)},
                });
                if (samp.has_logprobs && !stats.logprobs.empty()) {
                    choice.members["logprobs"] = format_openai_logprobs(stats.logprobs, false);
                }
                fin = moengine::Json::make_object({
                    {"id", moengine::Json::make_string(cid)},
                    {"object", moengine::Json::make_string("text_completion")},
                    {"created", moengine::Json::make_int(created)},
                    {"model", moengine::Json::make_string(model)},
                    {"choices", moengine::Json::make_array({std::move(choice)})},
                });
            }
            (void) send_sse_data(fd, dump_json(fin));
            if (include_usage) {
                moengine::Json uchunk = moengine::Json::make_object({
                    {"id", moengine::Json::make_string(cid)},
                    {"object", moengine::Json::make_string(is_chat ? "chat.completion.chunk" : "text_completion")},
                    {"created", moengine::Json::make_int(created)},
                    {"model", moengine::Json::make_string(model)},
                    {"choices", moengine::Json::make_array()},
                    {"usage", std::move(usage)},
                });
                (void) send_sse_data(fd, dump_json(uchunk));
            }
            (void) send_sse_data(fd, "[DONE]");
        }
        return;
    }

    // Non-streaming path.
    std::string collected;
    std::string collected_reasoning;
    std::vector<ParsedToolCall> collected_tools;
    GenerateStats stats;
    const auto status = target_eng->generate(
        prompt, samp, *cancel,
        [&](const std::string& piece) -> bool {
            if (cancel->load()) return false;
            append_slot_tail(cid, piece);
            if (is_chat) {
                std::vector<StreamEvent> evs;
                parser.feed(piece, evs);
                for (auto& ev : evs) {
                    if (ev.kind == StreamEvent::Kind::Content) collected += ev.text;
                    else if (ev.kind == StreamEvent::Kind::Reasoning) {
                        collected_reasoning += ev.text;
                        reasoning_chars_seen += static_cast<int64_t>(ev.text.size());
                    } else if (ev.kind == StreamEvent::Kind::ToolCall) {
                        collected_tools.push_back(std::move(ev.tool_call));
                    }
                }
                if (parser.in_reasoning() &&
                    ((reasoning_budget_chars >= 0 && reasoning_chars_seen >= reasoning_budget_chars) ||
                     answer_now_epoch_.load() != start_answer_epoch)) {
                    budget_stopped = true;
                    target_eng->cancel_request(eng_req_id);
                    return false;
                }
                return true;
            }
            collected += piece;
            return true;
        },
        stats, eng_req_id);
    if (status == EngineClient::SubmitStatus::QueueFull) {
        send_error(fd, 429, "Too Many Requests", "rate_limit_error", "request queue is full; try again shortly", cors);
        return;
    }
    if (status == EngineClient::SubmitStatus::EngineDown) {
        send_error(fd, 503, "Service Unavailable", "server_error", "engine is not ready", cors);
        return;
    }
    if (!stats.error.empty()) {
        const bool ctx_err = stats.error.find("context") != std::string::npos ||
                             stats.error.find("logit_bias") != std::string::npos ||
                             stats.error.find("sampling") != std::string::npos;
        send_error(fd, ctx_err ? 400 : 500, ctx_err ? "Bad Request" : "Internal Server Error",
                   ctx_err ? "invalid_request_error" : "server_error", stats.error, cors);
        return;
    }
    if (cancel->load()) return;
    if (is_chat) {
        std::vector<StreamEvent> tail_evs;
        parser.finish(tail_evs);
        for (auto& ev : tail_evs) {
            if (ev.kind == StreamEvent::Kind::Content) collected += ev.text;
            else if (ev.kind == StreamEvent::Kind::Reasoning) collected_reasoning += ev.text;
            else if (ev.kind == StreamEvent::Kind::ToolCall) collected_tools.push_back(std::move(ev.tool_call));
        }
    }

    std::string fin_reason =
        (is_chat && !collected_tools.empty() && stats.finish_reason != "length" && stats.finish_reason != "error")
            ? "tool_calls"
            : stats.finish_reason;
    if (budget_stopped && (fin_reason == "stop" || fin_reason == "cancelled") &&
        reasoning_budget_chars >= 0 && reasoning_chars_seen >= reasoning_budget_chars) {
        fin_reason = "length";
    }
    mon_detail.reasoning = collected_reasoning.size() > 65536 ? collected_reasoning.substr(0, 65536) : collected_reasoning;
    mon_detail.output = collected.size() > 65536 ? collected.substr(0, 65536) : collected;
    for (const auto& tc : collected_tools) {
        if (mon_detail.tool_calls.size() < 64) mon_detail.tool_calls.push_back(MonitorToolCall{tc.id, tc.name, tc.arguments_json});
    }
    record_monitor(cid, is_chat ? "/v1/chat/completions" : "/v1/completions",
                   stats.prompt_tokens, stats.completion_tokens, fin_reason,
                   stats.cached_tokens, stats.prompt_ms, stats.decode_ms, &mon_detail);
    moengine::Json usage = moengine::Json::make_object({
        {"prompt_tokens", moengine::Json::make_int(stats.prompt_tokens)},
        {"prompt_tokens_details", moengine::Json::make_object({
            {"cached_tokens", moengine::Json::make_int(stats.cached_tokens)},
        })},
        {"completion_tokens", moengine::Json::make_int(stats.completion_tokens)},
        {"total_tokens", moengine::Json::make_int(stats.prompt_tokens + stats.completion_tokens)},
    });
    moengine::Json resp;
    if (is_chat) {
        moengine::Json msg = moengine::Json::make_object({
            {"role", moengine::Json::make_string("assistant")},
            {"content", (!collected_tools.empty() && collected.empty()) ? moengine::Json::make_null()
                                                                        : moengine::Json::make_string(collected)},
        });
        if (!collected_reasoning.empty()) {
            msg.members["reasoning_content"] = moengine::Json::make_string(collected_reasoning);
        }
        if (!collected_tools.empty()) {
            moengine::Json tc_arr = moengine::Json::make_array();
            for (const auto& tc : collected_tools) {
                tc_arr.items.push_back(moengine::Json::make_object({
                    {"id", moengine::Json::make_string(tc.id)},
                    {"type", moengine::Json::make_string("function")},
                    {"function", moengine::Json::make_object({
                        {"name", moengine::Json::make_string(tc.name)},
                        {"arguments", moengine::Json::make_string(tc.arguments_json)},
                    })},
                }));
            }
            msg.members["tool_calls"] = std::move(tc_arr);
        }
        moengine::Json choice = moengine::Json::make_object({
            {"index", moengine::Json::make_int(0)},
            {"message", std::move(msg)},
            {"finish_reason", moengine::Json::make_string(fin_reason)},
        });
        if (samp.has_logprobs && !stats.logprobs.empty()) {
            choice.members["logprobs"] = format_openai_logprobs(stats.logprobs, true);
        }
        resp = moengine::Json::make_object({
            {"id", moengine::Json::make_string(cid)},
            {"object", moengine::Json::make_string("chat.completion")},
            {"created", moengine::Json::make_int(created)},
            {"model", moengine::Json::make_string(model)},
            {"choices", moengine::Json::make_array({std::move(choice)})},
            {"usage", std::move(usage)},
        });
    } else {
        moengine::Json choice = moengine::Json::make_object({
            {"index", moengine::Json::make_int(0)},
            {"text", moengine::Json::make_string(collected)},
            {"finish_reason", moengine::Json::make_string(fin_reason)},
        });
        if (samp.has_logprobs && !stats.logprobs.empty()) {
            choice.members["logprobs"] = format_openai_logprobs(stats.logprobs, false);
        }
        resp = moengine::Json::make_object({
            {"id", moengine::Json::make_string(cid)},
            {"object", moengine::Json::make_string("text_completion")},
            {"created", moengine::Json::make_int(created)},
            {"model", moengine::Json::make_string(model)},
            {"choices", moengine::Json::make_array({std::move(choice)})},
            {"usage", std::move(usage)},
        });
    }
    send_json(fd, 200, "OK", dump_json(resp), cors);
}


}  // namespace moengine::program::serve_cpp
