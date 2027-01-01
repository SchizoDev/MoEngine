// src/program/server/engine_client.cpp - single-owner async engine supervisor with Stage 2 batch slot multiplexing.
#include "engine_client.hpp"
#include "moengine/program/info_encoding.hpp"

#include "moengine/json.hpp"
#include "moengine/log.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/platform/system.hpp"
#include "moengine/program/admission_policy.hpp"
#include "moengine/program/pretok_cased.hpp"
#include "moengine/program/qwen_forms.hpp"
#include "moengine/safetensors/virtual_pack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace moengine::program::serve_cpp {

namespace {

constexpr double kRateWindowS = 2.0;
constexpr double kRateMinSpanS = 0.25;
constexpr size_t kRateMaxSamples = 1024;
constexpr double kPrefillLatchTtlS = 2.0;
constexpr double kDecodeLatchTtlS = 1.5;
constexpr double kBestMaxReadTokS = 200000.0;

double mono_now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

double round1(double v) {
    return (std::isfinite(v) && v > 0.0) ? (std::round(v * 10.0) / 10.0) : 0.0;
}

bool is_eos_id(const std::vector<int32_t>& eos_ids, int32_t id) {
    return std::find(eos_ids.begin(), eos_ids.end(), id) != eos_ids.end();
}

std::string build_sampling_keys(const SamplingConfig& s) {
    std::string out;
    char buf[64];
    if (s.has_temperature) {
        std::snprintf(buf, sizeof(buf), " temperature=%.6g", s.temperature);
        out += buf;
    }
    if (s.has_top_p) {
        std::snprintf(buf, sizeof(buf), " top_p=%.6g", s.top_p);
        out += buf;
    }
    if (s.has_top_k && s.top_k > 0) {
        out += " top_k=" + std::to_string(s.top_k);
    }
    if (s.has_min_p && s.min_p > 0.0) {
        std::snprintf(buf, sizeof(buf), " min_p=%.6g", s.min_p);
        out += buf;
    }
    if (s.has_frequency_penalty && s.frequency_penalty != 0.0) {
        std::snprintf(buf, sizeof(buf), " penalty_freq=%.6g", s.frequency_penalty);
        out += buf;
    }
    if (s.has_presence_penalty && s.presence_penalty != 0.0) {
        std::snprintf(buf, sizeof(buf), " penalty_present=%.6g", s.presence_penalty);
        out += buf;
    }
    if (s.has_repetition_penalty && s.repetition_penalty != 1.0) {
        std::snprintf(buf, sizeof(buf), " penalty_repeat=%.6g", s.repetition_penalty);
        out += buf;
    }
    if (s.has_penalty_last_n && s.penalty_last_n > 0) {
        out += " penalty_last_n=" + std::to_string(s.penalty_last_n);
    }
    if (s.has_seed) {
        out += " seed=" + std::to_string(s.seed);
    }
    if (s.has_logprobs) {
        out += " logprobs=" + std::to_string(std::clamp(s.top_logprobs, 0, 20));
    }
    if (!s.logit_bias_wire.empty()) {
        out += " logit_bias=" + s.logit_bias_wire;
    }
    if (!s.grammar_wire.empty()) {
        out += " grammar=" + s.grammar_wire;
    }
    auto safe_mod_tok = [](std::string_view sv) {
        if (sv.empty() || sv.size() > 128) return false;
        for (unsigned char c : sv) {
            if (c <= 0x20 || c >= 0x7f || c == '=') return false;
        }
        return true;
    };
    if (safe_mod_tok(s.steering_profile) && std::isfinite(s.steering_alpha)) {
        const long long milli = static_cast<long long>(std::llround(s.steering_alpha * 1000.0));
        if (milli != 0) {
            out += " steer=" + s.steering_profile + " alpha=" + std::to_string(milli);
        }
    }
    if (safe_mod_tok(s.lora_adapter) && std::isfinite(s.lora_scale)) {
        const long long milli = static_cast<long long>(std::llround(s.lora_scale * 1000.0));
        out += " lora=" + s.lora_adapter + " lscale=" + std::to_string(milli);
    }
    if (s.clip) {
        out += " clip=1";
    }
    if (!s.parse_special) {
        out += " sp=0";
    }
    return out;
}

std::string base_model_label(const std::string& path) {
    if (path.empty()) return "moengine";
    size_t end = path.size();
    while (end > 1 && (path[end - 1] == '/' || path[end - 1] == '\\')) --end;
    const size_t slash = path.find_last_of("/\\", end - 1);
    return (slash == std::string::npos) ? path.substr(0, end) : path.substr(slash + 1, end - slash - 1);
}

/// Extracts the longest prefix of `buf` that consists of valid complete UTF-8 sequences (replacing lone invalid bytes
/// with U+FFFD when `flush_all` is true, or holding up to 3 trailing incomplete-sequence bytes while streaming).
std::string take_valid_utf8(std::string& buf, bool flush_all) {
    std::string out;
    size_t i = 0;
    while (i < buf.size()) {
        const unsigned char c = static_cast<unsigned char>(buf[i]);
        if (c < 0x80u) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        size_t need = 0;
        if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        if (i + need > buf.size()) {
            if (!flush_all) break;
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(buf[i + k]) & 0xC0u) != 0x80u) {
                ok = false;
                break;
            }
        }
        if (ok) {
            out.append(buf, i, need);
            i += need;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    buf.erase(0, i);
    return out;
}

void pretok_addressed_atem(const char* text, size_t size, std::vector<size_t>& ends) {
    moengine::program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

void pretok_inst_bracket(const char* text, size_t size, std::vector<size_t>& ends) {
    moengine::program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

std::string find_vision_dir_arg(const std::vector<std::string>& args) {
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--vision-dir" && i + 1 < args.size()) return args[i + 1];
        if (args[i].rfind("--vision-dir=", 0) == 0) return args[i].substr(13);
    }
    return {};
}

}  // namespace

EngineClient::~EngineClient() {
    stop();
}

void EngineClient::load_tokenizer_if_dir(const std::string& model_path) {
    tokenizer_ = moengine::program::Tokenizer{};
    inst_template_ = false;
    dialect_ = DialectKind::ChatML;
    std::error_code ec;
    if (model_path.empty() || !std::filesystem::is_directory(model_path, ec)) return;

    int64_t vocab_size = 0;
    {
        std::ifstream cf(model_path + "/config.json");
        if (cf) {
            std::ostringstream ss;
            ss << cf.rdbuf();
            moengine::Json cfg;
            std::string jerr;
            if (moengine::parse_json(ss.str(), cfg, jerr) && cfg.is_object()) {
                if (const moengine::Json* v = cfg.get("vocab_size"); v && v->is_int() && v->i64() > 0) {
                    vocab_size = v->i64();
                } else if (const moengine::Json* tc = cfg.get("text_config"); tc && tc->is_object()) {
                    if (const moengine::Json* tv = tc->get("vocab_size"); tv && tv->is_int() && tv->i64() > 0) {
                        vocab_size = tv->i64();
                    }
                }
            }
        }
    }

    template_ctx_ = {};
    load_template_context_from_dir(model_path, template_ctx_);
    if (!template_ctx_.chat_template.empty()) {
        dialect_ = detect_dialect(template_ctx_.chat_template);
        inst_template_ = (dialect_ == DialectKind::InstBracket);
    }

    moengine::safetensors::TokenizerSections ts;
    moengine::safetensors::TokenizerSpec spec;
    spec.vocab_size = vocab_size;
    spec.pre = "qwen35";
    spec.byte_fallback = false;
    std::string terr;
    if (!ts.load(model_path, spec, terr)) {
        spec.byte_fallback = true;
        if (!ts.load(model_path, spec, terr)) {
            moengine::log::warn("moengine serve", "tokenizer load skipped for %s (%s); using byte decode fallback",
                                model_path.c_str(), terr.c_str());
            return;
        }
    }
    const bool has_tekken = std::filesystem::is_regular_file(model_path + "/tekken.json", ec);
    const bool want_ignore_merges = has_tekken || dialect_ == DialectKind::AddressedAtem ||
                                    dialect_ == DialectKind::InstBracket || dialect_ == DialectKind::MessageBlock ||
                                    template_ctx_.chat_protocol == "qwen4";

    moengine::program::Tokenizer tok;
    tok.set_sentencepiece(spec.byte_fallback);
    tok.set_ignore_merges(want_ignore_merges);
    if (!tok.load(ts.vocab_json, ts.merges_txt, ts.token_type_json, terr)) {
        moengine::log::warn("moengine serve", "tokenizer table parse failed for %s (%s); using byte decode fallback",
                            model_path.c_str(), terr.c_str());
        return;
    }
    if (template_ctx_.chat_template.empty() && !ts.chat_template.empty()) {
        template_ctx_.chat_template = ts.chat_template;
        if (template_ctx_.chat_protocol.empty() && is_qwen4_jinja_template(template_ctx_.chat_template)) {
            template_ctx_.chat_protocol = "qwen4";
        }
    }
    if (!template_ctx_.chat_template.empty()) {
        dialect_ = detect_dialect(template_ctx_.chat_template);
    } else if (template_ctx_.chat_protocol == "qwen4") {
        dialect_ = DialectKind::ChatML;
    } else {
        // Fallback for checkpoints without a Jinja template (e.g. tekken.json): detect dialect from special tokens.
        bool has_inst = false, has_think_br = false, has_im_start = false;
        bool has_start = false, has_msg = false, has_os_think = false;
        bool has_msg_user = false, has_content_text = false, has_end_msg = false;
        const size_t vsz = tok.vocab_size();
        for (size_t id = 0; id < vsz; ++id) {
            if (!tok.is_special(static_cast<int32_t>(id))) continue;
            const std::string& tb = tok.token_bytes(static_cast<int32_t>(id));
            if (tb == "[INST]") has_inst = true;
            else if (tb == "[THINK]") has_think_br = true;
            else if (tb == "<|im_start|>") has_im_start = true;
            else if (tb == "<|start|>") has_start = true;
            else if (tb == "<|message|>") has_msg = true;
            else if (tb == "<think:opensource>") has_os_think = true;
            else if (tb == "<|message_user|>") has_msg_user = true;
            else if (tb == "<|content_text|>") has_content_text = true;
            else if (tb == "<|end_message|>") has_end_msg = true;
        }
        if (has_os_think) dialect_ = DialectKind::OpensourceXml;
        else if (has_msg_user && has_content_text && has_end_msg) dialect_ = DialectKind::MessageBlock;
        else if (has_start && has_msg) dialect_ = DialectKind::AddressedAtem;
        else if (has_inst && has_think_br && !has_im_start) dialect_ = DialectKind::InstBracket;
        else dialect_ = DialectKind::ChatML;
    }
    if (dialect_ == DialectKind::AddressedAtem || dialect_ == DialectKind::MessageBlock) {
        tok.set_pretokenize(pretok_addressed_atem);
    } else if (dialect_ == DialectKind::InstBracket) {
        tok.set_pretokenize(pretok_inst_bracket);
    } else {
        tok.set_pretokenize(moengine::program::tokenizer::pretok_qwen35);
    }
    inst_template_ = (dialect_ == DialectKind::InstBracket);
    tokenizer_ = std::move(tok);
}

bool EngineClient::start(const EngineStartOptions& opts, std::string& err, int startup_timeout_ms) {
    stop();
    moengine::platform::ignore_broken_pipe();
    last_start_opts_ = opts;
    last_startup_timeout_ms_ = startup_timeout_ms;
    unloaded_by_control_.store(false);
    stopping_.store(false);
    alive_.store(false);
    ready_.store(false);
    asleep_.store(false);
    cuda_checkpointed_.store(false);
    startup_error_.clear();
    info_ = {};
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        queue_.clear();
        bwait_queue_.clear();
        active_.reset();
        admitting_.reset();
        admitting_slot_ = -1;
        slots_.clear();
        slot_affinity_.clear();
        slot_use_clock_ = 0;
        slot_ends_ = 0;
        max_queued_ = std::max(1, opts.max_queued);
    }
    model_name_ = !opts.served_model_name.empty() ? opts.served_model_name : base_model_label(opts.model_path);
    std::string tok_dir = opts.model_path;
    {
        std::error_code ec;
        if (tok_dir.empty() || !std::filesystem::is_directory(tok_dir, ec)) {
            const std::string vdir = find_vision_dir_arg(opts.extra_engine_args);
            if (!vdir.empty() && std::filesystem::is_directory(vdir, ec)) {
                tok_dir = vdir;
            }
        }
    }
    load_tokenizer_if_dir(tok_dir);

    std::vector<std::string> argv;
    if (!opts.override_argv.empty()) {
        argv = opts.override_argv;
    } else {
        if (opts.engine_bin.empty() || opts.model_path.empty()) {
            err = "moengine serve: engine binary and --model path are required";
            return false;
        }
        argv.push_back(opts.engine_bin);
        argv.push_back("--serve");
        argv.push_back("--model");
        argv.push_back(opts.model_path);
        bool has_grammar_flag = false;
        for (const std::string& a : opts.extra_engine_args) {
            if (a == "--grammar") has_grammar_flag = true;
            argv.push_back(a);
        }
        if (!has_grammar_flag) {
            argv.push_back("--grammar");
            argv.push_back("on");
        }
    }

    const std::string log_path = opts.stderr_log_path.empty() ? "/dev/null" : opts.stderr_log_path;
    if (!moengine::platform::spawn_piped(argv, log_path, proc_, err)) {
        return false;
    }
    alive_.store(true);
    reader_thread_ = std::thread(&EngineClient::reader_loop, this);

    {
        std::unique_lock<std::mutex> lk(state_mu_);
        const bool ok = state_cv_.wait_for(
            lk, std::chrono::milliseconds(startup_timeout_ms),
            [&] { return ready_.load() || !alive_.load() || !startup_error_.empty(); });
        if (!ok) {
            err = "engine timed out waiting for READY";
            stop();
            return false;
        }
        if (!ready_.load()) {
            err = startup_error_.empty() ? "engine exited before READY" : startup_error_;
            stop();
            return false;
        }
    }

    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        if (info_.batch_slots > 1) {
            slots_.assign(static_cast<size_t>(info_.batch_slots), nullptr);
            slot_affinity_.assign(static_cast<size_t>(info_.batch_slots), SlotAffinity{});
        }
    }
    dispatch_thread_ = std::thread(&EngineClient::dispatch_loop, this);
    return true;
}

void EngineClient::stop() {
    if (stopping_.exchange(true)) {
        std::lock_guard<std::mutex> jlk(join_mu_);
        if (dispatch_thread_.joinable()) dispatch_thread_.join();
        if (reader_thread_.joinable()) reader_thread_.join();
        return;
    }
    sched_cv_.notify_all();
    bool killed_locked = false;
    {
        std::lock_guard<std::mutex> llk(lifecycle_mu_);
        if (cuda_checkpointed_.exchange(false) && proc_.child.id > 0) {
            std::string rerr;
            if (!moengine::platform::cuda_checkpoint_resume(proc_.child.id, rerr)) {
                // VRAM may be held by another active model; kill locked child immediately so stop() does not hang.
                moengine::platform::child_kill(proc_.child);
                killed_locked = true;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(write_mu_);
        if (proc_.in_fd >= 0) {
            if (alive_.load() && !killed_locked) {
                (void) write_line_locked("QUIT\n");
            }
            moengine::platform::close_fd(proc_.in_fd);
            proc_.in_fd = -1;
        }
    }
    {
        std::lock_guard<std::mutex> jlk(join_mu_);
        if (dispatch_thread_.joinable()) dispatch_thread_.join();
        if (proc_.child.id >= 0) {
            if (moengine::platform::child_wait(proc_.child, 3000) < 0) {
                moengine::platform::child_terminate(proc_.child);
                (void) moengine::platform::child_wait(proc_.child, 2000);
            }
            moengine::platform::child_close(proc_.child);
        }
        if (reader_thread_.joinable()) reader_thread_.join();
        if (proc_.out_fd >= 0) {
            moengine::platform::close_fd(proc_.out_fd);
            proc_.out_fd = -1;
        }
    }
    alive_.store(false);
    ready_.store(false);
    asleep_.store(false);
    cuda_checkpointed_.store(false);
    {
        std::lock_guard<std::mutex> ilk(info_mu_);
        live_pp_tok_s_ = 0.0;
        prefill_latch_ = 0.0;
        prefill_latch_at_ = 0.0;
        decode_latch_ = 0.0;
        decode_latch_at_ = 0.0;
    }
    {
        std::lock_guard<std::mutex> vlk(vision_cache_mu_);
        vision_cache_.clear();
        vision_cache_bytes_ = 0;
    }
}

EngineClient::ControlResult EngineClient::sleep_process(int64_t ram_keep_mib,
                                                        std::map<std::string, std::string>& out_kv,
                                                        std::string& out_err) {
    std::lock_guard<std::mutex> llk(lifecycle_mu_);
    std::string cmd = "SLEEP";
    if (ram_keep_mib >= 0) cmd += " " + std::to_string(ram_keep_mib);
    const auto rc = run_control_command(cmd, "VRAM ", out_kv, out_err, 120000);
    if (rc != ControlResult::Ok) return rc;

    // On real engine processes (not mock-engine unit tests), suspend GPU memory via CUDA driver checkpointing
    // so 100% of VRAM is released to host RAM for the incoming model.
    if (last_start_opts_.override_argv.empty() && proc_.child.id > 0) {
        std::string cerr;
        if (!moengine::platform::cuda_checkpoint_suspend(proc_.child.id, cerr)) {
            std::map<std::string, std::string> wkv;
            std::string werr;
            asleep_.store(false);
            (void) run_control_command("WAKE", "VRAM ", wkv, werr, 60000);
            out_err = cerr;
            return ControlResult::Refused;
        }
        cuda_checkpointed_.store(true);
    }
    asleep_.store(true);
    return ControlResult::Ok;
}

EngineClient::ControlResult EngineClient::wake_process(std::map<std::string, std::string>& out_kv,
                                                       std::string& out_err) {
    std::lock_guard<std::mutex> llk(lifecycle_mu_);
    if (cuda_checkpointed_.load() && proc_.child.id > 0) {
        std::string cerr;
        if (!moengine::platform::cuda_checkpoint_resume(proc_.child.id, cerr)) {
            // Preserve cuda_checkpointed_ and asleep_ as true so stop() kills the still-locked child
            // immediately instead of stalling 3s waiting on QUIT (#316).
            out_err = cerr;
            return ControlResult::EngineDown;
        }
        cuda_checkpointed_.store(false);
    }
    const auto rc = run_control_command("WAKE", "VRAM ", out_kv, out_err, 120000);
    if (rc == ControlResult::Ok) {
        asleep_.store(false);
    }
    return rc;
}

EngineClient::ControlResult EngineClient::switch_transform(const std::string& payload_json,
                                                           std::map<std::string, std::string>& out_kv,
                                                           std::string& out_err, int timeout_ms) {
    std::lock_guard<std::mutex> llk(lifecycle_mu_);
    const std::string cmd = "SWITCH_TRANSFORM " + payload_json;
    const auto rc = run_control_command(cmd, "SWITCH_TRANSFORM ", out_kv, out_err, timeout_ms);
    if (rc == ControlResult::Ok) {
        std::lock_guard<std::mutex> ilk(info_mu_);
        if (auto it = out_kv.find("lossy"); it != out_kv.end()) {
            info_.lossy = (it->second == "1" || it->second == "true");
        }
        if (auto it = out_kv.find("effect_summary"); it != out_kv.end()) {
            info_.effect_summary = moengine::program::info_decode(it->second);
        } else {
            info_.effect_summary.clear();
        }
        if (auto it = out_kv.find("expert_slots"); it != out_kv.end()) {
            const int64_t v = std::strtoll(it->second.c_str(), nullptr, 10);
            if (v >= 0) info_.expert_slots = v;
        }
        if (auto it = out_kv.find("gpu_weight_mib"); it != out_kv.end()) {
            const int64_t v = std::strtoll(it->second.c_str(), nullptr, 10);
            if (v >= 0) info_.gpu_weight_bytes = v << 20;
        }
    }
    return rc;
}

EngineInfo EngineClient::info_snapshot() const {
    std::lock_guard<std::mutex> lk(info_mu_);
    return info_;
}

std::vector<EngineClient::SlotSnapshot> EngineClient::slot_snapshots() const {
    std::lock_guard<std::mutex> lk(sched_mu_);
    const double now_s = mono_now_s();
    auto sliding_rate = [now_s](const PendingRequest& r) -> double {
        if (!r.has_first_token || r.live_generated <= 0) return 0.0;
        if (!r.rate_samples.empty()) {
            const auto& newest = r.rate_samples.back();
            for (const auto& sample : r.rate_samples) {
                if (now_s - sample.first <= kRateWindowS) {
                    const double span = newest.first - sample.first;
                    if (span >= kRateMinSpanS) {
                        return std::max(0.0, static_cast<double>(newest.second - sample.second) / span);
                    }
                    break;
                }
            }
        }
        const double first_s = std::chrono::duration<double>(r.first_token_at.time_since_epoch()).count();
        return static_cast<double>(r.live_generated) / std::max(kRateMinSpanS, now_s - first_s);
    };
    auto fill = [&](SlotSnapshot& s, const std::shared_ptr<PendingRequest>& r) {
        if (!r) return;
        s.req_id = r->id;
        s.max_tokens = r->sampling.max_tokens;
        s.client_req_id = r->sampling.client_req_id;
        s.endpoint = r->sampling.endpoint;
        std::lock_guard<std::mutex> rlk(r->mu);
        s.prompt_tokens = r->stats.prompt_tokens > 0 ? r->stats.prompt_tokens : r->prefill_total;
        s.reused = r->stats.cached_tokens;
        s.generated = r->live_generated;
        s.ctx_used = s.prompt_tokens + s.generated;
        s.prefill_done = r->prefill_done;
        s.prefill_total = r->prefill_total > 0 ? r->prefill_total : s.prompt_tokens;
        if (s.prefill_total > 0 && s.prefill_done > 0) {
            s.progress = std::clamp(static_cast<double>(s.prefill_done) / static_cast<double>(s.prefill_total),
                                    0.0, 1.0);
        }
        if (!s.admitting && r->has_first_token) {
            s.tok_s = round1(sliding_rate(*r));
        }
        s.hit = r->live_hit;
        s.draft_len = r->live_draft_len;
        s.drafts_accepted = r->live_drafts_accepted;
        s.drafts_offered = r->live_drafts_offered;
        s.tail = r->live_tail;
    };
    std::vector<SlotSnapshot> out;
    if (info_.batch_slots <= 1) {
        SlotSnapshot s;
        s.id = 0;
        s.active = static_cast<bool>(active_);
        s.admitting = active_ && !active_->has_first_token;
        fill(s, active_);
        out.push_back(std::move(s));
        return out;
    }
    out.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        SlotSnapshot s;
        s.id = static_cast<int>(i);
        s.active = static_cast<bool>(slots_[i]);
        s.admitting = (admitting_slot_ == static_cast<int>(i));
        fill(s, slots_[i]);
        out.push_back(std::move(s));
    }
    return out;
}

double EngineClient::live_decode_tok_s() const {
    double sum = 0.0;
    for (const auto& s : slot_snapshots()) {
        if (s.active && !s.admitting && s.tok_s > 0.0) {
            sum += s.tok_s;
        }
    }
    return round1(sum);
}

double EngineClient::live_prefill_tok_s() const {
    bool reading = false;
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        if (info_.batch_slots <= 1) {
            if (active_) {
                std::lock_guard<std::mutex> rlk(active_->mu);
                reading = !active_->has_first_token;
            }
        } else {
            reading = static_cast<bool>(admitting_);
        }
    }
    const double now_s = mono_now_s();
    std::lock_guard<std::mutex> ilk(info_mu_);
    double latch = 0.0;
    if (prefill_latch_ > 0.0 && (now_s - prefill_latch_at_) <= kPrefillLatchTtlS) {
        latch = prefill_latch_;
    } else {
        prefill_latch_ = 0.0;
        prefill_latch_at_ = 0.0;
    }
    const double live_val = (reading && live_pp_tok_s_ > 0.0) ? live_pp_tok_s_ : 0.0;
    return round1(std::max(live_val, latch));
}

double EngineClient::consume_decode_latch_tok_s() {
    const double now_s = mono_now_s();
    std::lock_guard<std::mutex> ilk(info_mu_);
    double val = 0.0;
    if (decode_latch_ > 0.0 && (now_s - decode_latch_at_) <= kDecodeLatchTtlS) {
        val = decode_latch_;
    }
    decode_latch_ = 0.0;
    decode_latch_at_ = 0.0;
    return round1(val);
}

void EngineClient::clear_decode_latch() {
    std::lock_guard<std::mutex> ilk(info_mu_);
    decode_latch_ = 0.0;
    decode_latch_at_ = 0.0;
}

std::vector<EngineClient::QueueSnapshot> EngineClient::queue_snapshots() const {
    std::lock_guard<std::mutex> lk(sched_mu_);
    const auto now = std::chrono::steady_clock::now();
    std::vector<QueueSnapshot> out;
    out.reserve(bwait_queue_.size() + queue_.size());
    auto push_req = [&](const std::shared_ptr<PendingRequest>& r) {
        if (!r) return;
        QueueSnapshot q;
        q.id = !r->sampling.client_req_id.empty() ? r->sampling.client_req_id : ("req_" + std::to_string(r->id));
        q.endpoint = !r->sampling.endpoint.empty() ? r->sampling.endpoint : "/v1/chat/completions";
        q.prompt_tokens = static_cast<int64_t>(r->prompt.size() / 4);
        q.waited_s = std::max(0.0, std::chrono::duration<double>(now - r->enqueued_at).count());
        out.push_back(std::move(q));
    };
    for (const auto& bw : bwait_queue_) push_req(bw.req);
    for (const auto& r : queue_) push_req(r);
    return out;
}

EngineClient::ControlResult EngineClient::run_control_command(
    const std::string& cmd, const std::string& expect_prefix,
    std::map<std::string, std::string>& out_kv, std::string& out_err, int timeout_ms) {
    out_kv.clear();
    out_err.clear();
    std::lock_guard<std::mutex> op_lk(ctrl_op_mu_);
    if (!alive_.load() || !ready_.load()) {
        out_err = "engine is not running";
        return ControlResult::EngineDown;
    }
    const std::string verb = cmd.substr(0, cmd.find(' '));
    if (asleep_.load() && verb != "WAKE") {
        out_err = verb + ": engine is asleep; send WAKE first";
        return ControlResult::Refused;
    }
    {
        std::lock_guard<std::mutex> slk(sched_mu_);
        bool enc_busy = false;
        {
            std::lock_guard<std::mutex> elk(enc_mu_);
            enc_busy = enc_pending_;
        }
        if (active_ || admitting_ || active_slots_locked() > 0 || enc_busy) {
            out_err = verb + ": not while requests are active";
            return ControlResult::Busy;
        }
        std::lock_guard<std::mutex> clk(ctrl_mu_);
        ctrl_pending_ = true;
        ctrl_done_ = false;
        ctrl_expect_prefix_ = expect_prefix;
        ctrl_reply_line_.clear();
        ctrl_error_.clear();
    }

    bool wrote = false;
    {
        std::lock_guard<std::mutex> wlk(write_mu_);
        wrote = write_line_locked(cmd + "\n");
    }
    if (!wrote) {
        std::lock_guard<std::mutex> clk(ctrl_mu_);
        ctrl_pending_ = false;
        out_err = "failed writing control command to engine";
        return ControlResult::EngineDown;
    }

    std::unique_lock<std::mutex> clk(ctrl_mu_);
    const bool ok = ctrl_cv_.wait_for(clk, std::chrono::milliseconds(timeout_ms),
                                      [&] { return ctrl_done_ || !alive_.load(); });
    ctrl_pending_ = false;
    if (!ok) {
        out_err = "control command timed out";
        return ControlResult::Timeout;
    }
    if (!ctrl_error_.empty()) {
        out_err = ctrl_error_;
        return alive_.load() ? ControlResult::Refused : ControlResult::EngineDown;
    }
    if (!alive_.load() && ctrl_reply_line_.empty()) {
        out_err = "engine process disconnected";
        return ControlResult::EngineDown;
    }
    std::istringstream is(ctrl_reply_line_.size() > expect_prefix.size()
                              ? ctrl_reply_line_.substr(expect_prefix.size())
                              : "");
    for (std::string tok; is >> tok;) {
        const size_t eq = tok.find('=');
        if (eq != std::string::npos) {
            out_kv[tok.substr(0, eq)] = tok.substr(eq + 1);
        }
    }
    if (verb == "WAKE") asleep_.store(false);
    sched_cv_.notify_all();
    return ControlResult::Ok;
}

EngineClient::ControlResult EngineClient::run_trace_command(std::string& out_path, std::string& out_err,
                                                            int timeout_ms) {
    out_path.clear();
    out_err.clear();
    std::lock_guard<std::mutex> op_lk(trace_op_mu_);
    if (!alive_.load() || !ready_.load()) {
        out_err = "engine is not running";
        return ControlResult::EngineDown;
    }
    {
        std::lock_guard<std::mutex> tlk(trace_mu_);
        trace_pending_ = true;
        trace_done_ = false;
        trace_reply_line_.clear();
    }
    bool wrote = false;
    {
        std::lock_guard<std::mutex> wlk(write_mu_);
        wrote = write_line_locked("TRACE\n");
    }
    if (!wrote) {
        std::lock_guard<std::mutex> tlk(trace_mu_);
        trace_pending_ = false;
        out_err = "failed writing TRACE to engine";
        return ControlResult::EngineDown;
    }
    std::unique_lock<std::mutex> tlk(trace_mu_);
    const bool ok = trace_cv_.wait_for(tlk, std::chrono::milliseconds(timeout_ms),
                                       [&] { return trace_done_ || !alive_.load(); });
    trace_pending_ = false;
    if (!ok) {
        out_err = "the engine did not answer the TRACE command";
        return ControlResult::Timeout;
    }
    if (trace_reply_line_.rfind("TRACE ERR", 0) == 0) {
        out_err = trace_reply_line_.size() > 10 ? trace_reply_line_.substr(10) : "trace dump refused";
        return ControlResult::Refused;
    }
    if (trace_reply_line_.rfind("TRACE path=", 0) == 0) {
        out_path = trace_reply_line_.substr(11);
        return ControlResult::Ok;
    }
    out_err = "engine process disconnected";
    return ControlResult::EngineDown;
}

EngineClient::ControlResult EngineClient::run_enc_command(const std::string& img_path, const std::string& emb_path,
                                                          int& out_n_rows, std::string& out_err, int timeout_ms) {
    out_n_rows = 0;
    out_err.clear();
    std::lock_guard<std::mutex> op_lk(enc_op_mu_);
    if (!alive_.load() || !ready_.load()) {
        out_err = "engine is not running";
        return ControlResult::EngineDown;
    }
    if (asleep_.load()) {
        out_err = "engine is asleep";
        return ControlResult::Refused;
    }
    {
        std::lock_guard<std::mutex> elk(enc_mu_);
        enc_pending_ = true;
        enc_done_ = false;
        enc_reply_line_.clear();
    }
    bool wrote = false;
    {
        std::lock_guard<std::mutex> wlk(write_mu_);
        wrote = write_line_locked("ENC " + img_path + " " + emb_path + "\n");
    }
    if (!wrote) {
        std::lock_guard<std::mutex> elk(enc_mu_);
        enc_pending_ = false;
        out_err = "failed writing ENC command to engine";
        return ControlResult::EngineDown;
    }
    std::unique_lock<std::mutex> elk(enc_mu_);
    const bool ok = enc_cv_.wait_for(elk, std::chrono::milliseconds(timeout_ms),
                                     [&] { return enc_done_ || !alive_.load(); });
    enc_pending_ = false;
    if (!ok) {
        out_err = "vision encoder timed out waiting for ENC reply";
        return ControlResult::Timeout;
    }
    if (enc_reply_line_.rfind("ENC OK ", 0) == 0) {
        std::istringstream is(enc_reply_line_.substr(7));
        int n = 0;
        if ((is >> n) && n > 0) {
            out_n_rows = n;
            return ControlResult::Ok;
        }
        out_err = "malformed ENC OK reply: " + enc_reply_line_;
        return ControlResult::Refused;
    }
    if (enc_reply_line_.rfind("ENC ERR ", 0) == 0) {
        out_err = enc_reply_line_.substr(8);
        return ControlResult::Refused;
    }
    if (enc_reply_line_.rfind("ERR ", 0) == 0) {
        out_err = enc_reply_line_.substr(4);
        return ControlResult::Refused;
    }
    out_err = "engine process disconnected";
    return ControlResult::EngineDown;
}

bool EngineClient::prepare_vision_prompt(DialectKind dialect, const std::vector<DecodedAttachment>& images,
                                         std::string& io_prompt, std::string& out_emb_path, std::string& out_err,
                                         int timeout_ms) {
    out_emb_path.clear();
    out_err.clear();
    if (images.empty()) return true;
    if (!alive_.load() || !ready_.load()) {
        out_err = "engine is not ready";
        return false;
    }
    if (!info_snapshot().vision_in_engine) {
        out_err = "this model does not have vision enabled (start with --vision)";
        return false;
    }

    // Prefer RAM-backed /dev/shm (zero SSD writes, Pillar 4) and fall back to temp_directory_path() only if absent.
    std::error_code ec;
    std::filesystem::path tmp_dir("/dev/shm");
    if (!std::filesystem::is_directory(tmp_dir, ec)) {
        tmp_dir = std::filesystem::temp_directory_path(ec);
        if (ec || tmp_dir.empty()) {
            out_err = "no writable temporary directory for vision embeddings";
            return false;
        }
    }
    const uint64_t ptr_tag = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(this) & 0xFFFFFFu);
    const uint64_t pid_tag = static_cast<uint64_t>(moengine::platform::process_id());
    auto make_tmp_path = [&](const char* suffix) {
        const uint64_t seq = vision_tmp_seq_.fetch_add(1);
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        return (tmp_dir / ("moengine_vis_" + std::to_string(pid_tag) + "_" + std::to_string(ptr_tag) + "_" +
                           std::to_string(ns) + "_" + std::to_string(seq) + suffix)).string();
    };
    auto write_private_file = [](const std::string& path, const char* data, size_t len) -> bool {
        return moengine::platform::write_exclusive_private_file(path, data, len);
    };

    constexpr size_t kMaxCacheEntries = 32;
    constexpr size_t kMaxCacheBytes = 64u << 20;  // 64 MiB RAM dedup cache

    std::vector<int> pad_counts;
    pad_counts.reserve(images.size());
    std::string combined_records;

    for (const auto& img : images) {
        if (!img.is_image || img.bytes.empty()) {
            out_err = "empty or invalid image attachment";
            return false;
        }
        int n_rows = 0;
        std::string rec_bytes;
        bool hit = false;
        {
            std::lock_guard<std::mutex> vlk(vision_cache_mu_);
            if (auto it = vision_cache_.find(img.content_hash); it != vision_cache_.end()) {
                it->second.seq = ++vision_cache_clock_;
                n_rows = it->second.n_rows;
                rec_bytes = it->second.record_bytes;
                hit = true;
            }
        }
        if (!hit) {
            const std::string in_path = make_tmp_path("_in.bin");
            const std::string out_path = make_tmp_path("_out.emb");
            struct FileCleaner {
                std::string p1, p2;
                ~FileCleaner() {
                    std::error_code e;
                    if (!p1.empty()) std::filesystem::remove(p1, e);
                    if (!p2.empty()) std::filesystem::remove(p2, e);
                }
            } cleaner{in_path, out_path};

            if (!write_private_file(in_path, img.bytes.data(), img.bytes.size())) {
                out_err = "failed staging image bytes in RAM temp directory";
                return false;
            }
            std::string eerr;
            const auto rc = run_enc_command(in_path, out_path, n_rows, eerr, timeout_ms);
            if (rc != ControlResult::Ok) {
                out_err = eerr.empty() ? "vision encode failed" : eerr;
                return false;
            }
            {
                std::ifstream ifs(out_path, std::ios::binary);
                if (!ifs) {
                    out_err = "cannot read encoded image embeddings";
                    return false;
                }
                std::ostringstream ss;
                ss << ifs.rdbuf();
                rec_bytes = ss.str();
            }
            if (rec_bytes.size() < 20) {
                out_err = "vision encoder produced truncated embedding record";
                return false;
            }
            if (rec_bytes.size() <= kMaxCacheBytes) {
                std::lock_guard<std::mutex> vlk(vision_cache_mu_);
                while (vision_cache_.size() >= kMaxCacheEntries ||
                       (vision_cache_bytes_ + rec_bytes.size() > kMaxCacheBytes && !vision_cache_.empty())) {
                    auto oldest = vision_cache_.begin();
                    for (auto it = vision_cache_.begin(); it != vision_cache_.end(); ++it) {
                        if (it->second.seq < oldest->second.seq) oldest = it;
                    }
                    vision_cache_bytes_ -= oldest->second.record_bytes.size();
                    vision_cache_.erase(oldest);
                }
                vision_cache_bytes_ += rec_bytes.size();
                vision_cache_[img.content_hash] = CachedVisionEmb{n_rows, rec_bytes, ++vision_cache_clock_};
            }
        }
        pad_counts.push_back(n_rows);
        combined_records += rec_bytes;
    }

    if (!expand_prompt_image_pads(dialect, io_prompt, pad_counts, out_err)) {
        return false;
    }

    const std::string req_emb_path = make_tmp_path("_req.emb");
    if (!write_private_file(req_emb_path, combined_records.data(), combined_records.size())) {
        std::filesystem::remove(req_emb_path, ec);
        out_err = "failed writing request embeddings file";
        return false;
    }
    out_emb_path = req_emb_path;
    return true;
}

bool EngineClient::is_busy() const {
    {
        std::lock_guard<std::mutex> slk(sched_mu_);
        if (active_ || admitting_ || active_slots_locked() > 0 || !queue_.empty() || !bwait_queue_.empty()) {
            return true;
        }
    }
    std::lock_guard<std::mutex> elk(enc_mu_);
    return enc_pending_;
}

int64_t EngineClient::estimated_ram_mib() const {
    const EngineInfo snap = info_snapshot();
    int64_t bytes = 0;
    if (snap.ram_experts_bytes > 0) bytes += snap.ram_experts_bytes;
    if (snap.host_embedding_bytes > 0) bytes += snap.host_embedding_bytes;
    if (snap.host_vision_bytes > 0) bytes += snap.host_vision_bytes;
    if (snap.conv_bytes > 0) bytes += snap.conv_bytes;
    int64_t mib = bytes >> 20;
    if (snap.host_kv_used_mib > 0) mib += snap.host_kv_used_mib;
    return mib;
}

bool EngineClient::unload(std::string& out_err) {
    if (is_busy()) {
        out_err = "cannot unload while requests are running";
        return false;
    }
    unloaded_by_control_.store(true);
    stop();
    return true;
}

void EngineClient::force_unload() {
    unloaded_by_control_.store(true);
    stop();
}

bool EngineClient::reload(std::string& out_err) {
    if (alive_.load() && ready_.load()) return true;
    return start(last_start_opts_, out_err, last_startup_timeout_ms_);
}

bool EngineClient::encode_text(const std::string& text, bool parse_special, std::vector<int32_t>& out_ids,
                               std::string& out_err) const {
    out_ids.clear();
    std::lock_guard<std::mutex> lk(tok_mu_);
    if (tokenizer_.loaded()) {
        return tokenizer_.encode(text, parse_special, {}, out_ids, out_err);
    }
    out_ids.reserve(text.size());
    for (unsigned char c : text) out_ids.push_back(static_cast<int32_t>(c));
    return true;
}

int EngineClient::queue_depth() const {
    std::lock_guard<std::mutex> lk(sched_mu_);
    return static_cast<int>(queue_.size() + bwait_queue_.size());
}

int EngineClient::active_slots_locked() const {
    if (info_.batch_slots <= 1) {
        return active_ ? 1 : 0;
    }
    int n = 0;
    for (const auto& s : slots_) {
        if (s) ++n;
    }
    return n;
}

int EngineClient::active_slots() const {
    std::lock_guard<std::mutex> lk(sched_mu_);
    return active_slots_locked();
}

std::vector<uint64_t> hash_prompt_chunks(const std::string& prompt, size_t chunk_bytes) {
    std::vector<uint64_t> out;
    if (prompt.empty() || chunk_bytes == 0) return out;
    const size_t full_chunks = prompt.size() / chunk_bytes;
    const size_t n_chunks = full_chunks > 0 ? full_chunks : 1;
    out.reserve(n_chunks);
    auto fnv_chunk = [](const uint8_t* p, size_t len) -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    };
    const auto* base = reinterpret_cast<const uint8_t*>(prompt.data());
    if (full_chunks == 0) {
        out.push_back(fnv_chunk(base, prompt.size()));
    } else {
        for (size_t c = 0; c < full_chunks; ++c) {
            out.push_back(fnv_chunk(base + c * chunk_bytes, chunk_bytes));
        }
    }
    return out;
}

int select_affinity_slot(const std::vector<bool>& slot_busy, const std::vector<SlotAffinity>& affinities,
                         const std::vector<uint64_t>& incoming_hashes, const std::string& lora_adapter,
                         double lora_scale, const std::string& steering_profile, double steering_alpha) {
    int best_match_slot = -1;
    size_t best_match_chunks = 0;
    uint64_t best_match_seq = 0;

    int unused_slot = -1;
    int lru_slot = -1;
    uint64_t lru_seq = UINT64_MAX;

    for (size_t i = 0; i < slot_busy.size(); ++i) {
        if (slot_busy[i]) continue;
        if (i >= affinities.size() || affinities[i].last_used_seq == 0) {
            if (unused_slot < 0) unused_slot = static_cast<int>(i);
            continue;
        }
        const SlotAffinity& aff = affinities[i];
        if (aff.last_used_seq < lru_seq) {
            lru_seq = aff.last_used_seq;
            lru_slot = static_cast<int>(i);
        }
        const bool same_mod = (aff.lora_adapter == lora_adapter && aff.lora_scale == lora_scale &&
                               aff.steering_profile == steering_profile && aff.steering_alpha == steering_alpha);
        if (!same_mod || incoming_hashes.empty() || aff.prefix_hashes.empty()) continue;

        const size_t lim = std::min(incoming_hashes.size(), aff.prefix_hashes.size());
        size_t matched = 0;
        while (matched < lim && incoming_hashes[matched] == aff.prefix_hashes[matched]) ++matched;
        if (matched > best_match_chunks || (matched > 0 && matched == best_match_chunks && aff.last_used_seq > best_match_seq)) {
            best_match_chunks = matched;
            best_match_seq = aff.last_used_seq;
            best_match_slot = static_cast<int>(i);
        }
    }
    if (best_match_slot >= 0) return best_match_slot;
    if (unused_slot >= 0) return unused_slot;
    return lru_slot;
}

int EngineClient::find_free_slot_locked() const {
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (!slots_[i]) return static_cast<int>(i);
    }
    return -1;
}

int EngineClient::choose_slot_locked(const PendingRequest& req) const {
    std::vector<bool> busy(slots_.size(), false);
    for (size_t i = 0; i < slots_.size(); ++i) busy[i] = static_cast<bool>(slots_[i]);
    const int chosen = select_affinity_slot(busy, slot_affinity_, req.prefix_hashes,
                                            req.sampling.lora_adapter, req.sampling.lora_scale,
                                            req.sampling.steering_profile, req.sampling.steering_alpha);
    return chosen >= 0 ? chosen : find_free_slot_locked();
}

bool EngineClient::write_line_locked(const std::string& data) {
    if (proc_.in_fd < 0) return false;
    return moengine::platform::pipe_write_all(proc_.in_fd, data.data(), data.size());
}

void EngineClient::send_stop() {
    std::lock_guard<std::mutex> lk(write_mu_);
    (void) write_line_locked("STOP\n");
}

void EngineClient::send_bstop(int slot) {
    if (slot < 0) return;
    std::lock_guard<std::mutex> lk(write_mu_);
    (void) write_line_locked("BSTOP " + std::to_string(slot) + "\n");
}

void EngineClient::send_cancel_for_req(const std::shared_ptr<PendingRequest>& req, bool is_admitting_or_solo) {
    if (!req) return;
    if (is_admitting_or_solo) {
        if (!req->stop_sent.exchange(true)) {
            send_stop();
        }
    } else if (req->in_batch && req->slot >= 0) {
        if (!req->stop_sent.exchange(true)) {
            send_bstop(req->slot);
        }
    }
}

void EngineClient::cancel_request(uint64_t req_id) {
    if (req_id == 0) return;
    std::shared_ptr<PendingRequest> queued_hit;
    std::shared_ptr<PendingRequest> run_hit;
    bool is_admitting_or_solo = false;
    int batch_slot = -1;

    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        // 1. Check pending admission queue first: remove immediately if still waiting.
        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
            if ((*it)->id == req_id) {
                queued_hit = *it;
                queue_.erase(it);
                break;
            }
        }
        if (!queued_hit) {
            for (auto it = bwait_queue_.begin(); it != bwait_queue_.end(); ++it) {
                if (it->req->id == req_id) {
                    queued_hit = it->req;
                    bwait_queue_.erase(it);
                    break;
                }
            }
        }
        // 2. Check active solo / admitting / batch slot.
        if (!queued_hit) {
            if (active_ && active_->id == req_id) {
                run_hit = active_;
                is_admitting_or_solo = true;
            } else if (admitting_ && admitting_->id == req_id) {
                run_hit = admitting_;
                is_admitting_or_solo = true;
            } else {
                for (size_t i = 0; i < slots_.size(); ++i) {
                    if (slots_[i] && slots_[i]->id == req_id) {
                        run_hit = slots_[i];
                        batch_slot = static_cast<int>(i);
                        is_admitting_or_solo = !run_hit->in_batch;
                        run_hit->cancelled.store(true);
                        break;
                    }
                }
            }
        }
    }

    if (run_hit) {
        if (is_admitting_or_solo) {
            send_cancel_for_req(run_hit, /*is_admitting_or_solo=*/true);
        } else if (batch_slot >= 0 && !run_hit->stop_sent.exchange(true)) {
            send_bstop(batch_slot);
        }
    }

    if (queued_hit) {
        queued_hit->cancelled.store(true);
        std::lock_guard<std::mutex> rlk(queued_hit->mu);
        queued_hit->stats.cancelled = true;
        queued_hit->stats.finish_reason = "stop";
        queued_hit->finished = true;
        queued_hit->cv.notify_all();
        return;
    }
    if (run_hit && is_admitting_or_solo && batch_slot < 0) {
        run_hit->cancelled.store(true);
        send_cancel_for_req(run_hit, /*is_admitting_or_solo=*/true);
    }
}

std::string EngineClient::decode_token(int32_t id, bool& is_special) const {
    is_special = false;
    if (tokenizer_.loaded()) {
        if (id < 0 || static_cast<size_t>(id) >= tokenizer_.vocab_size()) return {};
        is_special = tokenizer_.is_special(id);
        return tokenizer_.token_bytes(id);
    }
    // Byte fallback for mock engines without a `.safetensors` tokenizer directory.
    if (id >= 0 && id < 256) {
        return std::string(1, static_cast<char>(id));
    }
    return {};
}

void EngineClient::finish_request_buffers(const std::shared_ptr<PendingRequest>& req) {
    if (!req) return;
    if (!req->utf8_buf.empty() && !req->stop_hit && !req->cancelled.load()) {
        const std::string tail = take_valid_utf8(req->utf8_buf, /*flush_all=*/true);
        if (!tail.empty()) {
            if (!req->sampling.stop.empty()) req->pending_stop_buf += tail;
            else if (req->on_piece) (void) req->on_piece(tail);
        }
    }
    if (!req->pending_stop_buf.empty() && !req->stop_hit && !req->cancelled.load() && req->on_piece) {
        (void) req->on_piece(req->pending_stop_buf);
        req->pending_stop_buf.clear();
    }
    if (req->cancelled.load()) req->stats.cancelled = true;
}

void EngineClient::emit_token_to_req(const std::shared_ptr<PendingRequest>& req, int32_t tok_id) {
    if (!req || req->stop_hit || req->cancelled.load()) return;
    if (req->cancel && req->cancel->load()) {
        req->cancelled.store(true);
        req->stats.cancelled = true;
        send_cancel_for_req(req, !req->in_batch);
        return;
    }
    if (is_eos_id(info_.eos_ids, tok_id)) return;

    bool is_spec = false;
    std::string raw = decode_token(tok_id, is_spec);
    if (raw.empty() || (is_spec && !req->sampling.keep_special_tokens)) return;

    req->utf8_buf += raw;
    std::string text = take_valid_utf8(req->utf8_buf, /*flush_all=*/false);
    {
        std::lock_guard<std::mutex> rlk(req->mu);
        const auto now_tp = std::chrono::steady_clock::now();
        const double now_s = std::chrono::duration<double>(now_tp.time_since_epoch()).count();
        if (!req->has_first_token) {
            req->has_first_token = true;
            req->first_token_at = now_tp;
        }
        ++req->live_generated;
        req->rate_samples.emplace_back(now_s, req->live_generated);
        while (req->rate_samples.size() > kRateMaxSamples ||
               (req->rate_samples.size() > 2 && (now_s - req->rate_samples.front().first) > (kRateWindowS * 2.0))) {
            req->rate_samples.pop_front();
        }
        if (!text.empty()) {
            req->live_tail += text;
            if (req->live_tail.size() > 512) {
                size_t cut = req->live_tail.size() - 512;
                while (cut < req->live_tail.size() && (static_cast<unsigned char>(req->live_tail[cut]) & 0xC0u) == 0x80u) ++cut;
                req->live_tail.erase(0, cut);
            }
        }
    }
    if (text.empty()) return;

    if (!req->sampling.stop.empty()) {
        req->pending_stop_buf += text;
        size_t max_stop = 0;
        for (const std::string& st : req->sampling.stop) {
            if (st.empty()) continue;
            max_stop = std::max(max_stop, st.size());
            const size_t pos = req->pending_stop_buf.find(st);
            if (pos != std::string::npos) {
                if (pos > 0 && req->on_piece) {
                    (void) req->on_piece(req->pending_stop_buf.substr(0, pos));
                }
                req->pending_stop_buf.clear();
                req->stop_hit = true;
                req->stats.finish_reason = "stop";
                send_cancel_for_req(req, !req->in_batch);
                return;
            }
        }
        if (req->pending_stop_buf.size() > max_stop) {
            size_t flush_n = req->pending_stop_buf.size() - max_stop;
            // Never slice mid-UTF-8 codepoint across streaming chunks: back up past any
            // continuation bytes (0x80..0xBF) so every chunk sent to on_piece is valid UTF-8.
            while (flush_n > 0 &&
                   (static_cast<unsigned char>(req->pending_stop_buf[flush_n]) & 0xC0u) == 0x80u) {
                --flush_n;
            }
            if (flush_n > 0) {
                const std::string chunk = req->pending_stop_buf.substr(0, flush_n);
                req->pending_stop_buf.erase(0, flush_n);
                if (req->on_piece && !req->on_piece(chunk)) {
                    req->cancelled.store(true);
                    req->stats.cancelled = true;
                    send_cancel_for_req(req, !req->in_batch);
                }
            }
        }
        return;
    }

    if (req->on_piece && !req->on_piece(text)) {
        req->cancelled.store(true);
        req->stats.cancelled = true;
        send_cancel_for_req(req, !req->in_batch);
    }
}

void EngineClient::record_logprob_line(const std::shared_ptr<PendingRequest>& req, const std::string& fields) {
    if (!req) return;
    std::istringstream is(fields);
    int32_t tok_id = 0;
    double lp = 0.0;
    if (!(is >> tok_id >> lp)) return;
    bool is_spec = false;
    TokenLogprob entry;
    entry.token_id = tok_id;
    entry.token = decode_token(tok_id, is_spec);
    entry.logprob = lp;
    for (std::string alt; is >> alt;) {
        const size_t colon = alt.find(':');
        if (colon == std::string::npos) continue;
        const int32_t aid = static_cast<int32_t>(std::strtol(alt.substr(0, colon).c_str(), nullptr, 10));
        const double alp = std::strtod(alt.substr(colon + 1).c_str(), nullptr);
        bool aspec = false;
        entry.top_logprobs.push_back(TopLogprobEntry{aid, decode_token(aid, aspec), alp});
    }
    req->stats.logprobs.push_back(std::move(entry));
}

void EngineClient::fail_request(const std::shared_ptr<PendingRequest>& req, const std::string& msg) {
    if (!req) return;
    std::lock_guard<std::mutex> rlk(req->mu);
    if (req->stats.error.empty()) req->stats.error = msg;
    req->finished = true;
    req->cv.notify_all();
}

void EngineClient::handle_stdout_line(const std::string& line) {
    if (line.empty()) return;
    if (line.rfind("INFO ", 0) == 0) {
        std::lock_guard<std::mutex> ilk(info_mu_);
        std::istringstream is(line.substr(5));
        for (std::string tok; is >> tok;) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = tok.substr(0, eq);
            const std::string v = tok.substr(eq + 1);
            info_.raw[k] = v;
            if (k == "context") info_.context = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "batch_slots") info_.batch_slots = std::max(1, std::atoi(v.c_str()));
            else if (k == "text_prompt") info_.text_prompt = (v == "1" || v == "true");
            else if (k == "grammar") info_.grammar = (v == "1" || v == "true" || v == "on");
            else if (k == "vision") info_.vision = (v == "1" || v == "true");
            else if (k == "vision_in_engine") info_.vision_in_engine = (v == "1" || v == "true");
            else if (k == "kv") info_.kv_dtype = v;
            else if (k == "lossy") {
                const std::string decoded = moengine::program::info_decode(v);
                info_.lossy_flags.clear();
                std::istringstream ls(decoded);
                for (std::string item; std::getline(ls, item, ',');) {
                    if (!item.empty()) info_.lossy_flags.push_back(item);
                }
                info_.lossy = !info_.lossy_flags.empty();
            }
            else if (k == "effect_summary") {
                info_.effect_summary = moengine::program::info_decode(v);
            }
            else if (k == "spill_total") info_.spill_total = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "expert_slots") info_.expert_slots = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "expert_cache_mib") info_.expert_cache_bytes = std::max<int64_t>(0, std::strtoll(v.c_str(), nullptr, 10)) << 20;
            else if (k == "gpu_weight_mib") info_.gpu_weight_bytes = std::max<int64_t>(0, std::strtoll(v.c_str(), nullptr, 10)) << 20;
            else if (k == "dense_slab_bytes") {
                const int64_t b = std::strtoll(v.c_str(), nullptr, 10);
                if (b > 0 && info_.gpu_weight_bytes <= 0) info_.gpu_weight_bytes = b;
            }
            else if (k == "ram_experts_mib") info_.ram_experts_bytes = std::max<int64_t>(0, std::strtoll(v.c_str(), nullptr, 10)) << 20;
            else if (k == "host_embedding_mib") info_.host_embedding_bytes = std::max<int64_t>(0, std::strtoll(v.c_str(), nullptr, 10)) << 20;
            else if (k == "host_embedding_bytes") info_.host_embedding_bytes = std::max<int64_t>(0, std::strtoll(v.c_str(), nullptr, 10));
            else if (k == "host_vision_mib") info_.host_vision_bytes = std::max<int64_t>(0, std::strtoll(v.c_str(), nullptr, 10)) << 20;
            else if (k == "host_vision_bytes") info_.host_vision_bytes = std::max<int64_t>(0, std::strtoll(v.c_str(), nullptr, 10));
            else if (k == "kv_mib") info_.kv_bytes = static_cast<int64_t>(std::llround(std::strtod(v.c_str(), nullptr) * 1048576.0));
            else if (k == "ram_pinned") {
                info_.has_ram_pinned = true;
                info_.ram_pinned = (v == "1" || v == "true");
            }
            else if (k == "cards") {
                std::vector<CardInfo> parsed_cards;
                size_t p = 0;
                while (p < v.size()) {
                    const size_t sc = v.find(';', p);
                    const std::string item = (sc == std::string::npos) ? v.substr(p) : v.substr(p, sc - p);
                    std::vector<std::string> parts;
                    size_t fp = 0;
                    while (fp <= item.size()) {
                        const size_t sl = item.find('/', fp);
                        if (sl == std::string::npos) {
                            parts.push_back(item.substr(fp));
                            break;
                        }
                        parts.push_back(item.substr(fp, sl - fp));
                        fp = sl + 1;
                    }
                    if (parts.size() >= 4) {
                        CardInfo ci;
                        ci.bus = parts[0];
                        ci.expert_slots = std::strtoll(parts[1].c_str(), nullptr, 10);
                        ci.h2d_gbps = (parts[2] == "-") ? 0.0 : std::strtod(parts[2].c_str(), nullptr);
                        ci.expert_bytes = std::max<int64_t>(0, std::strtoll(parts[3].c_str(), nullptr, 10)) << 20;
                        if (parts.size() >= 5 && !parts[4].empty() && parts[4] != "-") {
                            ci.kv_bytes = std::max<int64_t>(0, std::strtoll(parts[4].c_str(), nullptr, 10)) << 20;
                        }
                        parsed_cards.push_back(std::move(ci));
                    }
                    if (sc == std::string::npos) break;
                    p = sc + 1;
                }
                if (!parsed_cards.empty()) {
                    int64_t sum_slots = 0;
                    for (const auto& c : parsed_cards) sum_slots += c.expert_slots;
                    info_.expert_slots = sum_slots;
                    info_.cards = std::move(parsed_cards);
                }
            }
            else if (k == "ram_ledger_usable_mib") info_.ram_ledger_usable_mib = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "host_kv_used_mib") info_.host_kv_used_mib = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "host_kv_budget_mib") info_.host_kv_budget_mib = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "swap_preempt_mib") info_.swap_preempt_mib = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "kv_free_tokens") info_.kv_free_tokens = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "kv_total_tokens") info_.kv_total_tokens = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "dialect") {
                std::lock_guard<std::mutex> tlk(tok_mu_);
                if (v == "inst_bracket") dialect_ = DialectKind::InstBracket;
                else if (v == "addressed_atem") dialect_ = DialectKind::AddressedAtem;
                else if (v == "opensource_xml") dialect_ = DialectKind::OpensourceXml;
                else if (v == "message_block") dialect_ = DialectKind::MessageBlock;
                else if (v == "chatml") dialect_ = DialectKind::ChatML;
                inst_template_ = (dialect_ == DialectKind::InstBracket);
            }
            else if (k == "eos_ids") {
                info_.eos_ids.clear();
                size_t p = 0;
                while (p < v.size()) {
                    size_t c = v.find(',', p);
                    const std::string piece = (c == std::string::npos) ? v.substr(p) : v.substr(p, c - p);
                    if (!piece.empty()) info_.eos_ids.push_back(static_cast<int32_t>(std::atoi(piece.c_str())));
                    if (c == std::string::npos) break;
                    p = c + 1;
                }
            }
        }
        return;
    }
    if (line.rfind("XSLOT ", 0) == 0) {
        // XSLOT <slot> <windows> <tokens> <hits> <lookups> <offloaded> <files> [<acc>/<off>,...]
        std::istringstream is(line.substr(6));
        int slot = -1;
        int64_t windows = 0, tokens = 0, hits = 0, lookups = 0, offloaded = 0, files = 0;
        if (!(is >> slot >> windows >> tokens >> hits >> lookups >> offloaded >> files) || slot < 0) return;
        std::string draft_field;
        is >> draft_field;
        int64_t acc_tot = 0, off_tot = 0;
        size_t dp = 0;
        while (dp < draft_field.size()) {
            const size_t cm = draft_field.find(',', dp);
            const std::string pair = (cm == std::string::npos) ? draft_field.substr(dp) : draft_field.substr(dp, cm - dp);
            const size_t sl = pair.find('/');
            if (sl != std::string::npos) {
                acc_tot += std::strtoll(pair.substr(0, sl).c_str(), nullptr, 10);
                off_tot += std::strtoll(pair.substr(sl + 1).c_str(), nullptr, 10);
            }
            if (cm == std::string::npos) break;
            dp = cm + 1;
        }
        std::shared_ptr<PendingRequest> req;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (info_.batch_slots <= 1) req = active_;
            else if (static_cast<size_t>(slot) < slots_.size()) req = slots_[static_cast<size_t>(slot)];
        }
        if (req) {
            std::lock_guard<std::mutex> rlk(req->mu);
            if (lookups > 0) req->live_hit = static_cast<double>(hits) / static_cast<double>(lookups);
            if (windows > 0 && tokens > 0) req->live_draft_len = static_cast<double>(tokens) / static_cast<double>(windows);
            if (off_tot > 0) {
                req->live_drafts_accepted = acc_tot;
                req->live_drafts_offered = off_tot;
            }
        }
        return;
    }
    if (line.rfind("CONVERSATION ", 0) == 0 || line.rfind("CONV ", 0) == 0) {
        const size_t off = (line.rfind("CONV ", 0) == 0) ? 5 : 13;
        std::lock_guard<std::mutex> ilk(info_mu_);
        std::istringstream is(line.substr(off));
        for (std::string tok; is >> tok;) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = tok.substr(0, eq);
            const std::string v = tok.substr(eq + 1);
            if (k == "parked") info_.conv_parked = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "bytes") info_.conv_bytes = std::strtoll(v.c_str(), nullptr, 10);
            else if (k == "evictions") info_.conv_evictions = std::strtoll(v.c_str(), nullptr, 10);
        }
        return;
    }
    // Prompt tokenized count: `PT <prompt_toks> <max_new>`
    if (line.rfind("PT ", 0) == 0) {
        std::istringstream is(line.substr(3));
        int64_t n_prompt = 0;
        if (is >> n_prompt && n_prompt >= 0) {
            std::shared_ptr<PendingRequest> req;
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                req = (info_.batch_slots > 1) ? admitting_ : active_;
            }
            if (req) {
                std::lock_guard<std::mutex> rlk(req->mu);
                req->stats.prompt_tokens = n_prompt;
                if (req->prefill_total <= 0) req->prefill_total = n_prompt;
            }
        }
        return;
    }
    // Prefix/conversation cache hit before prefill: `RESUME <cached_toks>`
    if (line.rfind("RESUME ", 0) == 0) {
        std::istringstream is(line.substr(7));
        int64_t cached = 0;
        if (is >> cached && cached >= 0) {
            std::shared_ptr<PendingRequest> req;
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                req = (info_.batch_slots > 1) ? admitting_ : active_;
            }
            if (req) {
                std::lock_guard<std::mutex> rlk(req->mu);
                req->stats.cached_tokens = cached;
            }
        }
        return;
    }
    // Live prefill progress: `PP <read> <total> <ms> [<tok/s>]`
    if (line.rfind("PP ", 0) == 0) {
        std::istringstream is(line.substr(3));
        int64_t read_n = 0, total_n = 0;
        double ms = 0.0, rate = 0.0;
        if (is >> read_n >> total_n >> ms) {
            if (!(is >> rate) || !std::isfinite(rate) || rate <= 0.0) {
                rate = (ms > 0.0 && read_n > 0) ? (1000.0 * static_cast<double>(read_n) / ms) : 0.0;
            }
            std::shared_ptr<PendingRequest> req;
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                req = (info_.batch_slots > 1) ? admitting_ : active_;
            }
            if (req) {
                std::lock_guard<std::mutex> rlk(req->mu);
                req->prefill_done = std::max<int64_t>(0, read_n);
                if (total_n > 0) {
                    req->prefill_total = total_n;
                    if (req->stats.prompt_tokens <= 0) req->stats.prompt_tokens = total_n;
                }
                if (rate > 0.0 && rate <= kBestMaxReadTokS) req->live_prefill_tok_s = rate;
            }
            if (rate > 0.0 && rate <= kBestMaxReadTokS) {
                const double now_s = mono_now_s();
                const double r1 = round1(rate);
                std::lock_guard<std::mutex> ilk(info_mu_);
                live_pp_tok_s_ = r1;
                if ((now_s - prefill_latch_at_) > kPrefillLatchTtlS) prefill_latch_ = r1;
                else prefill_latch_ = std::max(prefill_latch_, r1);
                prefill_latch_at_ = now_s;
            }
        }
        return;
    }
    if (line == "READY" || line.rfind("READY ", 0) == 0) {
        bool send_stats = false;
        {
            std::lock_guard<std::mutex> ilk(info_mu_);
            if (line.size() > 6) {
                const int64_t ctx = std::strtoll(line.c_str() + 6, nullptr, 10);
                if (ctx > 0) info_.context = ctx;
            }
            send_stats = (info_.raw.find("engine") != info_.raw.end());
        }
        ready_.store(true);
        state_cv_.notify_all();
        if (send_stats) {
            // Enable real-time INFO cards=... (VRAM expert/KV split) and XSLOT expert-hit/draft stats.
            std::lock_guard<std::mutex> wlk(write_mu_);
            (void) write_line_locked("STATS\n");
        }
        return;
    }

    // TRACE replies (safe even mid-decode)
    if (line.rfind("TRACE ", 0) == 0) {
        std::lock_guard<std::mutex> tlk(trace_mu_);
        if (trace_pending_) {
            trace_reply_line_ = line;
            trace_done_ = true;
            trace_cv_.notify_all();
        }
        return;
    }

    // In-engine vision encoder replies (`ENC OK ...` / `ENC ERR ...`)
    if (line.rfind("ENC OK ", 0) == 0 || line.rfind("ENC ERR ", 0) == 0) {
        std::lock_guard<std::mutex> elk(enc_mu_);
        if (enc_pending_) {
            enc_reply_line_ = line;
            enc_done_ = true;
            enc_cv_.notify_all();
        }
        return;
    }

    // Idle control command replies (CACHE ... / VRAM ...)
    {
        std::lock_guard<std::mutex> clk(ctrl_mu_);
        if (ctrl_pending_ && !ctrl_expect_prefix_.empty() && line.rfind(ctrl_expect_prefix_, 0) == 0) {
            ctrl_reply_line_ = line;
            ctrl_done_ = true;
            ctrl_cv_.notify_all();
            return;
        }
    }

    // Batch logprob line: `BP <slot> <tok> <lp> [<id>:<lp> ...]` (ahead of BT)
    if (line.rfind("BP ", 0) == 0) {
        std::istringstream is(line.substr(3));
        int slot = -1;
        if (!(is >> slot) || slot < 0) return;
        std::string rest;
        std::getline(is, rest);
        std::shared_ptr<PendingRequest> req;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (static_cast<size_t>(slot) < slots_.size()) req = slots_[static_cast<size_t>(slot)];
        }
        record_logprob_line(req, rest);
        return;
    }

    // Solo/admission logprob line: `P <tok> <lp> [<id>:<lp> ...]` (ahead of T/TOK)
    if (line.rfind("P ", 0) == 0) {
        std::shared_ptr<PendingRequest> req;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            req = (info_.batch_slots > 1) ? admitting_ : active_;
        }
        record_logprob_line(req, line.substr(2));
        return;
    }

    // Batch token line: `BT <slot> <id1> [<id2> ...]`
    if (line.rfind("BT ", 0) == 0) {
        std::istringstream is(line.substr(3));
        int slot = -1;
        if (!(is >> slot) || slot < 0) return;
        std::shared_ptr<PendingRequest> req;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (static_cast<size_t>(slot) < slots_.size()) req = slots_[static_cast<size_t>(slot)];
        }
        if (!req) return;
        for (int32_t tok_id = 0; is >> tok_id;) {
            emit_token_to_req(req, tok_id);
        }
        return;
    }

    // Batch slot completion: `BDONE <slot> <produced> <finish> <decode_ms> ...`
    if (line.rfind("BDONE ", 0) == 0) {
        std::istringstream is(line.substr(6));
        int slot = -1;
        int64_t produced = 0;
        std::string fin = "stop";
        double d_ms = 0.0;
        if (!(is >> slot) || slot < 0) return;
        (void) (is >> produced >> fin >> d_ms);

        std::shared_ptr<PendingRequest> req;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (static_cast<size_t>(slot) < slots_.size()) {
                req = slots_[static_cast<size_t>(slot)];
                slots_[static_cast<size_t>(slot)].reset();
                if (static_cast<size_t>(slot) < slot_affinity_.size()) {
                    slot_affinity_[static_cast<size_t>(slot)].last_used_seq = ++slot_use_clock_;
                }
            }
            ++slot_ends_;
        }
        if (req) {
            finish_request_buffers(req);
            req->stats.completion_tokens = produced;
            req->stats.decode_ms += d_ms;
            if (!req->stop_hit) {
                req->stats.finish_reason = (fin == "length") ? "length" : ((fin == "error") ? "error" : "stop");
            }
            if (produced > 0 && d_ms > 0.0 && d_ms < 1000.0) {
                const double dec_rate = 1000.0 * static_cast<double>(produced) / d_ms;
                if (std::isfinite(dec_rate) && dec_rate > 0.0) {
                    const double now_s = mono_now_s();
                    const double r1 = round1(dec_rate);
                    std::lock_guard<std::mutex> ilk(info_mu_);
                    if ((now_s - decode_latch_at_) > kDecodeLatchTtlS) decode_latch_ = r1;
                    else decode_latch_ = std::max(decode_latch_, r1);
                    decode_latch_at_ = now_s;
                }
            }
            std::lock_guard<std::mutex> rlk(req->mu);
            req->finished = true;
            req->cv.notify_all();
        }
        sched_cv_.notify_all();
        return;
    }

    // Batch admission decision: `BADM <slot> <mode>` (0 = finished during admission; 1|2 = continues in batch)
    if (line.rfind("BADM ", 0) == 0) {
        std::istringstream is(line.substr(5));
        int slot = -1;
        int mode = 0;
        if (!(is >> slot >> mode)) return;

        std::shared_ptr<PendingRequest> req;
        bool need_immediate_bstop = false;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            req = admitting_;
            const bool was_backfill = admitting_was_backfill_;
            const bool was_bwait_head = admitting_was_bwait_head_;
            admitting_.reset();
            admitting_slot_ = -1;
            admitting_was_backfill_ = false;
            admitting_was_bwait_head_ = false;
            if (was_backfill && !bwait_queue_.empty()) {
                ++backfills_since_head_;
                ++backfills_total_;
                const double head_wait_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - bwait_queue_.front().wait_since).count();
                drain_mode_ = moengine::program::is_in_drain_mode(backfills_since_head_, head_wait_s);
            } else if (was_bwait_head) {
                backfills_since_head_ = 0;
                drain_mode_ = false;
                if (bwait_queue_.empty()) bwait_free_kv_headroom_ = -1;
            }
            if (req && slot >= 0 && static_cast<size_t>(slot) < slot_affinity_.size()) {
                SlotAffinity& aff = slot_affinity_[static_cast<size_t>(slot)];
                aff.prefix_hashes = req->prefix_hashes;
                aff.lora_adapter = req->sampling.lora_adapter;
                aff.lora_scale = req->sampling.lora_scale;
                aff.steering_profile = req->sampling.steering_profile;
                aff.steering_alpha = req->sampling.steering_alpha;
                aff.last_used_seq = ++slot_use_clock_;
            }
            if (mode == 0) {
                if (slot >= 0 && static_cast<size_t>(slot) < slots_.size()) {
                    slots_[static_cast<size_t>(slot)].reset();
                }
            } else if (req) {
                req->in_batch = true;
                req->slot = slot;
                if (req->stop_hit || req->cancelled.load() || (req->cancel && req->cancel->load())) {
                    // Admission finished just as cancel/stop arrived: now that slot is active in batch, send BSTOP.
                    req->stop_sent.store(false);
                    need_immediate_bstop = true;
                }
            }
        }
        if (mode == 0 && req) {
            finish_request_buffers(req);
            if (req->stats.completion_tokens > 0 && req->stats.decode_ms > 0.0 && req->stats.decode_ms < 1000.0) {
                const double dec_rate = 1000.0 * static_cast<double>(req->stats.completion_tokens) / req->stats.decode_ms;
                if (std::isfinite(dec_rate) && dec_rate > 0.0) {
                    const double now_s = mono_now_s();
                    const double r1 = round1(dec_rate);
                    std::lock_guard<std::mutex> ilk(info_mu_);
                    if ((now_s - decode_latch_at_) > kDecodeLatchTtlS) decode_latch_ = r1;
                    else decode_latch_ = std::max(decode_latch_, r1);
                    decode_latch_at_ = now_s;
                }
            }
            std::lock_guard<std::mutex> rlk(req->mu);
            req->finished = true;
            req->cv.notify_all();
        } else if (need_immediate_bstop && req && !req->stop_sent.exchange(true)) {
            send_bstop(slot);
        }
        {
            std::lock_guard<std::mutex> ilk(info_mu_);
            live_pp_tok_s_ = 0.0;
        }
        sched_cv_.notify_all();
        return;
    }

    // Batch KV room wait: `BWAIT <slot> [free_kv=N total_kv=T]` -> release slot and retry after a sibling BDONE.
    if (line.rfind("BWAIT ", 0) == 0) {
        std::istringstream is(line.substr(6));
        int slot = -1;
        is >> slot;
        int64_t free_kv = -1;
        for (std::string tok; is >> tok;) {
            if (tok.rfind("free_kv=", 0) == 0) {
                free_kv = std::strtoll(tok.c_str() + 8, nullptr, 10);
            }
        }
        std::shared_ptr<PendingRequest> req;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            req = admitting_;
            const bool was_bwait_head = admitting_was_bwait_head_;
            admitting_.reset();
            admitting_slot_ = -1;
            admitting_was_backfill_ = false;
            admitting_was_bwait_head_ = false;
            if (slot >= 0 && static_cast<size_t>(slot) < slots_.size()) {
                slots_[static_cast<size_t>(slot)].reset();
            }
            if (free_kv >= 0) {
                bwait_free_kv_headroom_ = free_kv;
            }
            if (req) {
                req->slot = -1;
                req->in_batch = false;
                req->admit_done_seen = false;
                req->stop_sent.store(false);
                {
                    std::lock_guard<std::mutex> rlk(req->mu);
                    req->prefill_done = 0;
                    req->prefill_total = 0;
                    req->live_prefill_tok_s = 0.0;
                }
                const auto now = std::chrono::steady_clock::now();
                if (was_bwait_head) {
                    bwait_queue_.push_front(BWaitEntry{req, slot_ends_, now});
                } else {
                    bwait_queue_.push_back(BWaitEntry{req, slot_ends_, now});
                }
                const double head_wait_s = std::chrono::duration<double>(now - bwait_queue_.front().wait_since).count();
                drain_mode_ = moengine::program::is_in_drain_mode(backfills_since_head_, head_wait_s);
            }
        }
        {
            std::lock_guard<std::mutex> ilk(info_mu_);
            live_pp_tok_s_ = 0.0;
        }
        sched_cv_.notify_all();
        return;
    }

    // Solo or admission first-token line: `TOK <id>` or `T <id>`
    if (line.rfind("TOK ", 0) == 0 || line.rfind("T ", 0) == 0) {
        const size_t off = (line[1] == ' ') ? 2 : 4;
        const int32_t id = static_cast<int32_t>(std::strtol(line.c_str() + off, nullptr, 10));
        std::shared_ptr<PendingRequest> req;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            req = (info_.batch_slots > 1) ? admitting_ : active_;
        }
        emit_token_to_req(req, id);
        return;
    }

    // Solo completion or batch admission prefill completion:
    // `DONE <gen> <prompt> <p_ms> <d_ms> <finish> [<draft_acc> <draft_off> <reused> ...]`
    if (line.rfind("DONE", 0) == 0) {
        std::istringstream is(line.size() > 4 ? line.substr(5) : "");
        int64_t gen_n = 0, pr_n = 0;
        double p_ms = 0.0, d_ms = 0.0;
        std::string fin = "stop";
        const bool parsed = static_cast<bool>(is >> gen_n >> pr_n >> p_ms >> d_ms >> fin);
        int64_t draft_acc = 0, draft_off = 0, reused = 0;
        const bool has_cache_stats = parsed && static_cast<bool>(is >> draft_acc >> draft_off >> reused);

        // Latch completed prefill rate (2.0s TTL) so sub-second prompt reads appear on the 1 Hz PREFILL scope.
        if (parsed && p_ms > 0.0) {
            const int64_t fresh = std::max<int64_t>(0, pr_n - (has_cache_stats ? std::max<int64_t>(0, reused) : 0));
            if (fresh > 0) {
                const double pp_rate = 1000.0 * static_cast<double>(fresh) / p_ms;
                if (std::isfinite(pp_rate) && pp_rate > 0.0 && pp_rate <= kBestMaxReadTokS) {
                    const double now_s = mono_now_s();
                    const double r1 = round1(pp_rate);
                    std::lock_guard<std::mutex> ilk(info_mu_);
                    if ((now_s - prefill_latch_at_) > kPrefillLatchTtlS) prefill_latch_ = r1;
                    else prefill_latch_ = std::max(prefill_latch_, r1);
                    prefill_latch_at_ = now_s;
                }
            }
        }

        std::shared_ptr<PendingRequest> solo_req;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (info_.batch_slots > 1 && admitting_) {
                if (parsed) {
                    admitting_->stats.completion_tokens = gen_n;
                    admitting_->stats.prompt_tokens = pr_n;
                    admitting_->stats.prompt_ms = p_ms;
                    admitting_->stats.decode_ms = d_ms;
                    if (has_cache_stats) {
                        admitting_->stats.draft_accepted = std::max<int64_t>(0, draft_acc);
                        admitting_->stats.draft_offered = std::max<int64_t>(0, draft_off);
                        admitting_->stats.cached_tokens = std::max<int64_t>(0, reused);
                    }
                    if (!admitting_->stop_hit) {
                        admitting_->stats.finish_reason = (fin == "length") ? "length" : ((fin == "error") ? "error" : "stop");
                    }
                }
                admitting_->admit_done_seen = true;
                return;  // Wait for the immediately following `BADM <slot> <0|1|2>` line!
            }
            solo_req = active_;
            active_.reset();
        }
        if (solo_req) {
            finish_request_buffers(solo_req);
            if (parsed) {
                solo_req->stats.completion_tokens = gen_n;
                solo_req->stats.prompt_tokens = pr_n;
                solo_req->stats.prompt_ms = p_ms;
                solo_req->stats.decode_ms = d_ms;
                if (has_cache_stats) {
                    solo_req->stats.draft_accepted = std::max<int64_t>(0, draft_acc);
                    solo_req->stats.draft_offered = std::max<int64_t>(0, draft_off);
                    solo_req->stats.cached_tokens = std::max<int64_t>(0, reused);
                }
                if (!solo_req->stop_hit) {
                    solo_req->stats.finish_reason = (fin == "length") ? "length" : ((fin == "error") ? "error" : "stop");
                }
                if (gen_n > 0 && d_ms > 0.0 && d_ms < 1000.0) {
                    const double dec_rate = 1000.0 * static_cast<double>(gen_n) / d_ms;
                    if (std::isfinite(dec_rate) && dec_rate > 0.0) {
                        const double now_s = mono_now_s();
                        const double r1 = round1(dec_rate);
                        std::lock_guard<std::mutex> ilk(info_mu_);
                        if ((now_s - decode_latch_at_) > kDecodeLatchTtlS) decode_latch_ = r1;
                        else decode_latch_ = std::max(decode_latch_, r1);
                        decode_latch_at_ = now_s;
                    }
                }
            }
            {
                std::lock_guard<std::mutex> ilk(info_mu_);
                live_pp_tok_s_ = 0.0;
            }
            std::lock_guard<std::mutex> rlk(solo_req->mu);
            solo_req->finished = true;
            solo_req->cv.notify_all();
        }
        sched_cv_.notify_all();
        return;
    }

    if (line.rfind("ERR ", 0) == 0) {
        const std::string msg = line.substr(4);
        if (!ready_.load()) {
            {
                std::lock_guard<std::mutex> lk(state_mu_);
                startup_error_ = msg;
            }
            state_cv_.notify_all();
            return;
        }
        {
            std::lock_guard<std::mutex> elk(enc_mu_);
            if (enc_pending_ && msg.rfind("ENC:", 0) == 0) {
                enc_reply_line_ = line;
                enc_done_ = true;
                enc_cv_.notify_all();
                return;
            }
        }
        bool has_active_req = false;
        {
            std::lock_guard<std::mutex> slk(sched_mu_);
            has_active_req = static_cast<bool>(active_) || static_cast<bool>(admitting_);
        }
        {
            std::lock_guard<std::mutex> clk(ctrl_mu_);
            if (ctrl_pending_) {
                const bool matches_ctrl = msg.rfind("SLEEP", 0) == 0 || msg.rfind("WAKE", 0) == 0 ||
                                          msg.rfind("VRAM", 0) == 0 || msg.rfind("CACHE", 0) == 0;
                if (matches_ctrl || !has_active_req) {
                    ctrl_error_ = msg;
                    ctrl_done_ = true;
                    ctrl_cv_.notify_all();
                    return;
                }
            }
        }
        std::shared_ptr<PendingRequest> target;
        {
            std::lock_guard<std::mutex> lk(sched_mu_);
            if (info_.batch_slots > 1 && admitting_) {
                target = admitting_;
                admitting_.reset();
                if (admitting_slot_ >= 0 && static_cast<size_t>(admitting_slot_) < slots_.size()) {
                    slots_[static_cast<size_t>(admitting_slot_)].reset();
                }
                admitting_slot_ = -1;
            } else if (active_) {
                target = active_;
                active_.reset();
            }
        }
        if (target) {
            {
                std::lock_guard<std::mutex> ilk(info_mu_);
                live_pp_tok_s_ = 0.0;
            }
            fail_request(target, msg);
        }
        sched_cv_.notify_all();
        return;
    }
}

void EngineClient::reader_loop() {
    std::string buf;
    char chunk[4096];
    while (proc_.out_fd >= 0) {
        const int64_t n = moengine::platform::pipe_read(proc_.out_fd, chunk, sizeof(chunk));
        if (n <= 0) break;
        buf.append(chunk, static_cast<size_t>(n));
        static constexpr size_t kMaxStdoutLineBytes = 64u << 20;
        if (buf.size() > kMaxStdoutLineBytes && buf.find('\n') == std::string::npos) {
            break;
        }
        size_t pos = 0;
        for (;;) {
            const size_t nl = buf.find('\n', pos);
            if (nl == std::string::npos) break;
            std::string line = buf.substr(pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            handle_stdout_line(line);
            pos = nl + 1;
        }
        if (pos > 0) buf.erase(0, pos);
    }
    alive_.store(false);
    ready_.store(false);
    state_cv_.notify_all();
    {
        std::lock_guard<std::mutex> clk(ctrl_mu_);
        if (ctrl_pending_) {
            ctrl_error_ = "engine process disconnected";
            ctrl_done_ = true;
            ctrl_cv_.notify_all();
        }
    }
    {
        std::lock_guard<std::mutex> tlk(trace_mu_);
        if (trace_pending_) {
            trace_done_ = true;
            trace_cv_.notify_all();
        }
    }
    {
        std::lock_guard<std::mutex> elk(enc_mu_);
        if (enc_pending_) {
            enc_done_ = true;
            enc_cv_.notify_all();
        }
    }

    // Fail every in-flight and queued request so no HTTP handler can hang on engine crash/EOF.
    std::vector<std::shared_ptr<PendingRequest>> to_fail;
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        if (active_) {
            to_fail.push_back(active_);
            active_.reset();
        }
        if (admitting_) {
            to_fail.push_back(admitting_);
            admitting_.reset();
            admitting_slot_ = -1;
        }
        for (auto& s : slots_) {
            if (s) {
                to_fail.push_back(s);
                s.reset();
            }
        }
        while (!queue_.empty()) {
            to_fail.push_back(queue_.front());
            queue_.pop_front();
        }
        while (!bwait_queue_.empty()) {
            to_fail.push_back(bwait_queue_.front().req);
            bwait_queue_.pop_front();
        }
    }
    for (auto& req : to_fail) {
        fail_request(req, "engine process disconnected");
    }
    sched_cv_.notify_all();
}

AdmissionStats EngineClient::admission_stats() const {
    std::lock_guard<std::mutex> lk(sched_mu_);
    AdmissionStats st{};
    st.queue_depth = static_cast<int>(queue_.size() + bwait_queue_.size());
    st.bwait_depth = static_cast<int>(bwait_queue_.size());
    st.backfills_since_head = backfills_since_head_;
    st.backfills_total = backfills_total_;
    if (!bwait_queue_.empty()) {
        const double waited = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - bwait_queue_.front().wait_since).count();
        st.drain_mode = drain_mode_ || moengine::program::is_in_drain_mode(backfills_since_head_, waited);
    }
    st.free_kv_headroom = std::max<int64_t>(0, bwait_free_kv_headroom_);
    return st;
}

void EngineClient::dispatch_loop() {
    const bool batch_mode = info_.batch_slots > 1;
    const auto est_prompt_tokens = [](const std::shared_ptr<PendingRequest>& r) -> int64_t {
        return std::max<int64_t>(1, static_cast<int64_t>(r->prompt.size() + 2) / 3);
    };
    const auto find_backfill_idx_locked = [&]() -> int {
        if (bwait_queue_.empty() || queue_.empty() || bwait_free_kv_headroom_ <= 0) return -1;
        const double head_wait_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - bwait_queue_.front().wait_since).count();
        if (moengine::program::is_in_drain_mode(backfills_since_head_, head_wait_s)) {
            drain_mode_ = true;
            return -1;
        }
        for (size_t i = 0; i < queue_.size(); ++i) {
            const auto& cand = queue_[i];
            if (moengine::program::candidate_may_backfill(
                    est_prompt_tokens(cand), std::max(1, cand->sampling.max_tokens),
                    bwait_free_kv_headroom_, backfills_since_head_, head_wait_s)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };
    while (!stopping_.load() && alive_.load()) {
        std::shared_ptr<PendingRequest> req;
        int chosen_slot = -1;
        bool more_waiting = false;
        bool is_backfill = false;
        bool is_bwait_head = false;

        {
            std::unique_lock<std::mutex> lk(sched_mu_);
            sched_cv_.wait(lk, [&] {
                if (stopping_.load() || !alive_.load()) return true;
                if (asleep_.load()) return false;
                {
                    std::lock_guard<std::mutex> clk(ctrl_mu_);
                    if (ctrl_pending_) return false;
                }
                if (!batch_mode) {
                    return !active_ && !queue_.empty();
                }
                if (admitting_ || find_free_slot_locked() < 0) return false;
                if (!bwait_queue_.empty()) {
                    if (slot_ends_ > bwait_queue_.front().epoch || active_slots_locked() == 0) return true;
                    return find_backfill_idx_locked() >= 0;
                }
                return !queue_.empty();
            });
            if (stopping_.load() || !alive_.load()) break;

            if (!batch_mode) {
                req = queue_.front();
                queue_.pop_front();
            } else if (!bwait_queue_.empty()) {
                if (slot_ends_ > bwait_queue_.front().epoch || active_slots_locked() == 0) {
                    req = bwait_queue_.front().req;
                    bwait_queue_.pop_front();
                    is_bwait_head = true;
                } else {
                    const int bf_idx = find_backfill_idx_locked();
                    if (bf_idx < 0) continue;
                    req = queue_[static_cast<size_t>(bf_idx)];
                    queue_.erase(queue_.begin() + bf_idx);
                    is_backfill = true;
                }
            } else {
                req = queue_.front();
                queue_.pop_front();
            }

            if (req->cancel && req->cancel->load()) {
                lk.unlock();
                req->cancelled.store(true);
                std::lock_guard<std::mutex> rlk(req->mu);
                req->stats.cancelled = true;
                req->stats.finish_reason = "stop";
                req->finished = true;
                req->cv.notify_all();
                continue;
            }

            if (!batch_mode) {
                active_ = req;
            } else {
                req->prefix_hashes = hash_prompt_chunks(req->prompt);
                chosen_slot = choose_slot_locked(*req);
                slots_[static_cast<size_t>(chosen_slot)] = req;
                admitting_ = req;
                admitting_slot_ = chosen_slot;
                admitting_was_backfill_ = is_backfill;
                admitting_was_bwait_head_ = is_bwait_head;
                req->slot = chosen_slot;
                req->in_batch = false;
                req->admit_done_seen = false;
                const bool another_free = (find_free_slot_locked() >= 0);
                more_waiting = another_free && (!queue_.empty() || !bwait_queue_.empty());
            }
        }

        {
            std::lock_guard<std::mutex> rlk(req->mu);
            req->started = true;
        }

        const int max_new = std::max(1, req->sampling.max_tokens);
        const std::string skeys = build_sampling_keys(req->sampling);
        const bool has_emb = !req->sampling.embeddings_path.empty();
        std::string cmd;
        if (batch_mode) {
            const std::string more_s = more_waiting ? " more=1" : "";
            if (info_.text_prompt) {
                if (has_emb) {
                    cmd = "BGENIT " + std::to_string(chosen_slot) + " " + std::to_string(max_new) + skeys + more_s +
                          " " + req->sampling.embeddings_path + " " + std::to_string(req->prompt.size()) + "\n" +
                          req->prompt;
                } else {
                    cmd = "BGENT " + std::to_string(chosen_slot) + " " + std::to_string(max_new) + skeys + more_s +
                          " " + std::to_string(req->prompt.size()) + "\n" + req->prompt;
                }
            } else {
                cmd = std::string(has_emb ? "BGENI " : "BGEN ") + std::to_string(chosen_slot) + " " +
                      std::to_string(max_new) + skeys + more_s + " ";
                if (has_emb) cmd += req->sampling.embeddings_path + " ";
                for (size_t i = 0; i < req->prompt.size(); ++i) {
                    if (i > 0) cmd.push_back(',');
                    cmd += std::to_string(static_cast<unsigned char>(req->prompt[i]));
                }
                cmd.push_back('\n');
            }
        } else {
            if (info_.text_prompt) {
                if (has_emb) {
                    cmd = "GENIT " + std::to_string(max_new) + skeys + " " + req->sampling.embeddings_path + " " +
                          std::to_string(req->prompt.size()) + "\n" + req->prompt;
                } else {
                    cmd = "GENT " + std::to_string(max_new) + skeys + " " + std::to_string(req->prompt.size()) + "\n" +
                          req->prompt;
                }
            } else {
                cmd = std::string(has_emb ? "GENI " : "GEN ") + std::to_string(max_new) + skeys + " ";
                if (has_emb) cmd += req->sampling.embeddings_path + " ";
                for (size_t i = 0; i < req->prompt.size(); ++i) {
                    if (i > 0) cmd.push_back(',');
                    cmd += std::to_string(static_cast<unsigned char>(req->prompt[i]));
                }
                cmd.push_back('\n');
            }
        }

        bool wrote = false;
        {
            std::lock_guard<std::mutex> wlk(write_mu_);
            wrote = write_line_locked(cmd);
        }
        if (!wrote) {
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                if (!batch_mode) {
                    active_.reset();
                } else {
                    admitting_.reset();
                    if (chosen_slot >= 0 && static_cast<size_t>(chosen_slot) < slots_.size()) {
                        slots_[static_cast<size_t>(chosen_slot)].reset();
                    }
                    admitting_slot_ = -1;
                }
            }
            fail_request(req, "failed writing request to engine stdin");
            break;
        }
    }

    // Drain any remaining queued requests if engine shut down.
    std::vector<std::shared_ptr<PendingRequest>> leftover;
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        while (!queue_.empty()) {
            leftover.push_back(queue_.front());
            queue_.pop_front();
        }
        while (!bwait_queue_.empty()) {
            leftover.push_back(bwait_queue_.front().req);
            bwait_queue_.pop_front();
        }
    }
    for (auto& req : leftover) {
        fail_request(req, "engine stopped");
    }
}

EngineClient::SubmitStatus EngineClient::generate(
    const std::string& prompt_text, const SamplingConfig& sampling,
    const std::atomic<bool>& cancel_flag,
    const std::function<bool(const std::string& piece)>& on_piece,
    GenerateStats& out_stats, uint64_t req_id) {
    out_stats = {};
    if (!alive_.load() || !ready_.load() || asleep_.load()) return SubmitStatus::EngineDown;

    auto req = std::make_shared<PendingRequest>();
    req->id = req_id != 0 ? req_id : alloc_request_id();
    req->prompt = prompt_text;
    req->sampling = sampling;
    req->cancel = &cancel_flag;
    req->on_piece = on_piece;

    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        if (static_cast<int>(queue_.size() + bwait_queue_.size()) >= max_queued_) {
            return SubmitStatus::QueueFull;
        }
        queue_.push_back(req);
    }
    sched_cv_.notify_one();

    std::unique_lock<std::mutex> rlk(req->mu);
    req->cv.wait(rlk, [&] { return req->finished; });
    out_stats = req->stats;
    return SubmitStatus::Ok;
}

void pretok_addressed_atem(const char* text, size_t size, std::vector<size_t>& ends) {
    moengine::program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

void pretok_inst_bracket(const char* text, size_t size, std::vector<size_t>& ends) {
    moengine::program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

std::string find_vision_dir_arg(const std::vector<std::string>& args) {
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--vision-dir" && i + 1 < args.size()) return args[i + 1];
        if (args[i].rfind("--vision-dir=", 0) == 0) return args[i].substr(13);
    }
    return {};
}

}  // namespace moengine::program::serve_cpp
