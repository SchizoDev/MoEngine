// src/program/serve/request_parse.cpp - request parse operations.
#include "request.hpp"
#include "moengine/core/progress.hpp"
#include "../cli/tokens.hpp"
#include "logprobs.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace moengine::program::serve {

namespace {

bool parse_f32_strict(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* ep = nullptr;
    const float v = std::strtof(s.c_str(), &ep);
    if (errno == ERANGE || !ep || ep == s.c_str() || *ep != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

template <typename T>
bool parse_int_strict(const std::string& s, T& out) {
    if (s.empty()) return false;
    if constexpr (std::is_unsigned_v<T>) {
        if (s[0] == '-') return false;
    }
    T v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

bool parse_i64_strict(const std::string& s, int64_t& out) { return parse_int_strict(s, out); }
bool parse_i64_strict(const std::string& s, long long& out) { return parse_int_strict(s, out); }
bool parse_i32_strict(const std::string& s, int& out) { return parse_int_strict(s, out); }
bool parse_u64_strict(const std::string& s, uint64_t& out) { return parse_int_strict(s, out); }
bool parse_u64_strict(const std::string& s, unsigned long long& out) { return parse_int_strict(s, out); }

}  // namespace

Flow Request::parse() {
    runtime_.stop_req.store(false);   // a STOP that arrived between requests is stale
    runtime_.ram_stop.store(false);
    runtime_.err.clear();
    if (!parse_begin()) { std::printf("ERR %s\n", runtime_.err.c_str()); return Flow::error; }   // (batch windows swap the draft K/V)
    geni = runtime_.line.rfind("GENI ", 0) == 0;
    if (!geni && runtime_.line.rfind("GEN ", 0) != 0) {
        std::printf("ERR expected: GEN <max_new> <id,id,...>, GENI <max_new> <file> <id,id,...> or GENT <max_new> <nbytes> + text\n");
        return Flow::next;
    }
    const char* mn_start = runtime_.line.c_str() + (geni ? 5 : 4);
    while (*mn_start == ' ') ++mn_start;
    errno = 0;
    endp = nullptr;
    max_new = std::strtoll(mn_start, &endp, 10);
    if (errno == ERANGE || endp == mn_start || (*endp != ' ' && *endp != '\0') || max_new < 1) {
        std::printf("ERR bad request: max_new\n");
        return Flow::next;
    }
    // optional sampling keys between max_new and the ids: temperature=F, top_p=F, top_k=N, min_p=F,
    // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N (text requests
    // only).  Absent keys keep today's behavior: greedy, no penalties.
    req_temperature = 0.0f;
    req_top_p = 1.0f;
    req_top_k = 0;    // absent: no top-k limit (the whole vocabulary)
    req_seed = 0;
    req_seed_given = false;   // absent: a seed from the clock
    req_min_p = 0.0f;
    req_penalty_repeat = 1.0f;
    req_penalty_freq = 0.0f;
    req_penalty_present = 0.0f;
    req_penalty_last_n = 0;
    // the horde/koboldcpp filters (tfs/typical/top_a/xtc) and the temperature stage (dynatemp + smoothing):
    // every one off by default; dynatemp is off while dyna_low == dyna_high
    req_tfs = 0.0f;
    req_typical = 0.0f;
    req_top_a = 0.0f;
    req_xtc_prob = 0.0f;
    req_xtc_thresh = 0.1f;
    req_dyna_low = 0.0f;
    req_dyna_high = 0.0f;
    req_dyna_exp = 1.0f;
    req_smooth_factor = 0.0f;
    req_smooth_curve = 1.0f;
    req_bias_present = false;
    req_reply = -1;         // reply=N: the ids past the first N are the reply this request continues, the server's close tokens included
    req_gprompt = -1;       // gprompt=N: the first N ids are the prompt, the rest tokens the request has already generated
    // steer=<name> alpha=<milli> lora=<name> lscale=<milli>: the request's runtime modifier, by the names the
    // engine's steering bank and LoRA pool hold (absent: the stock model)
    req_steer_name.clear();
    req_lora_name.clear();
    req_steer_milli = 0;
    req_lora_milli = 1000;
    // ppl=K [ppl_t=T]: quality gate (moengine/program/ppl_gate.hpp) - chunk K of --ppl-base, the rest of
    // the chunk teacher-forced through verify windows of T tokens, every token committed
    req_ppl = -1;
    req_ppl_t = 3;
    // score=N [score_top=K]: the ids are a token stream scored from position N on (moengine/program/ppl_gate.hpp)
    req_score = -1;
    req_score_top = 20;
    req_logprobs = -1;   // logprobs=K (0..20): each sent pick's log probability and the row's K likeliest tokens
    req_clip = 0;   // clip=1 (GENT): max_new is a cap, cut to the room the context leaves after the prompt
    if (endp != nullptr) {   // GENI takes the same keys (image requests were always greedy); its
                             // embedding file path is the first token without an =
        for (;;) {
            while (*endp == ' ') ++endp;
            const char* start = endp;
            while (*endp != '\0' && *endp != ' ') ++endp;
            if (endp == start) break;
            const std::string tok(start, (size_t) (endp - start));
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
            const std::string key = tok.substr(0, eq);
            const std::string val = tok.substr(eq + 1);
            auto bad_num = [&]() -> Flow {
                std::printf("ERR sampling %s: invalid number '%s'\n", key.c_str(), val.c_str());
                return Flow::next;
            };
            if (key == "logit_bias") { req_bias_text = val; req_bias_present = true; }
            else if (key == "grammar") req_grammar_text = val;
            else if (key == "reply") { if (!parse_i64_strict(val, req_reply)) return bad_num(); }
            else if (key == "gprompt") { if (!parse_i64_strict(val, req_gprompt)) return bad_num(); }
            else if (key == "steer") req_steer_name = val;
            else if (key == "lora") req_lora_name = val;
            else if (key == "alpha") { if (!parse_i32_strict(val, req_steer_milli)) return bad_num(); }
            else if (key == "lscale") { if (!parse_i32_strict(val, req_lora_milli)) return bad_num(); }
            else if (key == "temperature") { if (!parse_f32_strict(val, req_temperature)) return bad_num(); }
            else if (key == "top_p") { if (!parse_f32_strict(val, req_top_p)) return bad_num(); }
            else if (key == "top_k") { if (!parse_i32_strict(val, req_top_k)) return bad_num(); }
            else if (key == "min_p") { if (!parse_f32_strict(val, req_min_p)) return bad_num(); }
            else if (key == "penalty_last_n") { if (!parse_i32_strict(val, req_penalty_last_n)) return bad_num(); }
            else if (key == "penalty_repeat") { if (!parse_f32_strict(val, req_penalty_repeat)) return bad_num(); }
            else if (key == "penalty_freq") { if (!parse_f32_strict(val, req_penalty_freq)) return bad_num(); }
            else if (key == "penalty_present") { if (!parse_f32_strict(val, req_penalty_present)) return bad_num(); }
            else if (key == "tfs") { if (!parse_f32_strict(val, req_tfs)) return bad_num(); }
            else if (key == "typ") { if (!parse_f32_strict(val, req_typical)) return bad_num(); }
            else if (key == "top_a") { if (!parse_f32_strict(val, req_top_a)) return bad_num(); }
            else if (key == "xtc_p") { if (!parse_f32_strict(val, req_xtc_prob)) return bad_num(); }
            else if (key == "xtc_t") { if (!parse_f32_strict(val, req_xtc_thresh)) return bad_num(); }
            else if (key == "dyna_lo") { if (!parse_f32_strict(val, req_dyna_low)) return bad_num(); }
            else if (key == "dyna_hi") { if (!parse_f32_strict(val, req_dyna_high)) return bad_num(); }
            else if (key == "dyna_exp") { if (!parse_f32_strict(val, req_dyna_exp)) return bad_num(); }
            else if (key == "sm_f") { if (!parse_f32_strict(val, req_smooth_factor)) return bad_num(); }
            else if (key == "sm_c") { if (!parse_f32_strict(val, req_smooth_curve)) return bad_num(); }
            else if (key == "seed") { if (!parse_u64_strict(val, req_seed)) return bad_num(); req_seed_given = true; }
            else if (key == "relax") {
                std::printf("ERR sampling relax: not supported\n");
                return Flow::next;
            }
            else if (key == "logprobs") { if (!parse_i32_strict(val, req_logprobs)) return bad_num(); }
            else if (key == "clip") { if (!parse_i32_strict(val, req_clip)) return bad_num(); }
            else if (key == "ppl") { if (!parse_i32_strict(val, req_ppl)) return bad_num(); }
            else if (key == "ppl_t") { if (!parse_i32_strict(val, req_ppl_t)) return bad_num(); }
            else if (key == "score") { if (!parse_i64_strict(val, req_score)) return bad_num(); }
            else if (key == "score_top") { if (!parse_i32_strict(val, req_score_top)) return bad_num(); }
            else {
                moengine::log::warn("moengine serve", "ignoring unknown request option: %s", key.c_str());
            }
        }
    }

    // a sampling value out of range is refused, never changed (the server refuses it first: config.checked_sampling)
    const char* bad = nullptr;
    if (!std::isfinite(req_temperature) || req_temperature < 0.0f) bad = "temperature: a number >= 0";
    else if (!(req_top_p > 0.0f && req_top_p <= 1.0f)) bad = "top_p: 0 < top_p <= 1";
    else if (req_top_k < -1) bad = "top_k: an integer >= 0 (0 or -1 = off)";
    else if (!(req_min_p >= 0.0f && req_min_p <= 1.0f)) bad = "min_p: 0 <= min_p <= 1";
    else if (req_penalty_last_n < 0 || req_penalty_last_n > runtime_.kPenaltyWindowCap)
        bad = "penalty_last_n: 0 to the engine's penalty window (4096)";
    else if (!std::isfinite(req_penalty_repeat) || req_penalty_repeat <= 0.0f) bad = "penalty_repeat: a number > 0";
    else if (!std::isfinite(req_penalty_freq) || !std::isfinite(req_penalty_present))
        bad = "penalty_freq, penalty_present: numbers";
    else if (!std::isfinite(req_tfs) || req_tfs < 0.0f || req_tfs > 1.0f) bad = "tfs: 0 <= tfs <= 1 (0 or 1 = off)";
    else if (!std::isfinite(req_typical) || req_typical < 0.0f || req_typical > 1.0f)
        bad = "typ: 0 <= typical <= 1 (0 or 1 = off)";
    else if (!std::isfinite(req_top_a) || req_top_a < 0.0f || req_top_a > 1.0f) bad = "top_a: 0 <= top_a <= 1";
    else if (!std::isfinite(req_xtc_prob) || req_xtc_prob < 0.0f || req_xtc_prob > 1.0f)
        bad = "xtc_p: 0 <= xtc_p <= 1";
    else if (!std::isfinite(req_xtc_thresh) || req_xtc_thresh < 0.0f || req_xtc_thresh > 0.5f)
        bad = "xtc_t: 0 <= xtc_t <= 0.5";
    else if (!std::isfinite(req_dyna_low) || !std::isfinite(req_dyna_high) || req_dyna_low < 0.0f || req_dyna_high < 0.0f)
        bad = "dyna_lo, dyna_hi: numbers >= 0";
    else if (!std::isfinite(req_dyna_exp) || req_dyna_exp < 0.0f) bad = "dyna_exp: a number >= 0";
    else if (!std::isfinite(req_smooth_factor) || req_smooth_factor < 0.0f) bad = "sm_f: a number >= 0";
    else if (!std::isfinite(req_smooth_curve)) bad = "sm_c: a number";
    else if (!runtime_.o.more_samplers &&
             ((req_tfs > 0.0f && req_tfs < 1.0f) || (req_typical > 0.0f && req_typical < 1.0f) || req_top_a > 0.0f ||
              req_xtc_prob > 0.0f || req_dyna_low != req_dyna_high || req_smooth_factor > 0.0f))
        bad = "tfs, typ, top_a, xtc_p, dyna_*, sm_f: start the engine with --more-samplers on";
    else if ((req_tfs > 0.0f && req_tfs < 1.0f) || (req_typical > 0.0f && req_typical < 1.0f) || req_top_a > 0.0f ||
             req_xtc_prob > 0.0f) {
        // the list filters run on the top_k survivors (koboldcpp's chain applies them after top_k too); the
        // wide path (top_k off or over 64) does not carry them
        if (req_top_k <= 0 || req_top_k > moengine::kernels::kSamplerNarrowMax)
            bad = "tfs, typ, top_a, xtc_p: the list filters need top_k 1..64";
    } else if (req_dyna_low != req_dyna_high || req_smooth_factor > 0.0f) {
        // dynatemp and smoothing reshape the list the pick softmaxes; the engine implements them on the
        // narrow path only (the same list scope), so they are refused on the wide path too
        if (req_top_k <= 0 || req_top_k > moengine::kernels::kSamplerNarrowMax)
            bad = "dyna_lo/dyna_hi, sm_f: the dynamic temperature needs top_k 1..64";
    }
    else if (req_dyna_low > req_dyna_high) bad = "dyna_lo/dyna_hi: dyna_lo must be <= dyna_hi";
    else if (req_ppl_t < 0) bad = "ppl_t: an integer >= 0";
    else if (req_score_top < 0) bad = "score_top: an integer >= 0";
    else if (req_logprobs < -1 || req_logprobs > kMaxTopLogprobs) bad = "logprobs: 0 to 20 alternatives";
    if (bad != nullptr) {
        std::printf("ERR sampling %s\n", bad);
        return Flow::next;
    }

    // The request's modifier: a name the engine holds resolves to its slot id, and the ids + strengths are the
    // cache identity every parked conversation, checkpoint, K/V page and DeltaNet snapshot is keyed under.  A name
    // the engine does not hold is refused here: serving it as the base model would answer a different model's
    // request, and sharing its state would corrupt both.
    req_modifier = {};
    if (!req_steer_name.empty() || req_steer_milli != 0) {
        if (!(req_steer_milli >= -4000 && req_steer_milli <= 4000)) bad = "alpha: -4 to 4";
        else if (req_steer_name.empty()) bad = "alpha: a strength needs a steering profile (steer=NAME)";
        else if (const int32_t id = runtime_.steering.find_id(req_steer_name); id < 0) {
            std::printf("ERR steer: no steering profile '%s' on this engine (%zu loaded)\n", req_steer_name.c_str(),
                        runtime_.steering.count());
            return Flow::next;
        } else {
            req_modifier.steer_id = id;
            req_modifier.steer_alpha = (float) req_steer_milli / 1000.0f;
            if (const moengine::core::SteeringVectorSet* set = runtime_.steering.get(id)) {
                req_modifier.flags |= set->mode & (moengine::core::kSteerProjectOut | moengine::core::kSteerAdditive);
            }
        }
    }
    if (bad == nullptr && (!req_lora_name.empty() || req_lora_milli != 1000)) {
        if (!(req_lora_milli >= 0 && req_lora_milli <= 4000)) bad = "lscale: 0 to 4";
        else if (req_lora_name.empty()) bad = "lscale: a scale needs an adapter (lora=NAME)";
        else if (const int32_t id = runtime_.loras.find_id(req_lora_name); id < 0) {
            std::printf("ERR lora: no LoRA adapter '%s' on this engine (%zu loaded)\n", req_lora_name.c_str(),
                        runtime_.loras.adapter_count());
            return Flow::next;
        } else {
            req_modifier.lora_id = id;
        }
    }
    if (bad != nullptr) {
        std::printf("ERR modifier %s\n", bad);
        return Flow::next;
    }

    if (req_bias_present) {
        std::string bias_error;
        const bool slots_ok = runtime_.o.batch <= 0 || runtime_.slot_logit_bias();
        if (!slots_ok) bias_error = "continuous batching is not supported";
        const bool ok = slots_ok && moengine::core::parse_logit_bias(req_bias_text, (int) runtime_.n_vocab, req_bias, bias_error);
        if (!ok) { std::printf("ERR logit_bias: %s\n", bias_error.c_str()); return Flow::next; }
    }

    if (geni && endp != nullptr) {
        while (*endp == ' ') ++endp;
        char* gap = std::strchr(endp, ' ');
        if (gap != nullptr) { emb_path.assign(endp, (size_t) (gap - endp)); endp = gap; }
    }

    ids_ok = false;
    from_text = false;   // the ids came from a GENT request's text
    if (endp != nullptr) {
        while (*endp == ' ') ++endp;
        if (*endp == '@') {
            errno = 0;
            char* after = nullptr;
            const unsigned long long seq = std::strtoull(endp + 1, &after, 10);
            if (errno != 0 || after == endp + 1 || (*after != '\0' && *after != ' ')) {
                pe = "bad tokenized prompt handle";
            } else {
                std::lock_guard<std::mutex> lk(runtime_.gent_mu);
                const auto it = runtime_.gent_ids.find((uint64_t) seq);
                if (it != runtime_.gent_ids.end()) {
                    ids.assign(it->second.begin(), it->second.end());
                    runtime_.gent_ids.erase(it);
                    ids_ok = from_text = true;
                } else {
                    pe = "the tokenized prompt is gone";
                }
            }
        } else if (*endp == '#') {   // a prompt held by handle, then the ids this request adds after it
            errno = 0;
            char* after = nullptr;
            const unsigned long long h = std::strtoull(endp + 1, &after, 10);
            if (errno != 0 || after == endp + 1 || (*after != '\0' && *after != '+')) {
                pe = "bad held prompt handle";
            } else {
                bool leased = false;
                {
                    std::lock_guard<std::mutex> lk(runtime_.gent_mu);
                    const auto it = runtime_.prompts.find((uint64_t) h);
                    if (it == runtime_.prompts.end()) {
                        pe = "the held prompt is gone";
                    } else {
                        ++it->second.refs;
                        leased = true;
                        ids.assign(it->second.ids.begin(), it->second.ids.end());
                        std::vector<int64_t> more;
                        ids_ok = *after != '+' || cli::parse_i64_list(after + 1, more, pe);
                        // what follows the held prompt is the reply so far, unless reply=N says it began earlier (the held
                        // prompt of a pass after a thinking budget holds the reply before the pass)
                        if (!more.empty() && req_reply < 0) req_reply = (int64_t) it->second.ids.size();
                        ids.insert(ids.end(), more.begin(), more.end());
                    }
                }
                if (leased) runtime_.release_prompt((uint64_t) h);
            }
        } else {
            ids_ok = cli::parse_i64_list(endp, ids, pe);
        }
    }
    if (max_new < 1 || endp == nullptr || (geni && emb_path.empty()) || !ids_ok || ids.empty()) {
        const char* why = !pe.empty() ? pe.c_str() : (max_new >= 1 && ids_ok && ids.empty() ? "prompt is empty" : "max_new");
        std::printf("ERR bad request: %s\n", why);
        return Flow::next;
    }
    n = (int64_t) ids.size();

    if (!req_grammar_text.empty() && runtime_.grammar_vocab) {
        std::string gerr;
        gguard = std::make_unique<moengine::program::grammar::Guard>(*runtime_.grammar_vocab);
        const size_t gp = req_gprompt > 0 && (size_t) req_gprompt < ids.size() ? (size_t) req_gprompt : ids.size();
        if (!gguard->begin(req_grammar_text, ids.data(), gp, gerr)) gguard.reset();
        else if (gp < ids.size() && gguard->on()) {
            std::vector<int32_t> done;
            done.reserve(ids.size() - gp);
            bool oor = false;
            for (size_t i = gp; i < ids.size(); ++i) {
                if (ids[i] < 0 || ids[i] >= runtime_.n_vocab) { oor = true; break; }
                done.push_back((int32_t) ids[i]);
            }
            if (oor) {
                std::printf("ERR a token id is outside the vocabulary\n");
                runtime_.admit_slot = -1;
                return Flow::next;
            }
            constexpr int kScanChunk = 4096;
            bool bad = false;
            for (int off = 0; off < (int) done.size(); off += kScanChunk) {
                const int n_chunk = (std::min)(kScanChunk, (int) done.size() - off);
                if (gguard->scan(done.data() + off, n_chunk, 0) >= 0) {
                    bad = true;
                    break;
                }
                moengine::core::progress_beat();
            }
            if (bad) {
                gerr = "the tokens already generated do not satisfy the grammar";
                gguard.reset();
            }
        }
        else if (!gguard->on()) gguard.reset();
        if (!gerr.empty()) { std::printf("ERR grammar: %s\n", gerr.c_str()); return Flow::next; }
    } else if (!req_grammar_text.empty()) {
        moengine::log::warn("moengine grammar", "the request has a grammar but this engine runs with --grammar off; ignored");
    }

    grammar_resamples = 0;
    grammar_dead = false;
    runtime_.req_imgs.clear();
    if (geni && !runtime_.o.vision) { std::printf("ERR this engine was started without --vision or --vision-external\n"); return Flow::next; }

    return Flow::proceed;
}

}  // namespace moengine::program::serve
