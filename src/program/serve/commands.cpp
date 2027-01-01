// src/program/serve/commands.cpp - scheduling and protocol command dispatch.
#include "state.hpp"
#include "trace_reply.hpp"
#include "../cli/tokens.hpp"

#include <cerrno>
#include <charconv>

namespace moengine::program::serve {

namespace {
// the busy clock runs while a request or a batch window does
struct BusyClock {
    double& total;
    bool& on;
    Clock::time_point t0;
    BusyClock(double& total_, bool& on_, Clock::time_point& from) : total(total_), on(on_), t0(Clock::now()) {
        from = t0;
        on = true;
    }
    ~BusyClock() {
        total += std::chrono::duration<double>(Clock::now() - t0).count();
        on = false;
    }
};

// arms the stall watchdog over a request, batch window, or heavy idle GPU/disk command
struct BusyScope {
    bool prev;
    explicit BusyScope(const char* where = "request") : prev(moengine::core::progress().busy.load()) {
        moengine::core::progress_beat();
        moengine::core::progress_at(where);
        moengine::core::progress().busy.store(true);
    }
    ~BusyScope() {
        moengine::core::progress().busy.store(prev);
        if (!prev) moengine::core::progress_at("idle");
    }
};

// if a rejected SGEN/BGEN line carried a GENT `@<seq>` token handle, drop it so gent_ids never leaks
void drop_gent_ref(Runtime& rt, const char* tail) {
    if (tail == nullptr) return;
    const char* p = tail;
    while (*p != '\0') {
        while (*p == ' ') ++p;
        if (*p == '\0') break;
        const char* tok = p;
        while (*p != '\0' && *p != ' ') ++p;
        if (*tok == '@' && p > tok + 1) {
            errno = 0;
            char* end = nullptr;
            const unsigned long long seq = std::strtoull(tok + 1, &end, 10);
            if (errno == 0 && end == p) {
                std::lock_guard<std::mutex> lk(rt.gent_mu);
                rt.gent_ids.erase((uint64_t) seq);
                return;
            }
        }
    }
}
}  // namespace

uint64_t fnv1a(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

std::vector<ImgKey> Runtime::imgs_below(const std::vector<ImgKey>& all, int64_t L) {
    std::vector<ImgKey> v;
    for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
    return v;
}

bool Runtime::batch_on() { for (const BSlot& b : bs) if (b.active) return true; return false; }

void Runtime::gaps_flush() {
    flush_prompt_replies();
    trace_reply(false);   // a TRACE whose dump ended between the windows is answered here
    for (const std::string& l : gaps.take_lines()) moengine::log::raw_text(l);
    const Clock::time_point now = Clock::now();
    if (stats.on && gaps.xgap_due(now)) {
        std::fputs(gaps.xgap_line(now, gap_start, decode_busy_s, decode_tokens).c_str(), stdout);
        std::fflush(stdout);
    }
}

void Runtime::trace_reply(bool wait) {
    auto& rec = moengine::core::trace::Recorder::get();
    using moengine::core::trace::DumpState;
    if (const uint64_t g = trace_gap_ticket_.load()) {   // a finished gap dump is said in the log, never as a TRACE
        std::string gpath, gerr;
        const DumpState gs = rec.take_result(g, gpath, gerr);
        if (gs != DumpState::pending) {   // a result dropped from the recorder's kept ones cannot come either
            trace_gap_ticket_.store(0);
            if (gs == DumpState::done) {
                if (gerr.empty()) moengine::log::warn("moengine trace", "dump %s", gpath.c_str());
                else moengine::log::warn("moengine trace", "dump failed: %s", gerr.c_str());
            } else moengine::log::warn("moengine trace", "dump failed: the result is gone");
        }
    }
    const int st = trace_state_.load();
    std::string path, e;
    bool have = false, timed_out = false, gone = false;
    if (st == 1) {
        const uint64_t t = trace_ticket_.load();
        DumpState ds = rec.take_result(t, path, e);
        if (wait) {   // the command waits for its dump: 20 ms polls, 10 s at most
            for (int i = 0; ds == DumpState::pending && i < 500; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                ds = rec.take_result(t, path, e);
            }
        }
        have = ds == DumpState::done;
        gone = ds == DumpState::gone;
        timed_out = wait && ds == DumpState::pending;
    }
    const std::string out = trace_reply_line(st, have, path, e, timed_out, gone);
    if (out.empty()) return;   // nothing outstanding, or the dump is still being written: a later call answers
    // the ticket first, then the state, both before the print: the reader only asks while the state reads 0, and
    // it writes its ticket before state 1 - so once the state here is 0, a new TRACE's ticket and state are
    // written after it and no store on this path can clear them or drop the new request's answer
    trace_ticket_.store(0);   // this TRACE is over; a timed-out dump's late result ages out in the recorder's 8
    trace_state_.store(0);
    std::printf("%s\n", out.c_str());
    std::fflush(stdout);
}

void Runtime::trace_on_gap(const WindowRecord& rec) {
    const double bar = moengine::core::diagnostics().trace_gap_ms;
    if (rec.excluded || !(bar > 0) || !(rec.gap_ms >= bar)) return;   // cold windows (expert loads) never dump
    auto& r = moengine::core::trace::Recorder::get();
    if (!r.running() || trace_state_.load() != 0 || trace_gap_ticket_.load() != 0) return;
    // the once-a-minute limit: the loser of this race skips
    const int64_t now_ms = (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                               Clock::now().time_since_epoch()).count();
    int64_t last = trace_gap_ms_at_.load();
    if (last != INT64_MIN && now_ms - last < 60000) return;
    if (!trace_gap_ms_at_.compare_exchange_strong(last, now_ms)) return;
    if (const uint64_t t = r.request_dump("gap")) trace_gap_ticket_.store(t);   // trace_reply says it in the log
}

void Runtime::stats_tick(bool force) {
    gaps_flush();   // after every solo window and every batch round, never inside one
    if (!stats.due(Clock::now(), force)) return;
    std::string out = stats.slot_lines();
    int64_t total = 0;
    std::vector<uint8_t> homes;
    std::vector<uint32_t> routed;
    if (expert_map(total, homes, routed)) out += ConsoleStats::map_line(total, homes, routed);
    std::string cards;
    for (const CardFacts& c : card_facts()) {
        char bus[32] = {}, gbps[32] = "-";
        if (cudaDeviceGetPCIBusId(bus, sizeof bus, c.device) != cudaSuccess) continue;
        if (c.h2d_gbps > 0) std::snprintf(gbps, sizeof gbps, "%.1f", c.h2d_gbps);
        cards += (cards.empty() ? "" : ";") + std::string(bus) + "/" + std::to_string(c.expert_slots) + "/" + gbps + "/" +
                 std::to_string(c.expert_bytes >> 20) + "/" + (c.kv_bytes >= 0 ? std::to_string(c.kv_bytes >> 20) : "-");
    }
    if (!cards.empty() && cards != cards_sent_) {
        cards_sent_ = cards;
        out += "INFO cards=" + cards + "\n";
    }
    if (out.empty()) return;
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
}

Flow Runtime::dispatch() {
    if (batch_on()) {
        // another admission is on its way: its lines come before the next round (bounded, should the request go away)
        int hold_r = 0;
        if (admit_hold) hold_r = next_line_within(line, kAdmitHoldMs);
        if (hold_r < 0) {
            if (!drain_split_pipeline()) return Flow::error;
            moengine::log::info("moengine serve", "input pipe closed");
            return Flow::quit;
        }
        bool held = hold_r == 1;
        if (held && line == "TRACE") {   // a TRACE is not the awaited admission: it is answered here (no wait,
            trace_reply(false);          // the slots decode; gaps_flush answers the dump once it ends) and the
            held = false;                // hold ends as if no line had come
        }
        admit_hold = admit_hold && held;
        if (!held && !try_next_line(line)) {
            if (stdin_lost.load()) {
                if (!drain_split_pipeline()) return Flow::error;
                moengine::log::info("moengine serve", "input pipe closed");
                return Flow::quit;
            }
            const BusyScope busy_scope("batch window");
            const BusyClock busy(busy_s, busy_on, busy_from);
            const size_t active = (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; });
            if (!next_batch_window()) return Flow::error;
            // a slot that ended its request has its last figures out with its BDONE
            stats_tick(active != (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; }));
            if (!batch_on()) stats_peer_slots();
            return Flow::next;
        }
        if (!drain_split_pipeline()) return Flow::error;
    } else {
        flush_prompt_replies();
        if (trace_state_.load() != 0) trace_reply(true);   // a TRACE taken while slots decoded, its dump not
                                                           // finished then: idle now, so wait for it here
        round_end_ = {};   // idle: the gap from here to a later first round is not command work
        if (!asleep_) kv_ceiling_note();   // between requests too: the free VRAM also moves without the KV
        // idle: once no line has come for a second (a client's next turn usually comes sooner), what a crash would
        // lose goes to disk, then the idle conversations whose time is up leave VRAM, one at a time while no line
        // waits. Skip while asleep: the CUDA context is checkpoint-locked until WAKE, so any GPU call would block
        // until the stall watchdog kills the sleeping engine.
        bool got = false, parking = true;
        std::string pe;
        while (!got && !asleep_ && (disk.enabled() || parking || vision_idle_pending())) {
            const int r = next_line_within(line, 1000);
            if (r < 0) { moengine::log::info("moengine serve", "input pipe closed"); return Flow::quit; }
            got = r == 1;
            while (!got && !(got = try_next_line(line)) && disk.enabled()) {
                const BusyScope busy_scope("spill to disk");
                if (spill_to_disk(false, 1) == 0) break;
            }
            if (got) break;
            if (parking || vision_idle_pending()) {
                const BusyScope busy_scope("park idle");
                parking = park_idle_engine(pe);
            }
            if (!pe.empty()) { std::printf("ERR %s\n", pe.c_str()); return Flow::error; }
            if (!parking && !vision_idle_pending()) break;
        }
        if (!got && !next_line(line)) { moengine::log::info("moengine serve", "input pipe closed"); return Flow::quit; }
    }
    // the slots: BSTOP <slot> ends that slot at its next batch window; BGEN <slot> <max_new> ... reads the
    // request's prompt and first token as a GEN 1, then continues it in that slot
    if (line.rfind("BSTOP ", 0) == 0) {
        const char* s = line.c_str() + 6;
        while (*s == ' ') ++s;
        errno = 0;
        char* end = nullptr;
        const long b = std::strtol(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0' || b < 0 || b >= (long) bs.size()) {
            std::printf("ERR BSTOP: bad slot\n");
            std::fflush(stdout);
            return Flow::next;
        }
        bs[(size_t) b].stop = true;
        return Flow::next;
    }
    if (line.rfind("BYIELD", 0) == 0) return Flow::next;   // for a prompt read that has ended meanwhile
    if (line.rfind("ENC ", 0) == 0 || line.rfind("ENCV ", 0) == 0) {   // the in-engine encoder, between requests and windows
        if (asleep_) {
            std::printf("ERR ENC: engine is asleep; send WAKE first\n");
            std::fflush(stdout);
            return Flow::next;
        }
        enc_command(line);
        return Flow::next;
    }
    if (line.rfind("PROBE", 0) == 0) {   // between requests, not a request (the engine's out-of-band commands)
        std::string perr;
        if (asleep_) perr = "PROBE: engine is asleep; send WAKE first";
        else if (batch_on()) perr = "PROBE: not while batch slots are decoding";
        else probe_command(line, perr);
        if (!perr.empty()) std::printf("ERR %s\n", perr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("VRAM", 0) == 0) {   // between requests, not a request
        std::string verr;
        if (asleep_) verr = "VRAM: engine is asleep; send WAKE first";
        else if (batch_on()) verr = "VRAM: not while batch slots are decoding";
        else {
            const BusyScope busy_scope("vram");
            vram_command(line, verr, false);
        }
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        if (!asleep_) stats_tick(true);   // the cards' expert slots moved
        return Flow::next;
    }
    if (line == "CACHE CLEAR") {   // between requests: the conversation cache's RAM tiers are emptied, nothing to disk
        if (asleep_) {
            std::printf("ERR CACHE CLEAR: engine is asleep; send WAKE first\n");
        } else if (batch_on()) {
            std::printf("ERR CACHE CLEAR: not while batch slots are decoding\n");
        } else {
            const BusyScope busy_scope("cache-clear");
            clear_conversation_cache();
        }
        std::fflush(stdout);
        return Flow::next;
    }
    if (line == "CACHE TRIM" || line.rfind("CACHE TRIM ", 0) == 0) {
        if (asleep_) {
            std::printf("ERR CACHE TRIM: engine is asleep; send WAKE first\n");
        } else if (batch_on()) {
            std::printf("ERR CACHE TRIM: not while batch slots are decoding\n");
        } else {
            std::string arg = line.size() > 11 ? line.substr(11) : "";
            const size_t first = arg.find_first_not_of(" \t");
            const size_t last = arg.find_last_not_of(" \t");
            arg = first == std::string::npos ? "" : arg.substr(first, last - first + 1);
            uint64_t target_mib = 0;
            const auto res = std::from_chars(arg.data(), arg.data() + arg.size(), target_mib);
            if (arg.empty() || res.ec != std::errc{} || res.ptr != arg.data() + arg.size()) {
                std::printf("ERR CACHE TRIM: needs a nonnegative MiB integer\n");
            } else {
                const BusyScope busy_scope("cache-trim");
                trim_conversation_cache(target_mib);
            }
        }
        std::fflush(stdout);
        return Flow::next;
    }
    if (line == "CACHE BUDGET" || line.rfind("CACHE BUDGET ", 0) == 0 ||
        line == "RAM_BUDGET" || line.rfind("RAM_BUDGET ", 0) == 0) {
        const bool is_ram_budget = line.rfind("RAM_BUDGET", 0) == 0;
        const char* const verb = is_ram_budget ? "RAM_BUDGET" : "CACHE BUDGET";
        if (asleep_) {
            std::printf("ERR %s: engine is asleep; send WAKE first\n", verb);
        } else if (batch_on()) {
            std::printf("ERR %s: not while batch slots are decoding\n", verb);
        } else {
            const size_t prefix_len = is_ram_budget ? 11 : 13;
            std::string arg = line.size() > prefix_len ? line.substr(prefix_len) : "";
            const size_t first = arg.find_first_not_of(" \t");
            const size_t last = arg.find_last_not_of(" \t");
            arg = first == std::string::npos ? "" : arg.substr(first, last - first + 1);
            uint64_t target_mib = 0;
            const auto res = std::from_chars(arg.data(), arg.data() + arg.size(), target_mib);
            if (arg.empty() || res.ec != std::errc{} || res.ptr != arg.data() + arg.size()) {
                std::printf("ERR %s: needs a nonnegative MiB integer\n", verb);
            } else {
                const BusyScope busy_scope("cache-budget");
                set_conversation_cache_budget(target_mib);
            }
        }
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("LEND_VRAM", 0) == 0 || line.rfind("RECLAIM_VRAM", 0) == 0 || line.rfind("CACHE_INVENTORY", 0) == 0 ||
        line.rfind("TRIM_CACHE", 0) == 0) {   // progressive shedding, between requests
        std::string rerr, reply;
        if (asleep_) rerr = "residency command: engine is asleep; send WAKE first";
        else if (batch_on()) rerr = "a residency command is not for while batch slots are decoding";
        else {
            const BusyScope busy_scope("residency");
            if (!residency_command(line, rerr, &reply) && rerr.empty()) rerr = "the residency command failed";
        }
        if (!rerr.empty()) std::printf("ERR %s\n", rerr.c_str());
        else if (!reply.empty()) {
            std::fputs(reply.c_str(), stdout);
            std::fflush(stdout);
        }
        if (!asleep_) stats_tick(true);   // the cards' expert slots moved
        return Flow::next;
    }
    if (line == "TRACE") {   // a flight-recorder dump on request, at any time (the reader thread set the state)
        // only an idle engine waits here: a wait while slots decode would make every active slot's gap as long
        // as the dump write, and its rounds run on this thread; gaps_flush after a later window answers instead.
        // No-op when a gaps_flush answered it already.
        trace_reply(!batch_on());
        return Flow::next;
    }
    // SLEEP [ram_keep_mib] / WAKE, between requests: the expert cache gives its VRAM back down to its smallest size
    // (optionally shedding cold RAM experts above `ram_keep_mib` back to the OS with zero disk writes), so the process
    // can be suspended while keeping its conversation cache and hottest experts in RAM; WAKE restores any shed RAM
    // experts from the read-only pack file and refills the VRAM cache.  Reply: a VRAM line.
    if (line == "SLEEP" || line.rfind("SLEEP ", 0) == 0 || line == "WAKE") {
        std::string verr;
        const bool down = line[0] == 'S';
        int64_t ram_keep_mib = -1;
        if (down && line.size() > 6) {
            const char* arg = line.c_str() + 6;
            while (*arg == ' ') ++arg;
            if (*arg != '\0') {
                errno = 0;
                char* end = nullptr;
                const long long v = std::strtoll(arg, &end, 10);
                if (errno == ERANGE || end == arg || *end != '\0' || v < 0) verr = "SLEEP: expected non-negative MiB";
                else ram_keep_mib = (int64_t) v;
            }
        }
        if (verr.empty()) {
            if (down && asleep_) {
                verr = "SLEEP: engine is already asleep";
            } else if (!down && !asleep_) {
                verr = "WAKE: engine is already awake";
            } else if (batch_on()) {
                verr = std::string(down ? "SLEEP" : "WAKE") + ": not while batch slots are decoding";
            } else {
                const BusyScope busy_scope(down ? "sleep" : "wake");
                sleep_command_ram(down, ram_keep_mib, verr);
            }
        }
        // asleep, the driver holds the engine's GPU state in RAM until the wake: the RAM guard judges no reading
        // then (no shed, no admission wait from it), and judges a fresh one at the wake
        if (down && verr.empty()) {
            asleep_ = true;
            moengine::platform::ram_guard_pause(true);
        } else if (!down && verr.empty()) {
            asleep_ = false;
            moengine::platform::ram_guard_pause(false);
        }
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        // Never touch CUDA (via stats_tick) after SLEEP has emitted its VRAM reply and before WAKE completes,
        // because the parent immediately locks/checkpoints the CUDA context on receiving the VRAM reply (#293).
        if (!asleep_) stats_tick(true);
        return Flow::next;
    }
    // SWITCH_TRANSFORM <json>: in-place runtime switch between base and :fast transform modes (and optional --spec)
    // between requests without unloading the child process or host expert arena.
    if (line == "SWITCH_TRANSFORM" || line.rfind("SWITCH_TRANSFORM ", 0) == 0) {
        std::string serr;
        std::string sreply;
        if (asleep_) {
            serr = "SWITCH_TRANSFORM: engine is asleep; send WAKE first";
        } else if (batch_on()) {
            serr = "SWITCH_TRANSFORM: not while batch slots are decoding";
        } else {
            const std::string payload = line.size() > 17 ? line.substr(17) : "{}";
            const BusyScope busy_scope("switch_transform");
            (void) switch_transform_command(payload, sreply, serr);
        }
        if (!serr.empty()) {
            std::printf("ERR %s\n", serr.c_str());
        } else {
            std::fputs(sreply.c_str(), stdout);
        }
        std::fflush(stdout);
        return Flow::next;
    }
    if (line == "STATS") {   // the server's console: XSLOT and XMAP lines from now on (console_stats.hpp)
        if (asleep_) {
            std::printf("ERR STATS: engine is asleep; send WAKE first\n");
            std::fflush(stdout);
            return Flow::next;
        }
        stats.on = true;
        stats_tick(true);
        if (!batch_on()) stats_peer_slots();
        return Flow::next;
    }
    if (line.rfind("PMATCH ", 0) == 0 || line.rfind("PFREE ", 0) == 0) {   // a prompt held by handle, between requests and windows
        if (asleep_) {
            std::printf("ERR PMATCH/PFREE: engine is asleep; send WAKE first\n");
            std::fflush(stdout);
            return Flow::next;
        }
        prompt_command(line);
        return Flow::next;
    }
    if (line.rfind("ERR_GENT ", 0) == 0) {
        std::printf("ERR %s\n", line.c_str() + 9);
        std::fflush(stdout);
        return Flow::next;
    }
    if (line == "QUIT") return Flow::quit;
    admit_slot = -1;
    solo_slot = -1;
    if (line.rfind("SGEN ", 0) == 0 || line.rfind("SGENI ", 0) == 0) {   // SGEN <slot> <max_new> ...: a GEN in that slot
        const bool simg = line.rfind("SGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (simg ? 6 : 5), &e1, 10);
        if (!slot0_solo() || bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || e1 == line.c_str() + (simg ? 6 : 5)) {
            drop_gent_ref(*this, e1);
            std::printf("ERR SGEN: no such free slot or slot 0 is not the solo session\n");
            std::fflush(stdout);
            return Flow::next;
        }
        solo_slot = (int) b;
        line = std::string(simg ? "GENI" : "GEN") + e1;
    }
    if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
        const bool bimg = line.rfind("BGENI ", 0) == 0;
        const char* start = line.c_str() + (bimg ? 6 : 5);
        while (*start == ' ') ++start;
        errno = 0;
        char* e1 = nullptr;
        const long b = std::strtol(start, &e1, 10);
        const bool b_ok = (errno == 0 && e1 != start && *e1 == ' ');
        errno = 0;
        char* e2 = nullptr;
        const long long mn = b_ok ? std::strtoll(e1, &e2, 10) : 0;
        const bool mn_ok = (b_ok && errno == 0 && e2 != e1 && (*e2 == ' ' || *e2 == '\0'));
        if (!mn_ok || bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || mn < 1) {
            drop_gent_ref(*this, mn_ok ? e2 : start);
            std::printf("ERR BGEN: no such free slot (%d slots) or a bad max_new\n", o.batch);
            std::fflush(stdout);
            return Flow::next;
        }
        admit_slot = (int) b;
        admit_max_new = mn;
        admit_hold = false;
        std::string rest;
        const char* q = e2;
        while (*q != '\0') {
            while (*q == ' ') ++q;
            if (*q == '\0') break;
            const char* tok = q;
            while (*q != '\0' && *q != ' ') ++q;
            const std::string_view sv(tok, (size_t) (q - tok));
            if (!admit_hold && sv == "more=1") {
                admit_hold = true;
                continue;
            }
            rest.push_back(' ');
            rest.append(sv.data(), sv.size());
        }
        line = std::string(bimg ? "GENI 1" : "GEN 1") + rest;
    }
    if (asleep_) {
        std::printf("ERR engine is asleep; send WAKE first\n");
        std::fflush(stdout);
        return Flow::next;
    }
    between_requests(line);
    // the watchdog watches a request from here until this iteration ends, whichever way it ends
    const BusyScope busy_scope("request");
    const BusyClock busy(busy_s, busy_on, busy_from);
    return run_request();
}

}  // namespace moengine::program::serve
