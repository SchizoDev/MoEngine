// src/program/serve/protocol.cpp - protocol operations for the persistent engine.
#include "moengine/core/gpu_mem_info.hpp"
#include "moengine/protocol.hpp"
#include "state.hpp"
#include "moengine_git.h"
#include "moengine/platform/cpu.hpp"
#include "moengine/platform/memory.hpp"
#include "moengine/program/grammar/schema.hpp"
#include "moengine/program/info_encoding.hpp"

namespace moengine::program::serve {

// ---- what the watchdog prints before it stops a stalled engine
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard
};
MemSample mem_sample() {
    const moengine::platform::ProcessMemory p = moengine::platform::process_memory();
    MemSample m;
    m.faults = p.faults;
    m.rss_mib = p.rss_mib;
    m.avail_mib = p.avail_mib;
    m.commit_mib = p.commit_mib;
    return m;
}

// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in
std::string stage_text() {
    const moengine::core::Progress& p = moengine::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

// the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): many threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) {
    const moengine::platform::ThreadWaits w = moengine::platform::threads_in_disk_wait();
    if (w.threads == 0) return;
    std::string list;
    for (const auto& [name, n] : w.where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", w.waiting, w.threads, list.c_str(),
                 w.waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (--ple-io ram), or a drive too slow for the reads asked of it" : "");
}

void stall_report(std::FILE* f, uint64_t layers_during) {
    moengine::core::Progress& p = moengine::core::progress();
    std::fprintf(f, "moengine serve: error: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", MOENGINE_VERSION, stage_text().c_str(),
                 (long long) ((moengine::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = moengine::core::diag_pool_fn().load()) fn(f);
        if (auto fn = moengine::core::diag_verify_fn().load()) fn(f);
        disk_wait_threads(f);
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
        );
        std::fflush(f);
    }
}

// the recorder's last look at an engine that is ending (a stall the watchdog found, or any other abrupt exit):
// the recorder's own thread writes the file, so this works while the command thread is stuck.  Bounded: it must
// never keep the engine from ending.  Nothing on stdout.  `why` names the dump and the log line ("stall", "error").
void last_look_dump(const char* why) {
    auto& rec = moengine::core::trace::Recorder::get();
    if (!rec.running()) return;   // no recorder running: nothing to ask for
    int slices = 100;   // 20 ms slices: the asking and the waiting together stay within 2 s
    uint64_t ticket = 0;
    while (slices > 0 && (ticket = rec.request_dump(why)) == 0) {   // refused while a dump is being written:
        if (!rec.running()) break;                                  // ask again every 20 ms; a recorder that
        std::this_thread::sleep_for(std::chrono::milliseconds(20)); // ended is not asked for again
        --slices;
    }
    if (ticket == 0) {
        moengine::log::error("moengine serve", "no %s dump: the recorder refused one", why);
        return;
    }
    std::string path, err;
    for (int i = 0; i < slices; ++i) {   // 20 ms polls, what is left of the 2 s
        const auto st = rec.take_result(ticket, path, err);
        if (st == moengine::core::trace::DumpState::done) {
            if (err.empty()) moengine::log::error("moengine serve", "%s dump %s", why, path.c_str());
            else moengine::log::error("moengine serve", "%s dump failed: %s", why, err.c_str());
            return;
        }
        if (st == moengine::core::trace::DumpState::gone) {
            moengine::log::error("moengine serve", "no %s dump: its result is gone", why);
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    moengine::log::error("moengine serve", "no %s dump: still being written after 2 s", why);
}

void Runtime::report_conversations(long long restored, double restored_ms) {
    if (!conversations) return;
    const size_t total_bytes = conversations->bytes() + (ram_kv_pool ? (size_t) ram_kv_pool->stats().allocated_bytes : 0);
    moengine::protocol::emit_text(moengine::protocol::conversation_line(conversations->size(), total_bytes,
                                                                    conversations->evictions(), parking_refusals.total(),
                                                                    restored, restored_ms));
}

bool Runtime::capture_admit(uint64_t need, uint64_t floor, moengine::core::Admission* verdict) {
    uint64_t guard_floor = 0;
    const bool guard_ok = moengine::platform::ram_guard_level(nullptr, &guard_floor) == moengine::platform::RamLevel::Ok;
    const moengine::core::Admission a = moengine::core::conversation_admission(
        guard_ok, guard_floor, moengine::core::conversation_available_memory(), need, floor);
    if (verdict) *verdict = a;
    return (bool) a;
}

bool Runtime::capture_admit_shedding(uint64_t need, uint64_t floor) {
    moengine::core::Admission why;
    if (capture_admit(need, floor, &why)) return true;
    if (!conversations || !(why.check == moengine::core::AdmitCheck::Short || why.check == moengine::core::AdmitCheck::BelowGuard))
        return false;   // (no telemetry is not a shortage: it never sheds)
    size_t handed = 0;
    const size_t shed = conversations->evict_until_fits(
        [&] {
            moengine::platform::release_free_heap();
            return capture_admit(need, floor);
        },
        [&] {
            // spilling keeps an evicted park in RAM until the disk tier takes it, and only the RAM guard drains that
            // queue otherwise: this gate hands the parks over itself, or the shed frees nothing
            for (auto& sc : conversations->take_spilled())
                if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.model_state) &&
                    disk.put(std::move(sc), kDiskQueueCap))
                    ++handed;
        });
    if (shed)
        moengine::log::info("moengine serve", "conversation cache: RAM admission short, shed %zu parked conversation%s (%zu handed to the disk tier) and retried (need %zu MiB plus %llu MiB floor)",
                          shed, shed == 1 ? "" : "s", handed, (size_t) (need >> 20), (unsigned long long) o.conversation_cache_min_free_mib);
    return capture_admit(need, floor);
}

void Runtime::refuse_parking(const moengine::core::Admission& why, const char* what, size_t tokens, uint64_t snapshot_bytes) {
    if (parking_refusals.refused()) {
        const bool ram = conversations && conversations->enabled();
        moengine::log::warn("moengine serve", "conversation cache: %s refused for %zu tokens (snapshot %llu MiB): %s; %s closed "
                          "until free RAM recovers", what, tokens,
                          (unsigned long long) (snapshot_bytes >> 20), moengine::core::conversation_refusal(why).c_str(),
                          ram && disk.enabled() ? "both tiers (RAM and disk)" : disk.enabled() ? "the disk tier" : "the RAM tier");
    }
    report_conversations();
}

void Runtime::parking_admitted() {
    if (const uint64_t n = parking_refusals.admitted())
        moengine::log::info("moengine serve", "conversation cache: RAM admission open again: %llu refusal%s while it was closed, "
                          "%llu since startup", (unsigned long long) n, n == 1 ? "" : "s",
                          (unsigned long long) parking_refusals.total());
}

bool Runtime::admit_parking(uint64_t need, uint64_t floor, const char* what, size_t tokens, uint64_t snapshot_bytes) {
    moengine::core::Admission a;
    if (capture_admit(need, floor, &a)) {
        parking_admitted();
        return true;
    }
    refuse_parking(a, what, tokens, snapshot_bytes);
    return false;
}

bool Runtime::next_line(std::string& out) {
    const Clock::time_point t0 = Clock::now();
    for (;;) {
        std::deque<std::string> replies;
        bool done = false;
        bool got = false;
        {
            std::unique_lock<std::mutex> lk(in_mu);
            in_cv.wait(lk, [&] { return !in_lines.empty() || !pending_prompt_replies_.empty() || in_eof; });
            if (!pending_prompt_replies_.empty()) replies.swap(pending_prompt_replies_);
            if (!in_lines.empty()) {
                out = std::move(in_lines.front());
                in_lines.pop_front();
                got = true;
                done = true;
            } else if (in_eof) {
                done = true;
            }
        }
        if (!replies.empty()) {
            for (const std::string& r : replies) std::printf("%s\n", r.c_str());
            std::fflush(stdout);
        }
        if (done) {
            gap_idle_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();   // idle (decode_gaps.hpp)
            return got;
        }
    }
}

// the same, waiting at most `ms`: 1 a line, 0 none came, -1 the input ended
int Runtime::next_line_within(std::string& out, int ms) {
    const Clock::time_point t0 = Clock::now();
    const Clock::time_point deadline = t0 + std::chrono::milliseconds(ms);
    for (;;) {
        std::deque<std::string> replies;
        int status = 0;   // 0 keep waiting/timeout, 1 got line, -1 eof
        bool timed_out = false;
        {
            std::unique_lock<std::mutex> lk(in_mu);
            const bool came = in_cv.wait_until(
                lk, deadline, [&] { return !in_lines.empty() || !pending_prompt_replies_.empty() || in_eof; });
            if (!pending_prompt_replies_.empty()) replies.swap(pending_prompt_replies_);
            if (!in_lines.empty()) {
                out = std::move(in_lines.front());
                in_lines.pop_front();
                status = 1;
            } else if (in_eof) {
                status = -1;
            } else if (!came) {
                timed_out = true;
            }
        }
        if (!replies.empty()) {
            for (const std::string& r : replies) std::printf("%s\n", r.c_str());
            std::fflush(stdout);
        }
        if (status != 0 || timed_out) {
            gap_idle_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();   // idle (decode_gaps.hpp)
            return status;
        }
    }
}

bool Runtime::halted() {
    if (stop_req.load() || stdin_lost.load()) return true;
    if (moengine::platform::ram_guard_level() != moengine::platform::RamLevel::Critical) return false;
    ram_stop.store(true);
    return true;
}

bool Runtime::try_next_line(std::string& out) {
    std::lock_guard<std::mutex> lk(in_mu);
    if (in_lines.empty()) return false;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return true;
}

int Runtime::init_protocol() {

    text_tokenizer_note = "this pack has no tokenizer tables this engine can read";
    {
        std::vector<uint8_t> vj, mj, tj, cj;
        std::string terr;
        if (moengine::core::read_range(model_file.range("tokenizer/vocab.json"), vj, terr) &&
            moengine::core::read_range(model_file.range("tokenizer/merges.txt"), mj, terr) &&
            moengine::core::read_range(model_file.range("tokenizer/token_type.json"), tj, terr) &&
            moengine::core::read_range(model_file.range("tokenizer/tokenizer.json"), cj, terr) &&
            [&] {   // the pre-tokenizer the pack's tokenizer.json names (the adapter's first one when it lists none)
                const std::string_view json((const char*) cj.data(), cj.size());
                auto named = [&](const moengine::model::ModelAdapter::PreTokenizer& p) {
                    return json.find("\"pre\": \"" + std::string(p.name) + "\"") != std::string_view::npos;
                };
                for (const auto& p : pres_)
                    if (named(p)) { pre_ = p; return true; }
                return named(pre_);
            }()) {
            text_tokenizer.set_pretokenize(pre_.split);
            text_tokenizer.set_ignore_merges(pre_.ignore_merges);
            text_tokenizer.set_sentencepiece(pre_.sentencepiece);
            if (text_tokenizer.load(std::string_view((const char*) vj.data(), vj.size()),
                                    std::string_view((const char*) mj.data(), mj.size()),
                                    std::string_view((const char*) tj.data(), tj.size()), terr))
                text_tokenizer_note.clear();
            else
                text_tokenizer_note = terr;
        }
    }

    gent_seq = 0;
    stop_req.store(false);
    stdin_lost.store(false);   // set once at EOF: the peer is gone, so no request keeps running

    in_eof = false;
    // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
    // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.
    reader_stop_.store(false);
    reader_ = std::thread([&] {
        // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for
        // stdin's lock, which getline holds while it waits for input - an engine ending on an error (every
        // std::exit) would hang in exit(), and the server would wait for it forever
        std::string l, buf;
        char chunk[4096];
        // the next bytes of stdin, waited for in slices so that the runtime's end stops this thread before its state
        // goes; -2 when it has
        auto read_some = [&]() -> std::ptrdiff_t {
            while (!moengine::platform::pipe_wait_readable(0, 100))
                if (reader_stop_.load()) return -2;
            return (std::ptrdiff_t) moengine::platform::pipe_read(0, chunk, sizeof chunk);
        };
        auto getline_fd = [&](std::string& out) -> bool {
            constexpr size_t kMaxLineBytes = 16u << 20;
            for (;;) {
                const size_t nlpos = buf.find('\n');
                if (nlpos != std::string::npos) {
                    out.assign(buf, 0, nlpos);
                    buf.erase(0, nlpos + 1);
                    return true;
                }
                if (buf.size() >= kMaxLineBytes) {
                    buf.clear();
                    return false;
                }
                const std::ptrdiff_t n = read_some();
                if (n == -2) return false;
                if (n < 0 && errno == EINTR) continue;
                if (n < 0) {
                    buf.clear();
                    return false;
                }
                if (n == 0) {
                    if (buf.empty()) return false;
                    out.swap(buf);
                    buf.clear();
                    return true;
                }
                buf.append(chunk, (size_t) n);
            }
        };
        // exactly n raw bytes: what the line reader already holds, then the pipe
        auto read_exact = [&](size_t n, std::string& out) -> bool {
            while (buf.size() < n) {
                const std::ptrdiff_t got = read_some();
                if (got == -2) return false;
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) return false;
                buf.append(chunk, (size_t) got);
            }
            out.assign(buf, 0, n);
            buf.erase(0, n);
            return true;
        };
        // PROMPT <nbytes> [plain=a:b,...] + nbytes of text: the same, held by handle and answered at once "PROMPT
        // <handle> <n>" (or "PROMPT ERR <why>"); the main loop never sees it.  PROMPTI [img] <ids> likewise.
        // GENT/SGENT/BGENT <...> <max_new> [k=v ...] <nbytes> [plain=a:b,...] + nbytes of UTF-8: tokenize here and hand
        // the main loop the matching GEN/SGEN/BGEN line, with "@<seq>" where the ids would be.  False: the input ends
        // inside the payload.
        auto take_text = [&](const std::string& head_line, std::string& line_out) -> bool {
            std::vector<std::string> tk;
            {
                std::istringstream is(head_line);
                for (std::string w; is >> w;) tk.push_back(w);
            }
            const bool is_geni = (tk[0] == "GENIT" || tk[0] == "SGENIT" || tk[0] == "BGENIT");
            const size_t lead = tk[0] == "PROMPT" ? 1 : (tk[0] == "GENT" || tk[0] == "GENIT") ? 2 : 3;   // the command, [the slot,] max_new
            std::string head = tk[0] == "PROMPT" ? tk[0] : tk[0].substr(0, tk[0].size() - 1);
            long long nbytes = -1;
            std::string emb_path;
            std::string plain_text;
            bool sp = true;   // sp=0: tokenize the payload as plain text (no special tokens; the raw-completion API)
            for (size_t i = 1; i < tk.size(); ++i) {
                if (i < lead) head += " " + tk[i];
                else if (tk[i].rfind("plain=", 0) == 0) plain_text = tk[i].substr(6);
                else if (tk[i] == "sp=0") sp = false;
                else if (tk[i].find('=') != std::string::npos) head += " " + tk[i];
                else if (is_geni && emb_path.empty()) emb_path = tk[i];
                else if (nbytes < 0) {
                    char* nb_end = nullptr;
                    errno = 0;
                    const long long parsed = std::strtoll(tk[i].c_str(), &nb_end, 10);
                    if (nb_end != tk[i].c_str() && (size_t) (nb_end - tk[i].c_str()) == tk[i].size() && errno == 0) nbytes = parsed;
                }
            }
            constexpr long long kMaxTextPayloadBytes = 256LL << 20;
            if (tk.size() < lead || (is_geni && emb_path.empty()) || nbytes < 0 || nbytes > kMaxTextPayloadBytes) {
                line_out = is_geni
                               ? "ERR_GENT bad header: GENIT <max_new> [k=v ...] <emb_path> <nbytes> [plain=a:b,...]"
                               : "ERR_GENT bad header: GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...]";
                return true;
            }
            std::string payload;
            if (!read_exact((size_t) nbytes, payload)) { line_out = "ERR_GENT the prompt text was cut short"; return false; }
            if (!text_tokenizer_note.empty()) { line_out = "ERR_GENT " + text_tokenizer_note; return true; }
            std::vector<moengine::program::Tokenizer::Span> spans;
            for (size_t p = 0; p < plain_text.size();) {
                const char* s1 = plain_text.c_str() + p;
                errno = 0;
                char* e1 = nullptr;
                const unsigned long long a = std::strtoull(s1, &e1, 10);
                if (errno != 0 || e1 == s1 || *e1 != ':') { line_out = "ERR_GENT bad plain= span"; return true; }
                const char* s2 = e1 + 1;
                errno = 0;
                char* e2 = nullptr;
                const unsigned long long b = std::strtoull(s2, &e2, 10);
                if (errno != 0 || e2 == s2 || (*e2 != ',' && *e2 != '\0')) { line_out = "ERR_GENT bad plain= span"; return true; }
                spans.push_back({(size_t) a, (size_t) b});
                p = (size_t) (e2 - plain_text.c_str());
                if (p < plain_text.size() && plain_text[p] == ',') ++p;
            }
            std::vector<int32_t> tids;
            std::string terr;
            if (!text_tokenizer.encode(payload, sp, spans, tids, terr)) { line_out = "ERR_GENT tokenizer: " + terr; return true; }
            if (tids.empty()) { line_out = "ERR_GENT empty prompt"; return true; }
            if (tk[0] == "PROMPT") {
                const size_t n = tids.size();
                const uint64_t handle = hold_prompt({std::move(tids), false});
                enqueue_prompt_reply("PROMPT " + std::to_string((unsigned long long) handle) + " " + std::to_string(n));
                line_out.clear();
                return true;
            }
            std::lock_guard<std::mutex> lk(gent_mu);
            constexpr size_t kGentIdsMax = 256;
            if (gent_ids.size() >= kGentIdsMax) {
                line_out = "ERR_GENT too many queued prompts";
                return true;
            }
            const uint64_t seq = ++gent_seq;
            gent_ids[seq] = std::move(tids);
            line_out = is_geni ? (head + " " + emb_path + " @" + std::to_string(seq))
                               : (head + " @" + std::to_string(seq));
            return true;
        };
        while (getline_fd(l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") { stop_req.store(true); continue; }
            if (l == "TRACE") {   // a flight-recorder dump on request: the recorder's ticket is taken here (its
                // calls are thread-safe), the one answer line comes from the command thread; a TRACE while one
                // is outstanding is dropped (the server sends one at a time).  The reader writes nothing.
                if (trace_state_.load() != 0) continue;
                auto& rec = moengine::core::trace::Recorder::get();
                if (!rec.running()) trace_state_.store(3);
                else if (const uint64_t t = rec.request_dump("command")) {
                    trace_ticket_.store(t);   // the ticket before state 1, so the command thread finds it
                    trace_state_.store(1);
                } else trace_state_.store(2);
                continue;
            }
            if (l.rfind("PROMPTI", 0) == 0) {
                take_prompt_ids(l);
                continue;
            }
            if (l.rfind("GENT ", 0) == 0 || l.rfind("SGENT ", 0) == 0 || l.rfind("BGENT ", 0) == 0 ||
                l.rfind("GENIT ", 0) == 0 || l.rfind("SGENIT ", 0) == 0 || l.rfind("BGENIT ", 0) == 0 ||
                l.rfind("PROMPT ", 0) == 0) {
                const bool prompt = l.rfind("PROMPT ", 0) == 0;
                std::string rewritten;
                const bool framed = take_text(l, rewritten);
                if (prompt && !rewritten.empty()) {   // refused: enqueued for the command thread
                    enqueue_prompt_reply(std::string("PROMPT ERR ") +
                                         (rewritten.rfind("ERR_GENT ", 0) == 0 ? rewritten.c_str() + 9 : rewritten.c_str()));
                    rewritten.clear();
                }
                if (prompt) {
                    if (!framed) break;
                    continue;
                }
                l = rewritten;
                if (!framed) {   // the input ended inside the payload: report it
                    std::lock_guard<std::mutex> lk(in_mu);
                    in_lines.push_back(l);
                    in_cv.notify_one();
                    break;
                }
            }
            std::lock_guard<std::mutex> lk(in_mu);
            in_lines.push_back(l);
            in_cv.notify_one();
        }
        stdin_lost.store(true);
        stop_req.store(true);
        std::lock_guard<std::mutex> lk(in_mu);
        in_eof = true;
        in_cv.notify_one();
    });

    // a request also stops when the RAM guard judges the RAM critical; `ram_stop` keeps that it did, so the request
    // ends on an error instead of a cancel
    ram_stop.store(false);

    after_input_start();
    {
        // what is left once everything is allocated: a GPU filled to the brim may not fail but page, and a page-in
        // while the verify graph spins on a host flag stalls the request for good
        size_t free_b = 0, total_b = 0;
        moengine::core::gpu_mem_info(&free_b, &total_b);
        const int64_t free_mib = (int64_t) (free_b >> 20);
        if (free_mib >= vram_floor_mib()) {
            moengine::log::info("moengine serve", "%lld MiB of VRAM free with everything loaded", (long long) free_mib);
        } else {
            moengine::log::warn("moengine", "only %lld MiB of VRAM free, requests may stall; close other "
                                 "programs that use the GPU", (long long) free_mib);
        }
    }
    return 0;
}

int Runtime::announce() {
    print_info();
    {
        std::string ends;
        for (const int64_t id : o.eos_ids) ends += (ends.empty() ? "" : ",") + std::to_string((long long) id);
        std::printf("INFO eos_ids=%s\n", ends.c_str());
    }
    if (const size_t profiles = steering.count(); profiles > 0) {   // the steering profiles a request may name (`steer=NAME`)
        std::string list;
        for (size_t i = 0; i < profiles; ++i) {
            const moengine::core::SteeringVectorSet* set = steering.get((int32_t) i);
            list += (list.empty() ? "" : ",") + std::to_string(i) + ":" + (set != nullptr ? set->name : std::string());
        }
        std::printf("INFO steer_profiles=%s\n", list.c_str());
    }
    if (const size_t adapters = loras.adapter_count(); adapters > 0) {   // the LoRA adapters a request may name (`lora=NAME`)
        std::string list;
        for (size_t i = 0; i < adapters; ++i) {
            const moengine::core::LoraAdapterMeta* m = loras.meta((int32_t) i);
            list += (list.empty() ? "" : ",") + std::to_string(i) + ":" + (m != nullptr ? m->name : std::string());
        }
        std::printf("INFO lora_adapters=%s\n", list.c_str());
    }
    // whether the model applies a slot's steering at all: a start that loaded profiles for a model without the seam would
    // answer every request that names one with the stock weights, so the server refuses that start
    std::printf("INFO steer_supported=%d\n", slot_session(0).steer_supported() ? 1 : 0);
    std::printf("INFO lora_supported=%d\n", slot_session(0).lora_supported() ? 1 : 0);
    std::printf("INFO vision=%d vision_in_engine=%d\n", o.vision ? 1 : 0, o.vision_in_engine ? 1 : 0);
    if (text_tokenizer_note.empty()) std::printf("INFO text_prompt=1\n");
    {
        const auto& tf = moengine::program::grammar::tool_form();
        const auto& rf = moengine::program::grammar::reply_form();
        const char* dialect = "chatml";
        if (tf.call_open.find("<atem:") != std::string::npos || rf.think_open.find("<|message|>") != std::string::npos) {
            dialect = "addressed_atem";
        } else if (tf.call_open.find(":opensource") != std::string::npos ||
                   rf.think_open.find(":opensource") != std::string::npos) {
            dialect = "opensource_xml";
        } else if (tf.call_open == "[TOOL_CALLS]" || rf.think_open == "[THINK]") {
            dialect = "inst_bracket";
        } else if (rf.header == "<|message_model|>" || rf.think_open == "<|content_thinking|>") {
            dialect = "message_block";
        }
        std::printf("INFO dialect=%s\n", dialect);
    }
    {   // the build's commit, and the processors that share each L3 cache (the console's load per CCD)
        std::string l3;
        for (const std::vector<int>& g : moengine::platform::cpu_l3_groups()) {
            std::string part;
            for (size_t i = 0; i < g.size(); ++i) {
                size_t j = i;
                while (j + 1 < g.size() && g[j + 1] == g[j] + 1) ++j;
                part += (part.empty() ? "" : ",") + std::to_string(g[i]) + (j > i ? "-" + std::to_string(g[j]) : "");
                i = j;
            }
            l3 += (l3.empty() ? "" : ";") + part;
        }
        std::printf("INFO commit=%s%s%s%s\n", MOENGINE_BENCH_GIT, MOENGINE_BENCH_DIRTY ? "-dirty" : "",
                    l3.empty() ? "" : " cpu_l3=", l3.c_str());
    }
    if (!o.lossy.empty()) {   // the flags that change the output, for a client that labels what it measures
        std::string flags;
        std::string summary = o.effect_summary;
        for (const auto& f : o.lossy) {
            flags += (flags.empty() ? "" : ",") + f.flag;
            if (o.effect_summary.empty() && !f.effect.empty()) {
                summary += (summary.empty() ? "" : "; ") + f.effect;
            }
        }
        const std::string encoded = moengine::program::info_encode(flags);
        std::printf("INFO lossy=%s\n", encoded.c_str());
        if (!summary.empty()) {
            const std::string enc_sum = moengine::program::info_encode(summary);
            std::printf("INFO effect_summary=%s\n", enc_sum.c_str());
        }
    } else if (!o.effect_summary.empty()) {
        const std::string enc_sum = moengine::program::info_encode(o.effect_summary);
        std::printf("INFO effect_summary=%s\n", enc_sum.c_str());
    }
    // a request whose heartbeat (tokens, prompt chunks, verify windows) stops for this long is stuck on a flag nobody
    // will raise - end the engine with where it was, so the server starts it again instead of the GPU spinning
    // forever.  Before it does, it reports what every part was doing (stall_report), so one occurrence says where
    // the wait is.
    {
        const int limit = o.stall_seconds;   // one step (a prompt layer, a verify window) takes seconds
        if (limit > 0)
            std::thread([limit] {
                moengine::core::Progress& p = moengine::core::progress();
                uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
                auto since = std::chrono::steady_clock::now();
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    const auto now = std::chrono::steady_clock::now();
                    const uint64_t b = p.beats.load();
                    if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; continue; }
                    if (now - since < std::chrono::seconds(limit)) continue;
                    moengine::log::error("moengine serve", "no progress for %d s during a request (%s) - stopping "
                                         "the engine so the server starts it again (--stall-seconds)",
                                 limit, stage_text().c_str());
                    stall_report(moengine::log::stream(), p.ticks.load() - ticks_at);
                    moengine::core::end_engine(moengine::core::kStallExit);   // its last look first (last_look -> the
                        // recorder's own thread, at most 2 s), then: no spin kernel outlives the process, and no
                        // fault report holds the process's memory
                }
            }).detach();
    }
    return 0;
}

}  // namespace moengine::program::serve
