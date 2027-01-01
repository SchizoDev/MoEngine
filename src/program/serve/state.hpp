// src/program/serve/state.hpp - the server's state every model shares, and what a model answers.
#pragma once

#include "../cli/tokens.hpp"
#include "batch_plan.hpp"
#include "console_stats.hpp"
#include "decode_gaps.hpp"
#include "moengine/core/checkpoint_transfer.hpp"
#include "moengine/core/conversation_cache.hpp"
#include "moengine/core/conversation_memory.hpp"
#include "moengine/core/conversation_store.hpp"
#include "moengine/core/device.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/core/logit_bias.hpp"
#include "moengine/core/radix_kv.hpp"
#include "moengine/core/ram_kv_pool.hpp"
#include "moengine/core/model_file.hpp"
#include "moengine/core/progress.hpp"
#include "moengine/core/slot_modifiers.hpp"
#include "moengine/core/trace_recorder.hpp"
#include "moengine/kernels/sampler.hpp"
#include "moengine/log.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/platform/memory.hpp"
#include "moengine/platform/process.hpp"
#include "moengine/platform/system.hpp"
#include "moengine/program/conv_cache.hpp"
#include "moengine/program/grammar/guard.hpp"
#include "moengine/program/options.hpp"
#include "moengine/program/ppl_gate.hpp"
#include "moengine/program/tokenizer.hpp"
#include "moengine/spec/draft_policy.hpp"
#include "moengine/spec/suffix_drafter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <thread>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace moengine::program::serve {

namespace cli = moengine::program::cli;
using Clock = std::chrono::steady_clock;
using ImgKey = moengine::core::ConversationImageKey;
using ConvCheckpoint = moengine::core::ConversationCheckpoint;

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull);
std::string stage_text();
void stall_report(std::FILE* f, uint64_t layers_during);
/// The last look every abrupt exit runs through core::last_look (protocol.cpp): the recorder's bounded dump, `why`
/// naming it ("stall", "error").  Registered on the recorder; does nothing without one.
void last_look_dump(const char* why);

enum class Flow { proceed, next, quit, error };

struct SlotWin;

// Below this much free VRAM a later allocation (a first-used window's buffers, the desktop, another program) can make
// a driver that pages GPU memory do so, and a graph spinning on a host flag then never finishes.  A driver that
// fails such an allocation instead needs room only for what is allocated after loading (lazily loaded kernels, graphs,
// a streaming state's residency map).
inline constexpr int kVramStallMib = 256;
inline constexpr int kVramFloorMib = 128;
inline int vram_floor_mib() { return moengine::platform::gpu_memory_pages() ? kVramStallMib : kVramFloorMib; }
/// The tokens one cached prefix block covers, and the seed its tokens hash under (the tree's own index, apart from the
/// conversation store's).
inline constexpr int32_t kRadixBlockTokens = 256;
inline constexpr uint64_t kRadixTokenSeed = 0x5241444958545245ull;   // "RADIXTRE"

// The server's state every model shares: its input, its requests' conversation chain, its slots.
class Runtime {
public:
    Runtime(moengine::program::CommonOptions& options, const moengine::core::ModelFile& file, std::string& error, const int64_t& vocab,
            std::optional<moengine::program::grammar::PackVocab>& vocab_tables)
        : o(options), model_file(file), err(error), n_vocab(vocab), grammar_vocab(vocab_tables) {
        gaps.configure(moengine::core::diagnostics().gap_warnings, moengine::core::diagnostics().gap_warnings_bar_ms,
                        moengine::core::diagnostics().gap_warnings_all);
    }
    // the stdin reader thread and split-pipeline worker use this object's state: they end before the object does
    virtual ~Runtime();
    int execute();
    Flow dispatch();
    int run_requests();
    int shutdown();
    int init_protocol();
    int announce();
    // ---- start and end
    virtual int init_before_input() = 0;
    virtual int init_after_input() = 0;
    virtual void after_input_start() {}
    virtual void print_info() = 0;   // the INFO line
    virtual void at_exit() {}
    /// The pack's tokenizer rule, set before the input starts.
    moengine::model::ModelAdapter::PreTokenizer pre_{};
    std::vector<moengine::model::ModelAdapter::PreTokenizer> pres_;   // the ones the pack's tokenizer.json may name
    static constexpr int kPenaltyWindowCap = 4096;
    // ---- what a model answers: one call per batch window at most, the rest per command or per request
    virtual bool next_batch_window() = 0;
    virtual void probe_command(const std::string& line, std::string& e) = 0;
    virtual bool vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply = nullptr) = 0;
    /// Progressive VRAM shedding between requests (commands.cpp): `LEND_VRAM <mib>`, `RECLAIM_VRAM [mib]`,
    /// `CACHE_INVENTORY`, `TRIM_CACHE <mib>` drive moengine/core/residency_ladder.hpp.  `reply` gets the CACHE line.
    virtual bool residency_command(const std::string& cmd, std::string& e, std::string* reply) {
        (void) cmd;
        (void) reply;
        e = "this engine cannot shed VRAM progressively";
        return false;
    }
    virtual void sleep_command(bool down, std::string& e) = 0;
    virtual void sleep_command_ram(bool down, int64_t ram_keep_mib, std::string& e) {
        (void) ram_keep_mib;
        sleep_command(down, e);
    }
    /// In-place runtime transform switch (`SWITCH_TRANSFORM <json>`) between requests.
    /// Returns true on success with `reply` holding `SWITCH_TRANSFORM ok=1 ...`; false with `e` on refusal/error.
    virtual bool switch_transform_command(const std::string& payload_json, std::string& reply, std::string& e) {
        (void) payload_json;
        (void) reply;
        e = "SWITCH_TRANSFORM: not supported by this engine";
        return false;
    }
    virtual void between_requests(const std::string& line) = 0;
    virtual Flow run_request() = 0;
    virtual void solo_draft_back(bool) {}
    /// Whether a capture or a read of `need` bytes of RAM may go ahead: only while the RAM guard reads its level as ok,
    /// and with `floor` left free after it (the disk tier's floor sits above the guard's). `verdict` gets the check
    /// that decided and the host RAM available at that instant.
    bool capture_admit(uint64_t need, uint64_t floor, moengine::core::Admission* verdict = nullptr);
    /// capture_admit, and when RAM is short (not when it cannot be told) the cached conversations are shed, each pass
    /// rechecking physical RAM and handing the evicted parks of a spilling cache to the disk tier, until it fits.
    bool capture_admit_shedding(uint64_t need, uint64_t floor);
    /// The refusal of a capture of `tokens` tokens (a snapshot of `snapshot_bytes`): counted, and said in the log once
    /// per episode, at warn level, while admission stays closed. `what` names the step ("parking", "disk write").
    void refuse_parking(const moengine::core::Admission& why, const char* what, size_t tokens, uint64_t snapshot_bytes);
    /// A capture was admitted: an episode of refusals ends, with one summary line.
    void parking_admitted();
    /// capture_admit, then refuse_parking or parking_admitted by its verdict.
    bool admit_parking(uint64_t need, uint64_t floor, const char* what, size_t tokens, uint64_t snapshot_bytes);
    virtual bool park_current(size_t held, int64_t kept) = 0;
    virtual bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) = 0;
    /// Waits for the checkpoint save still on its way to the host, if any; a save that failed drops its checkpoint.  Every
    /// reader of a checkpoint's bytes (a restore, a copy, a park) calls it first.
    void ckd_finish();
    /// Whether any card's save still in flight is keyed to these bytes (a checkpoint's `state_a`): they must not be freed.
    bool ckd_inflight(const void* key) const;
    /// Writes the `CONV` line with the RAM tier's figures (a restore adds the tokens it returned and its ms), for
    /// every model after it parks or restores a conversation.
    void report_conversations(long long restored = -1, double restored_ms = 0);
    /// Once per drop below the RAM guard's floor, between steps: the parked conversations leave RAM (to the disk tier
    /// when it is on and holds no copy of them yet, the others are dropped), the checkpoint blocks kept for reuse are
    /// freed and the heap's free pages return to the OS. The checkpoints stay: a request may already resume from one.
    void shed_if_low();
    /// `CACHE CLEAR`, between requests and windows: the conversation cache's RAM tiers - the prefix tree's cached
    /// chains and the parked conversations - are emptied and nothing is written to the disk tier on the way: what
    /// leaves RAM is gone. What a request holds (its slot's conversation, its checkpoints) is not touched, and a
    /// conversation dropped here is read again by the turn that would have resumed it. Answers a CACHE line.
    void clear_conversation_cache();
    /// `CACHE TRIM <mib>`, between requests and windows: evicts oldest parked conversations from RAM until at least
    /// `target_mib` MiB is freed (never writing to disk), releases pooled checkpoint blocks and free heap, and answers
    /// a `CACHE` line.
    void trim_conversation_cache(uint64_t target_mib);
    /// `CACHE BUDGET <mib>` / `RAM_BUDGET <mib>`, between requests and windows: updates the unified host-RAM KV
    /// ledger ceiling dynamically (active off-resident KV + stored KV/prefix cache + swap preemption buffers, zero
    /// disk writes) and answers a `CACHE` line with updated capacity and residency figures.
    void set_conversation_cache_budget(uint64_t target_mib);
    /// Unified --ram-utilization host-KV ledger ceiling in bytes (shared across active off-resident KV, Radix/parked
    /// KV cache, and swap preemption buffers).
    uint64_t unified_host_kv_budget_bytes_ = 0;
    /// Active off-resident host-KV bytes currently backed across all sessions (0 for all-VRAM models).
    virtual uint64_t active_host_kv_bytes() const { return 0; }
    /// Updates the model's active off-resident host-KV pool ceiling from the unified ledger.
    virtual void sync_host_kv_budget(uint64_t budget_bytes) { (void) budget_bytes; }
    /// Total RAM bytes currently held by preempted slots' swap buffers (`sl.swap` + `sl.swap_state`).
    uint64_t swap_preempt_bytes() const {
        uint64_t total = 0;
        for (const BSlot& sl : bs) {
            if (!sl.swapped) continue;
            for (const auto& kv : sl.swap) total += kv.bytes();
            total += sl.swap_state.size();
        }
        return total;
    }
    /// Total RAM bytes currently held by cold cached conversations & paged Radix KV slabs.
    uint64_t cached_ram_kv_bytes() const {
        uint64_t total = conversations ? conversations->bytes() : 0;
        if (ram_kv_pool) total += ram_kv_pool->stats().allocated_bytes;
        return total;
    }
    /// Reclaims at least `need_bytes` from cold cached conversations & unpinned Radix prefix blocks (zero disk writes)
    /// so active off-resident KV or swap preemption can fit inside the unified RAM ledger.
    uint64_t reclaim_cold_ram_kv(uint64_t need_bytes);
    /// Rebalances cold cache (`RamKvPagePool`/`ConversationCache`) and active off-resident host KV ceilings under
    /// `unified_host_kv_budget_bytes_` (active host KV and swap buffers take priority over cold cache).
    void rebalance_unified_ram_ledger();
    /// From READY on the RAM guard watches MemAvailable against the reserve (--ram-reserve-mib); with 0 it never
    /// starts. The disk tier keeps a GiB above that floor either way.
    void start_guard();
    virtual int64_t slot_context(int slot) const = 0;
    virtual bool copy_to_slot(int b, const std::vector<int32_t>& ids, std::string& e) = 0;
    virtual bool slots_share_cells() const { return true; }   // one slot's positional state can be copied to another
    virtual bool slot0_solo() const = 0;   // slot 0 of the batch windows is the solo session
    virtual void enc_command(const std::string& cmd) = 0;
    virtual size_t spill_to_disk(bool at_exit, size_t limit) = 0;
    virtual bool park_idle_engine(std::string& e) = 0;
    virtual bool vision_idle_pending() const { return false; }
    virtual void kv_ceiling_note() {}   // a model with an elastic KV sends its ceiling again when it moves
    // ---- the console's figures (console_stats.hpp), once the server sends STATS
    ConsoleStats stats{};
    /// The model's expert counts so far (none for a dense model).
    virtual LookupCounts lookup_counts() { return {}; }
    /// Whether a request in a slot may carry a logit bias (the model applies each slot's own to its windows).
    virtual bool slot_logit_bias() { return false; }
    /// The expert map's sample: the pairs of all, each one's home and its lookups since the last call. False for a model
    /// without routed experts. The first call starts the counting.
    virtual bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
        (void) total; (void) homes; (void) routed;
        return false;
    }
    /// Per card (CUDA ordinal): the experts it holds and the VRAM their slots take, the KV cache's VRAM (-1: not known), and
    /// the host-to-device bandwidth as the start measured it (0: not measured). Sent as
    /// `INFO cards=<bus id>/<expert slots>/<GB/s or ->/<expert MiB>/<KV MiB or ->;...` whenever it changes.
    struct CardFacts {
        int device = 0;
        int64_t expert_slots = 0;
        double h2d_gbps = 0;
        uint64_t expert_bytes = 0;
        int64_t kv_bytes = -1;
    };
    virtual std::vector<CardFacts> card_facts() { return {}; }
    virtual void stats_peer_slots() {}
    std::string cards_sent_{};
    /// A decode window of `slot` (see ConsoleStats::window); around a window or a batch round, its lookups.
    void stats_window(int slot, int offered, int accepted, int tokens) {
        stats.window(slot, offered, accepted, tokens);
    }
    void stats_lookups_begin() { stats.lookups_begin(lookup_counts()); }
    void stats_lookups_end() { stats.lookups_end(lookup_counts()); }
    /// Writes the XSLOT and XMAP lines when due (`force`: now, as a request ends).
    void stats_tick(bool force = false);
    /// Writes the queued gap warning lines and, when due, the XGAP line (decode_gaps.hpp).
    void gaps_flush();
    /// The TRACE command's one reply line, from trace_state_ and the recorder's result (commands.cpp): answered
    /// between windows by gaps_flush, and waited for by the command itself.  It never waits while batch slots
    /// are active (their rounds run on this thread); dispatch's idle branch answers a TRACE left pending when a
    /// batch ended.  Command thread only.
    void trace_reply(bool wait);
    /// --trace-gap-ms: a judged window gap of REC.gap_ms or more requests a flight-recorder dump, at most once a
    /// minute (commands.cpp).  An excluded window (cold: expert loads) never dumps, the same ones on_window does
    /// not judge.  Safe from any thread that runs rounds.
    void trace_on_gap(const WindowRecord& rec);
    /// The engine leaves on an error, not a clean exit: the recorder's last dump, nothing on stdout (runtime.cpp).
    void trace_error_dump();
    // ---- decode gap warnings (decode_gaps.hpp), the command thread only
    GapWarnings gaps{};   ///< configured once here from diagnostics()
    Clock::time_point gap_start = Clock::now();
    double gap_idle_ms = 0, gap_between_ms = 0, decode_busy_s = 0;
    double gap_work_ms = 0;   ///< decode gaps: batch rounds' time in model decode calls (windows, decode_kept, drafts), a running total
    double gap_emit_ms = 0;   ///< decode gaps: batch rounds' token line writes, a running total
    int64_t decode_tokens = 0;
    Clock::time_point round_end_{};   ///< end of the last batch round (zero: none yet)
    std::atomic<int> trace_state_{0};   ///< TRACE pending: 0 none, 1 dump requested, 2 refused (busy), 3 recorder
                                        ///< off (the reader thread sets it, trace_reply on the command thread clears it)
    std::atomic<uint64_t> trace_ticket_{0};     ///< the TRACE's dump ticket, 0 none (the reader thread sets it
                                                ///< before state 1, trace_reply clears it)
    std::atomic<uint64_t> trace_gap_ticket_{0}; ///< the gap trigger's dump ticket, 0 none (trace_on_gap sets it,
                                                ///< trace_reply on the command thread clears it)
    std::atomic<int64_t> trace_gap_ms_at_{INT64_MIN};   ///< the last gap dump's steady ms: the once-a-minute limit
                                                        ///< (compare_exchange by any thread that runs rounds)
    moengine::program::CommonOptions& o;
    const moengine::core::ModelFile& model_file;
    std::string& err;
    const int64_t& n_vocab;
    std::optional<moengine::program::grammar::PackVocab>& grammar_vocab;
    // ---- the conversation cache (see ConvCheckpoint).  `live` is what the session holds right now: the tokens it
    // has consumed, so a request that starts with exactly them continues without any copy.  `checks` are the saved
    // points; every one of them is a prefix of `live` (the loop drops the rest), so they form a chain - the radix
    // cache's tree collapsed onto the one branch of history whose cells the session holds.  The chain's root is the
    // deepest point every request so far shared (the end of the system prompt, in practice); the retention policy
    // pins it and rotates the rest LRU (conv_cache.hpp), so a new chat that shares that prefix mounts through it
    // instead of reading it again.
    std::vector<int32_t> live{};
    std::vector<ImgKey> live_imgs{};
    std::vector<ImgKey> req_imgs{};
    bool live_ok{};
    std::vector<ConvCheckpoint> checks{};
    /// The checkpoint save in flight (see ckd_finish).  Declared after `checks`: its wait runs before their bytes are freed.
    moengine::core::CheckpointDeferral ckd{};
    /// A model split across two cards: the second card's part of that save, on its device.
    moengine::core::CheckpointDeferral ckd_peer{};
    int ckd_peer_dev = -1;
    /// Cards after the second: one spare each, so their part of a save does not wait on the copy. Six is the rest of an
    /// 8-card split.
    static constexpr int kFurtherCkpt = 6;
    moengine::core::CheckpointDeferral ckd_further[kFurtherCkpt]{};
    int ckd_further_dev[kFurtherCkpt] = {};
    int ckd_further_n = 0;
    /// A checkpoint of `to` tokens already in the chain is used again (and keeps the higher `source`): true.
    bool touch_check(int64_t to, ConvCheckpoint::Source source);
    /// Adds a checkpoint to the chain; the least recently used one goes first past --prompt-cache, and past the pool
    /// (check_pool) trim_check_pool() keeps each active prefix-tree branch's deepest checkpoint longest.
    void keep_check(ConvCheckpoint&& c);
    /// Session `s`'s running state at `to` (the conversation `ids[0..to)`, its pictures `imgs`) into `c`: snapshotted on
    /// the device now, it moves to the host while the work goes on (ckd).
    bool capture_check(moengine::model::ModelSession& s, int64_t to, ConvCheckpoint::Source source, const int32_t* ids,
                       std::vector<ImgKey> imgs, ConvCheckpoint& c);
    /// The session's running state was refused (a model that keeps no checkpoint, or none at that position) by the last
    /// capture_check or conversation capture: the caller goes on without that checkpoint or parked copy instead of
    /// failing the request, and the conversation is read again when it returns.
    bool state_refused = false;
    /// Says once per reason that a conversation goes on without its checkpoint or parked copy.
    void note_state_refused(const char* what, const std::string& why);
    /// Past the pool (check_pool x check_bytes, or more checkpoints than the chains hold), evict branch-aware: the
    /// least recently used intermediate checkpoint goes first (including intermediate points on the growing chain),
    /// keeping the deepest checkpoint of each distinct active prefix-tree branch until only branch-deepest points
    /// (and then chain roots) remain.
    void trim_check_pool();
    /// The checkpoints of the largest running state every chain holds together: the pool --checkpoint-pool-mib fits
    /// (conv_cache::pool_checkpoints), set by the runtime once it knows that state's bytes (check_bytes).  Shorter
    /// conversations' checkpoints take their own bytes: the chains hold up to check_pool x check_bytes, and at most
    /// conv_cache::pool_most checkpoints.
    size_t check_pool{};
    uint64_t check_bytes{};
    uint64_t check_clock{};
    /// The model state the live conversation was read with: the loaded control vector's switch and the slot's
    /// modifier (LoRA adapter + steering set and strength).  Conversations, checkpoints, K/V pages and DeltaNet
    /// snapshots are cached under it, so a base conversation never continues a modified one.
    moengine::core::ConversationStateKey live_state{};
    std::optional<moengine::core::ConversationCache> conversations;
    moengine::core::RefusalEpisodes parking_refusals;
    // the disk tier under it (--conversation-cache-dir): what leaves the session or the RAM cache is written there,
    // and a prompt that starts with a stored conversation reads it back, after a restart too
    moengine::core::ConversationStore disk{};
    virtual int64_t disk_min_tokens() const = 0;
    static constexpr int64_t kDiskStaleTokens = 4096;   // a stored copy this close to the chain's end is kept
    static constexpr uint64_t kDiskQueueCap = 4ull << 30;   // images waiting for the writer, in RAM
    uint64_t disk_floor{};
    bool disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks,
                  const moengine::core::ConversationStateKey& state);
    /// The steering vector sets and LoRA adapters a request may name (`steer=`, `lora=` on its line).  A model
    /// registers what it loaded; a request that names an unknown one is refused, never served as the base model.
    moengine::core::SteeringBank steering{};
    moengine::core::LoraPool loras{};
    // ---- the live modifiers: the per-slot table the model mirrors to its cards, and the cross-conversation prefix tree
    /// The runtime modifier of every slot (a LoRA adapter and scale, a steering set and strength), bound when a request is
    /// admitted into the slot and cleared when it is released.  Sized to `bs` at the start; a window of base slots reads
    /// `has_any_active()` false and runs the stock model's graph with no modifier kernel in it.
    moengine::core::ModifierTable mod_table{};
    /// The prefix tree over the conversations this engine has read (radix_kv.hpp): whole token blocks keyed by their tokens
    /// and the modifier they were computed with, with the recurrent checkpoints their ends hold.  It answers a new
    /// prompt's block-aligned prefix without walking every chain, and its least recently used unpinned leaves are the order
    /// parked state gives way under pressure.  Serving thread only.
    std::optional<moengine::core::RadixKvTree> radix{};
    moengine::core::RadixGeometry radix_geometry{};
    std::unique_ptr<moengine::core::RamKvPagePool> ram_kv_pool{};
    uint64_t kv_layout_hash = 0;
    int64_t paged_ram_shared_hits = 0;
    std::vector<moengine::core::TokenBlockHash> hash_blocks(const std::vector<int32_t>& ids,
                                                            const std::vector<ImgKey>& imgs) const;
    /// Binds slot `b`'s request modifier: the table's entry, then the model's own seam (which loads what the slot names
    /// into its device tables before its next window).  False with `err` when the model cannot run it.
    bool bind_slot_modifier(int b, const moengine::core::SlotModifier& mod, int32_t lora_milli);
    /// Releases slot `b`'s modifier: its entry is cleared, so a window that runs the slot later runs the stock model.
    void release_slot_modifier(int b);
    /// Whether any slot of the table carries a modifier right now (no: every window runs the stock model).
    bool modifiers_active() const { return mod_table.has_any_active(); }
    /// Files the whole token blocks of `ids` under `state`, a checkpoint marker on every block a chain's checkpoint ends.
    /// `kv_bytes` is what one block's cells take.  Append-only along a chain: blocks the tree holds are reused.
    void radix_record(const std::vector<int32_t>& ids, const std::vector<ConvCheckpoint>& checks,
                      const moengine::core::ConversationStateKey& state);
    /// The longest block-aligned prefix of `ids` the tree holds under `state`, snapped to the checkpoint geometry, pinned
    /// for as long as the caller holds the pin (`radix_pin`).
    moengine::core::RadixMatch radix_prefix(const std::vector<int32_t>& ids, const moengine::core::ConversationStateKey& state,
                                          moengine::core::RadixPin& pin);
    /// Drops a pin (kNoPin is a no-op).
    void radix_unpin(moengine::core::RadixPin pin);
    /// Gives up the least recently used unpinned cached chains until `need_bytes` of cell state come back, and says what
    /// did.  The parked copies of the conversations it no longer holds leave the RAM tier.
    uint64_t radix_shed(uint64_t need_bytes);
    /// The tree's figures for the console (blocks, pinned blocks, tokens, bytes), empty without a tree.
    std::string radix_line() const;
    int64_t radix_hits{};        ///< lookups that resumed from a block-aligned prefix
    int64_t radix_lookups{};     ///< lookups made
    int64_t pp_total{};
    int64_t pp_from{};
    int64_t pp_next_check{};
    int64_t pp_part_ckpt{};
    int64_t pp_reached{};
    Clock::time_point pp_t0{};
    // why the last checkpoint_at failed - a failed device sync is the GPU itself, not the checkpoint, and the error
    // says so
    std::string ckpt_why{};
    // GENT: the request text arrives as bytes and the reader thread turns it into ids, from the pack's tokenizer tables
    moengine::program::Tokenizer text_tokenizer{};
    std::string text_tokenizer_note{};
    /// The raw bytes an ordinary token stands for; empty for special/control tokens or when the tokenizer is unavailable.
    std::string_view token_bytes(int32_t id) const {
        return !text_tokenizer_note.empty() || id < 0 || (size_t) id >= text_tokenizer.vocab_size() ||
               text_tokenizer.is_special(id)
                   ? std::string_view() : std::string_view(text_tokenizer.token_bytes(id));
    }
    std::mutex gent_mu{};
    std::map<uint64_t, std::vector<int32_t>> gent_ids{};   // tokenized prompts waiting for their request line, by sequence
    uint64_t gent_seq{};
    // ---- the slots: a prompt the server sends once (`PROMPT`: text the engine tokenizes, `PROMPTI`: ids) and then names by
    // handle (`#<handle>[+<id>,...]` where a GEN line has its ids), so a request that runs in several engine runs or
    // waits for a slot does not send or tokenize it again.  The input thread takes it in and answers `PROMPT <handle>
    // <n>` at once, even while a request runs; `PMATCH <handle>` then says what each idle slot holds of it.  Guarded by gent_mu.
    struct HeldPrompt {
        std::vector<int32_t> ids;
        bool media = false;   ///< its pictures are placed by the request that reads it: a held conversation meets it only as an exact prefix
        uint32_t refs = 0;    ///< in-flight lease count so eviction/PFREE never drops an active handle
        bool pending_free = false;   ///< PFREE arrived while refs > 0; erase once last ref releases
    };
    std::map<uint64_t, HeldPrompt> prompts{};
    /// Prompts held at once at most: past it the oldest goes (a request that never freed its prompt). Every slot's request
    /// holds one and may hold its continuation's beside it, and queued requests hold theirs.
    size_t prompts_cap() const { return 64 + 4 * bs.size(); }
    /// The tokens an idle slot's conversation holds for its next turn; null when it holds none (or is decoding).
    const std::vector<int32_t>* idle_ids(int b) const;
    struct SlotMeet {
        int64_t match = 0;   ///< the tokens of the prompt the slot's conversation continues (another conversation sharing a head: 0)
        int64_t held = 0;    ///< the tokens it holds
    };
    std::vector<SlotMeet> slot_meets(const std::vector<int32_t>& prompt, bool media) const;
    /// Holds a prompt and returns its handle.
    uint64_t hold_prompt(HeldPrompt&& p);
    /// Releases an in-flight lease on a held prompt handle, freeing it if PFREE was deferred.
    void release_prompt(uint64_t handle);
    /// Enqueues a PROMPT / PROMPT ERR reply line from the stdin reader thread for emission on the command thread (guarded by in_mu).
    void enqueue_prompt_reply(std::string line);
    /// Emits any queued PROMPT / PROMPT ERR reply lines. Command thread only.
    void flush_prompt_replies();
    std::deque<std::string> pending_prompt_replies_{};
    /// PROMPTI [img] <id,id,...>, from the input thread: held and answered.
    void take_prompt_ids(const std::string& line);
    /// PMATCH <handle> | PFREE <handle>, from the main loop.
    void prompt_command(const std::string& line);
    std::atomic<bool> stop_req{};
    std::atomic<bool> stdin_lost{};
    std::thread reader_{};
    std::atomic<bool> reader_stop_{};
    std::mutex in_mu{};
    std::condition_variable in_cv{};
    std::deque<std::string> in_lines{};
    bool in_eof{};
    std::atomic<bool> ram_stop{};
    uint64_t guard_floor{};
    uint64_t ready_avail{};
    uint64_t ready_rss{};
    uint64_t shed_drop{};
    std::string line{};
    // ---- the slots: the slots of the batch windows
    struct BSlot {
        bool active = false, stop = false;
        int32_t x = 0;                 ///< the token the next window feeds (not yet in the slot's state)
        int64_t p = 0;                 ///< its position
        int64_t produced = 0, max_new = 0;
        int64_t drawn0 = 0;            ///< the reply's tokens before this run: its draws count on from them
        Clock::time_point t0;
        // the slot's own conversation cache: the tokens its sessions hold (the prompt, then every token a window
        // fed).  Kept when the request ends (`cached`), so the next turn of that conversation continues from it
        // instead of reading its history again (see `slot_source` in the request path).
        std::vector<int32_t> ids;
        bool cached = false;           ///< idle, and its sessions still hold `ids`
        moengine::core::SlotModifier modifier{};   ///< the request's runtime modifier (LoRA adapter, steering set)
        float lora_scale = 1.0f;       ///< its LoRA strength (`lscale`), over the adapter's own
        moengine::core::RadixPin radix_pin = moengine::core::RadixKvTree::kNoPin;   ///< its hold on a shared prefix
        double idle_busy = 0;          ///< the busy clock (busy_now) when it last became idle holding `ids`
        double park_noted = -1;        ///< the idle_busy whose stay in VRAM for want of RAM was logged
        moengine::core::ConversationStateKey state{};   ///< the model state `ids` were read with
        std::vector<ImgKey> imgs;      ///< the pictures in `ids`: a later request reuses them only with the same ones
        // the checkpoint its prompt read took at the last turn boundary (the history before the new turn's header): a
        // client's next turn renders the history again without this reply's thinking, so it matches the slot's
        // tokens only up to there - the slot's K/V up to it plus this state continue from it
        std::vector<ConvCheckpoint> checks;
        // a prompt read that gave way to a waiting request (BYIELD): `ids` is the part read so far, and the same
        // request continues from it (the read goes on with the same chunks; `from0`: it had started at token 0;
        // `chunk`: the chunk of a read beside decoding slots, whose rest is read beside them in it, else 0)
        bool partial = false, partial_from0 = false;
        int64_t partial_chunk = 0;
        // A resumable partition belongs to the exact prompt, including the image rows behind its pad tokens.
        std::vector<int32_t> partial_prompt;
        std::vector<ImgKey> partial_imgs;
        // the request's grammar (the batch windows' form of the solo loop's `gguard`): the window's kept picks are
        // scanned, the first refused one is resampled under the mask, and the segment ends there
        std::unique_ptr<moengine::program::grammar::Guard> guard;
        int64_t grammar_resamples = 0;
        int lp_top = -1;   ///< the request's logprobs=K: a BP line ahead of the BT line for every kept pick (-1: off)
        // the drafter's side of the slot: the drafts its session left for the slot's next window and their chances, its
        // prompt-lookup history and last proposal
        int32_t dr[moengine::spec::DraftPolicy::kMaxT] = {};
        float dprob[moengine::spec::DraftPolicy::kMaxT] = {};
        int n_dr = 0;
        std::unique_ptr<moengine::spec::SuffixDrafter> sfx;
        int32_t sbuf[moengine::spec::DraftPolicy::kMaxT] = {};
        int pen_n = 0;                 ///< the request's penalty window (penalty_last_n; 0: no penalties)
        int64_t windows = 0;   ///< the request's windows in this slot, for BDONE
        int64_t drafts_accepted = 0, drafts_offered = 0;   ///< the request's draft tokens, for BDONE
        // the request's part before the slot, for the summary line its end prints (as a solo request's): the prompt clause,
        // the decode time, drafts and expert lookups of its first window
        std::string sum_prompt;
        double sum_ms = 0;
        int64_t sum_drafts_accepted = 0, sum_drafts_offered = 0, sum_hits = 0, sum_lookups = 0, sum_offloaded = 0;
        // a short prompt the slot reads in its windows (Request::defer_read): the prompt tokens after `x`, fed as forced
        // rows, then the turn checkpoint at the prompt's last token when `pend_check`
        std::vector<int32_t> pend;
        bool pend_check = false;
        // the decode gap warnings (decode_gaps.hpp): the gap from this slot's previous emit.  Admission does
        // `sl = BSlot{}`, which resets these: the first window after admission is never judged
        bool gap_armed = false;
        Clock::time_point last_emit{};
        double idle0 = 0, between0 = 0;
        double work0 = 0, emit0 = 0;   // gap_work_ms / gap_emit_ms at the slot's previous emit
        // preempted: the KV pool ran short, so the slot's cells and running state went to RAM (`swap`, its `p` cells;
        // `swap_state`, the state's head then its regions) and its pool pages back. It resumes, oldest first, once the pool
        // backs it again.
        bool swapped = false;
        std::vector<moengine::core::ConversationKv> swap;
        std::vector<uint8_t> swap_state;
    };
    std::vector<BSlot> bs{};
    int last_round_rows = 0;   ///< the rows the last batch round ran (a prompt read beside takes the step budget's rest)
    bool lone_round = false;   ///< the round runs one slot: its window and drafts as the solo loop takes them
    // ---- the slots: the slots' rounds (batch_round.cpp), the same for every model
    /// The session slot `b` decodes in.
    virtual moengine::model::ModelSession& slot_session(int b) = 0;
    /// Slot `b`'s running state at its position, as its conversation's turn checkpoint (a prompt it read in its windows):
    /// the slot keeps it and its shortest one, as an admission leaves it (select_slot_checkpoints).
    bool slot_turn_checkpoint(int b);
    /// False while active slot `b` sits out the next round (its model cannot run its window yet); it keeps its place.
    virtual bool slot_ready(int b) { (void) b; return true; }
    /// One window of every ready active slot: the windows share batch_rows() rows, each group runs as one batch
    /// (decode_batch) or a lone window (decode_window), then every slot takes its tokens and drafts its next window.
    bool batch_round();
    /// True while active slot `b` is currently executing card-1 stage 1 in the split-pipeline worker thread.
    bool pipeline_slot_inflight(int b) const;
    /// Completes any in-flight card-1 stage-1 microbatch (accept, kept, draft, emit) before control boundaries.
    bool drain_split_pipeline();
    /// Drains and joins the background split-pipeline worker thread (shutdown / teardown).
    void stop_split_pipeline();
    struct SplitPipe;
    struct SplitPipeDeleter {
        void operator()(SplitPipe* p) const;
    };
    std::unique_ptr<SplitPipe, SplitPipeDeleter> split_pipe_{};
    /// The batch windows' draft policy, which the runtime sets up, and each slot's sampling (slot_set_sampling).
    std::optional<moengine::spec::DraftPolicy> bpolicy{};
    int64_t gp_rounds_ = 0;
    GroupPolicy gpolicy{};   ///< how a round's windows are cut into groups, from the windows' measured cost
    SpecPolicy spolicy{};    ///< whether a round's slots draft, from the rounds' measured tokens a ms
    SerialPolicy serial_policy{};   ///< whether a round runs every ready slot or one in turn, from the rounds' measured tokens a ms
    int serial_b_ = -1;      ///< the slot the last round of one served
    int serial_run_ = 0;     ///< consecutive serial rounds held by `serial_b_` (rotates after kSerialSliceRounds)
    bool asleep_ = false;    ///< engine is checkpoint-asleep (CUDA context locked; skip idle GPU work until WAKE)
    std::vector<moengine::kernels::SamplerParams> slot_sampling{};
    void slot_window_begin(int b, SlotWin& w, int limit);
    bool slot_window_finish(int b, SlotWin& w);
    bool slot_window_accept(int b, SlotWin& w);
    bool slot_window_end(int b, SlotWin& w);
    /// Active slot `b`'s request ends with finish `fin` (BDONE); the slot keeps its conversation for the next turn.
    void end_slot(int b, const char* fin);
    /// The decode expert cache hit rate line of a request's summary.
    static void log_expert_counts(int64_t hits, int64_t lookups, int64_t offloaded);
    // ---- idle conversations out of VRAM.  An idle conversation (a cached batch slot's, or the solo session's while
    // no request works there) keeps its KV in VRAM until the work beside it has run kParkAfterBusy seconds: the
    // expert-cache slots its cells hold have then cost that work about what moving it out and back costs, both
    // in proportion to its tokens.  From then on, the VRAM a session is short of comes from it before the expert
    // cache's slots, and an idle engine moves it out to regrow the cache.  It goes to the RAM tier outside its
    // budget when RAM admits it, else it stays only on the disk tier when that holds it, else in VRAM; its next
    // turn reads it back like any parked conversation.  Before a prompt is refused for want of VRAM, any idle
    // conversation goes.
    static constexpr double kParkAfterBusy = 15.0;
    /// the solo session's conversation while a request works in another slot (that request's, moved out of `live`)
    struct SoloBook {
        std::vector<int32_t> live;
        std::vector<ImgKey> live_imgs;
        bool live_ok = false;
        moengine::core::ConversationStateKey state{};
        std::vector<ConvCheckpoint> checks;
    };
    SoloBook* solo_out{};
    /// Clears the solo session's bookkeeping (or its stashed SoloBook while an in-slot request works on slot > 0).
    /// Must be called whenever slot 0's KV cells are trimmed to 0 / evicted so no stale checkpoints survive in `checks`.
    void clear_solo_book() {
        if (solo_out != nullptr) {
            solo_out->live.clear();
            solo_out->live_imgs.clear();
            solo_out->live_ok = false;
            solo_out->checks.clear();
        } else {
            live.clear();
            live_imgs.clear();
            live_ok = false;
            checks.clear();
        }
    }
    std::vector<ConvCheckpoint>& solo_checks() { return solo_out != nullptr ? solo_out->checks : checks; }
    const moengine::core::ConversationStateKey& solo_state() const {
        return solo_out != nullptr ? solo_out->state : live_state;
    }
    bool solo_busy{};                    ///< a request reads or decodes in the solo session
    double solo_idle_busy{};             ///< the busy clock when the solo conversation last became idle
    double solo_park_noted = -1;         ///< as BSlot::park_noted
    /// RAM stayed below the guard's floor through a whole admission wait: low is where it sits, not another program's
    /// peak, so the next requests start without waiting until the guard reads it back above the floor
    bool ram_low_steady{};
    int park_keep = -1;                  ///< the slot whose conversation the request being admitted continues
    // the busy clock: seconds some request or batch slot ran (dispatch counts them)
    double busy_s{};
    Clock::time_point busy_from{};
    bool busy_on{};
    double busy_now() const {
        return busy_s + (busy_on ? std::chrono::duration<double>(Clock::now() - busy_from).count() : 0.0);
    }
    int admit_slot{};
    int solo_slot{};
    long long admit_max_new{};
    // BGEN ... more=1: the server has another request waiting for admission, so the next round waits for its lines
    // (up to kAdmitHoldMs) instead of running between the two admissions
    bool admit_hold{};
    static constexpr int kAdmitHoldMs = 20;
    // a slot's conversation held in RAM (`hold_slot`) while its KV cells back the request that continues it, when the
    // two do not fit side by side; copy_from_slot restores from it
    struct SlotHeld {
        int b = -1;
        std::vector<moengine::core::ConversationCheckpoint> ck;
        std::vector<std::vector<moengine::core::ConversationKv>> kv;
    };
    SlotHeld slot_held{};
    std::vector<ImgKey> imgs_below(const std::vector<ImgKey>& all, int64_t L);
    bool next_line(std::string& out);
    std::vector<int64_t> cur{};
    int next_line_within(std::string& out, int ms);
    bool halted();
    bool batch_on();
    bool try_next_line(std::string& out);
};

}  // namespace moengine::program::serve
