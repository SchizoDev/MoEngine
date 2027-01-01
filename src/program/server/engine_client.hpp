// src/program/server/engine_client.hpp - single-owner async supervisor over `moengine --serve` (Stage 2 batching).
#pragma once

#include "dialect.hpp"
#include "jinja_engine.hpp"
#include "multimodal.hpp"
#include "moengine/platform/process.hpp"
#include "moengine/program/tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace moengine::program::serve_cpp {

struct SamplingConfig {
    int max_tokens = 256;
    bool has_temperature = false;
    double temperature = 0.0;
    bool has_top_p = false;
    double top_p = 1.0;
    bool has_top_k = false;
    int top_k = 0;
    bool has_min_p = false;
    double min_p = 0.0;
    bool has_frequency_penalty = false;
    double frequency_penalty = 0.0;
    bool has_presence_penalty = false;
    double presence_penalty = 0.0;
    bool has_repetition_penalty = false;
    double repetition_penalty = 1.0;
    bool has_penalty_last_n = false;
    int penalty_last_n = 0;
    bool has_seed = false;
    uint64_t seed = 0;
    bool has_logprobs = false;
    int top_logprobs = 0;
    std::string logit_bias_wire;
    std::string grammar_wire;
    std::string steering_profile;
    double steering_alpha = 0.0;
    std::string lora_adapter;
    double lora_scale = 1.0;
    bool parse_special = true;
    bool keep_special_tokens = false;
    bool clip = false;
    std::vector<std::string> stop;
    /// Optional path to a RAM-staged binary vision embeddings record file (for `GENI`/`BGENI`/`GENIT`/`BGENIT`).
    std::string embeddings_path;
    /// Optional HTTP request metadata used for live dashboard slot/queue display (never sent to engine stdin).
    std::string client_req_id;
    std::string endpoint;
};

struct SlotAffinity {
    std::vector<uint64_t> prefix_hashes;
    uint64_t last_used_seq = 0;
    std::string lora_adapter;
    double lora_scale = 1.0;
    std::string steering_profile;
    double steering_alpha = 0.0;
};

/// Hashes a prompt into sequential 64-bit chunk hashes (256-byte chunks by default) for O(prefix) slot affinity matching.
std::vector<uint64_t> hash_prompt_chunks(const std::string& prompt, size_t chunk_bytes = 256);

/// Selects the best free batch slot: longest matching prefix with matching LoRA/steering modifiers first
/// (tie-breaking on most recently used), else an unused slot, else the least recently used (LRU) free slot.
/// Returns -1 if all slots are busy.
int select_affinity_slot(const std::vector<bool>& slot_busy, const std::vector<SlotAffinity>& affinities,
                         const std::vector<uint64_t>& incoming_hashes, const std::string& lora_adapter,
                         double lora_scale, const std::string& steering_profile, double steering_alpha);

struct TopLogprobEntry {
    int32_t token_id = 0;
    std::string token;
    double logprob = 0.0;
};

struct TokenLogprob {
    int32_t token_id = 0;
    std::string token;
    double logprob = 0.0;
    std::vector<TopLogprobEntry> top_logprobs;
};

struct GenerateStats {
    int64_t prompt_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t completion_tokens = 0;
    int64_t draft_accepted = 0;
    int64_t draft_offered = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    std::string finish_reason = "stop";
    std::string error;
    bool cancelled = false;
    std::vector<TokenLogprob> logprobs;
};

struct CardInfo {
    std::string bus;
    int64_t expert_slots = 0;
    double h2d_gbps = 0.0;
    int64_t expert_bytes = 0;
    int64_t kv_bytes = -1;  ///< -1 when engine did not report per-card KV allocation
};

struct EngineInfo {
    int64_t context = 32768;
    int batch_slots = 1;
    bool text_prompt = false;
    bool grammar = true;
    bool vision = false;
    bool vision_in_engine = false;
    bool lossy = false;
    std::vector<std::string> lossy_flags;
    std::string effect_summary;
    std::string kv_dtype;
    int64_t spill_total = 0;
    int64_t expert_slots = 0;
    int64_t expert_cache_bytes = 0;
    int64_t gpu_weight_bytes = 0;
    int64_t ram_experts_bytes = 0;
    int64_t host_embedding_bytes = 0;
    int64_t host_vision_bytes = 0;
    int64_t kv_bytes = -1;
    bool has_ram_pinned = false;
    bool ram_pinned = false;
    int64_t conv_parked = 0;
    int64_t conv_bytes = 0;
    int64_t conv_evictions = 0;
    int64_t ram_ledger_usable_mib = 0;
    int64_t host_kv_used_mib = 0;
    int64_t host_kv_budget_mib = 0;
    int64_t swap_preempt_mib = 0;
    int64_t kv_free_tokens = 0;
    int64_t kv_total_tokens = 0;
    std::vector<CardInfo> cards;
    std::vector<int32_t> eos_ids;
    std::map<std::string, std::string> raw;
};

struct AdmissionStats {
    int queue_depth = 0;
    int bwait_depth = 0;
    int backfills_since_head = 0;
    uint64_t backfills_total = 0;
    bool drain_mode = false;
    int64_t free_kv_headroom = 0;
};

struct EngineStartOptions {
    std::string engine_bin;
    std::string model_path;
    std::string served_model_name;
    std::string stderr_log_path;
    int max_queued = 64;
    bool fit_max_tokens = false;
    std::vector<std::string> extra_engine_args;
    /// Optional explicit command argv (used by tests to run a mock line-protocol child).
    std::vector<std::string> override_argv;
};

/// Owns ONE resident `moengine --serve` child process with a dedicated async stdout reader thread,
/// serialized stdin writer, continuous multi-slot batch multiplexing (`BGENT`/`BGEN`/`BADM`/`BT`/`BDONE`/`BSTOP`/`BWAIT`),
/// and an explicit bounded request admission queue (zero polling loops).
class EngineClient {
public:
    EngineClient() = default;
    ~EngineClient();

    EngineClient(const EngineClient&) = delete;
    EngineClient& operator=(const EngineClient&) = delete;

    /// Starts the engine child process and waits until `READY` (or startup failure / timeout).
    bool start(const EngineStartOptions& opts, std::string& err, int startup_timeout_ms = 300000);

    /// Gracefully sends `QUIT` and joins the reader thread and child process.
    void stop();

    bool ready() const { return ready_.load(); }
    bool alive() const { return alive_.load(); }
    bool asleep() const { return asleep_.load(); }
    bool unloaded_by_control() const { return unloaded_by_control_.load(); }
    const std::string& model_name() const { return model_name_; }
    const std::string& model_path() const { return last_start_opts_.model_path; }
    const EngineInfo& info() const { return info_; }
    EngineInfo info_snapshot() const;
    bool uses_inst_template() const { return inst_template_; }
    DialectKind dialect() const { return dialect_; }
    const TemplateContext& template_ctx() const { return template_ctx_; }
    bool grammar_supported() const { return info_.grammar; }
    bool fit_max_tokens() const { return last_start_opts_.fit_max_tokens; }
    int batch_slots() const { return info_.batch_slots; }
    int active_slots() const;
    int queue_depth() const;
    /// True if any generation request is active, admitting, queued, waiting on KV, or running vision `ENC`.
    bool is_busy() const;
    /// Best-effort estimate of this engine child's host RAM footprint in MiB from its reported `READY`/`INFO` telemetry.
    int64_t estimated_ram_mib() const;

    struct SlotSnapshot {
        int id = 0;
        bool active = false;
        bool admitting = false;
        uint64_t req_id = 0;
        std::string client_req_id;
        std::string endpoint;
        int max_tokens = 0;
        int64_t prompt_tokens = 0;
        int64_t reused = 0;
        int64_t generated = 0;
        int64_t ctx_used = 0;
        int64_t prefill_done = 0;
        int64_t prefill_total = 0;
        double progress = -1.0;
        double tok_s = 0.0;
        double hit = -1.0;
        double draft_len = -1.0;
        int64_t drafts_accepted = 0;
        int64_t drafts_offered = 0;
        std::string tail;
    };
    std::vector<SlotSnapshot> slot_snapshots() const;

    /// Sum of 2.0s sliding-window decode tok/s across active decoding slots (0.0 when idle).
    double live_decode_tok_s() const;

    /// Live PP prefill tok/s while reading/admitting, or 2.0s TTL-latched prefill tok/s (0.0 when idle).
    double live_prefill_tok_s() const;

    /// Consumes a sub-second completed request's decode tok/s latch (1.5s TTL) once for the 1 Hz sampler.
    double consume_decode_latch_tok_s();

    /// Clears any pending sub-second decode latch (called when live decode activity is already sampled).
    void clear_decode_latch();

    struct QueueSnapshot {
        std::string id;
        std::string endpoint;
        int64_t prompt_tokens = 0;
        double waited_s = 0.0;
    };
    std::vector<QueueSnapshot> queue_snapshots() const;

    enum class ControlResult { Ok, Refused, Busy, EngineDown, Timeout };

    /// Sends a synchronous idle-only control command (`CACHE CLEAR`, `CACHE TRIM`, `VRAM`, `SLEEP`, `WAKE`)
    /// expecting a reply line starting with `expect_prefix` (e.g. `"CACHE "` or `"VRAM "`).
    /// Never writes stdin while any solo or batch request is active or admitting (returns `ControlResult::Busy`).
    ControlResult run_control_command(const std::string& cmd, const std::string& expect_prefix,
                                      std::map<std::string, std::string>& out_kv, std::string& out_err,
                                      int timeout_ms = 30000);

    /// Sends `SLEEP [ram_keep_mib]` followed by CUDA driver process checkpointing (on real engine processes)
    /// to release GPU VRAM to host RAM while keeping the process parked.
    ControlResult sleep_process(int64_t ram_keep_mib, std::map<std::string, std::string>& out_kv, std::string& out_err);

    /// Restores CUDA driver process checkpoint (if suspended) and sends `WAKE` to refill engine caches.
    ControlResult wake_process(std::map<std::string, std::string>& out_kv, std::string& out_err);

    /// Sends `SWITCH_TRANSFORM <json>` between requests to switch base <-> :fast in place without unloading
    /// the child process or host expert arena, updating cached `EngineInfo` on success.
    ControlResult switch_transform(const std::string& payload_json, std::map<std::string, std::string>& out_kv,
                                   std::string& out_err, int timeout_ms = 60000);

    /// Sends `TRACE` (safe even while batch slots are decoding) and waits for `TRACE path=...` or `TRACE ERR ...`.
    ControlResult run_trace_command(std::string& out_path, std::string& out_err, int timeout_ms = 15000);

    /// Sends `ENC <img_path> <emb_path>` to encode an image inside the resident engine and returns its grid row count.
    ControlResult run_enc_command(const std::string& img_path, const std::string& emb_path, int& out_n_rows,
                                  std::string& out_err, int timeout_ms = 60000);

    /// Encodes all attached images (with RAM content-hash dedup caching), expands per-image pad tokens in `io_prompt`,
    /// and writes the concatenated request `.emb` file to `/dev/shm` (zero SSD writes). Caller removes `out_emb_path`.
    bool prepare_vision_prompt(DialectKind dialect, const std::vector<DecodedAttachment>& images,
                               std::string& io_prompt, std::string& out_emb_path, std::string& out_err,
                               int timeout_ms = 60000);

    bool vision_in_engine() const { return info_snapshot().vision_in_engine; }

    /// Unloads (stops) the supervised engine child while keeping `EngineClient` reloadable via `reload()`.
    bool unload(std::string& out_err);

    /// Unconditionally stops an idle/parked or failed child and marks it unloaded (never fails due to busy checks).
    void force_unload();

    /// Reloads (starts) the supervised engine child using the initial `EngineStartOptions`.
    bool reload(std::string& out_err);

    /// Encodes UTF-8 text to token IDs (direct BPE tokenizer when loaded, byte fallback for mocks).
    bool encode_text(const std::string& text, bool parse_special, std::vector<int32_t>& out_ids,
                     std::string& out_err) const;

    /// Allocates a unique request ID that can be passed to `generate()` and `cancel_request()`.
    uint64_t alloc_request_id() { return next_req_id_.fetch_add(1); }

    /// Immediately cancels a queued, admitting, solo, or batched request (event-driven: sends `STOP` or `BSTOP <slot>`).
    void cancel_request(uint64_t req_id);

    enum class SubmitStatus { Ok, QueueFull, EngineDown };

    /// Submits one text generation request through the bounded queue, streaming decoded UTF-8 pieces to `on_piece`.
    /// When `cancel_flag` flips true or `cancel_request(req_id)` is called, cancels cleanly via `STOP` or `BSTOP <slot>`.
    SubmitStatus generate(const std::string& prompt_text, const SamplingConfig& sampling,
                          const std::atomic<bool>& cancel_flag,
                          const std::function<bool(const std::string& piece)>& on_piece,
                          GenerateStats& out_stats, uint64_t req_id = 0);

    /// Decodes one token id to UTF-8 text (direct `.safetensors` tokenizer when loaded, byte fallback for mocks).
    std::string decode_token(int32_t id, bool& is_special) const;

    /// Returns a snapshot of FCFS + bounded-backfill admission metrics (Issue #241).
    AdmissionStats admission_stats() const;

private:
    struct PendingRequest {
        uint64_t id = 0;
        std::string prompt;
        std::vector<uint64_t> prefix_hashes;
        SamplingConfig sampling;
        const std::atomic<bool>* cancel = nullptr;
        std::function<bool(const std::string&)> on_piece;
        GenerateStats stats;
        bool finished = false;
        bool started = false;
        bool stop_hit = false;
        bool admit_done_seen = false;
        bool in_batch = false;
        int slot = -1;
        std::atomic<bool> cancelled{false};
        std::atomic<bool> stop_sent{false};
        std::mutex mu;
        std::condition_variable cv;
        std::string pending_stop_buf;
        std::string utf8_buf;
        std::chrono::steady_clock::time_point enqueued_at = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point first_token_at{};
        bool has_first_token = false;
        int64_t live_generated = 0;
        std::deque<std::pair<double, int64_t>> rate_samples;
        int64_t prefill_done = 0;
        int64_t prefill_total = 0;
        double live_prefill_tok_s = 0.0;
        double live_hit = -1.0;
        double live_draft_len = -1.0;
        int64_t live_drafts_accepted = 0;
        int64_t live_drafts_offered = 0;
        std::string live_tail;
    };

    struct BWaitEntry {
        std::shared_ptr<PendingRequest> req;
        uint64_t epoch = 0;
        std::chrono::steady_clock::time_point wait_since;
    };

    void load_tokenizer_if_dir(const std::string& model_path);
    bool write_line_locked(const std::string& data);
    void send_stop();
    void send_bstop(int slot);
    void send_cancel_for_req(const std::shared_ptr<PendingRequest>& req, bool is_admitting_or_solo);
    void reader_loop();
    void dispatch_loop();
    void handle_stdout_line(const std::string& line);
    void fail_request(const std::shared_ptr<PendingRequest>& req, const std::string& msg);
    void finish_request_buffers(const std::shared_ptr<PendingRequest>& req);
    void emit_token_to_req(const std::shared_ptr<PendingRequest>& req, int32_t tok_id);
    void record_logprob_line(const std::shared_ptr<PendingRequest>& req, const std::string& fields);
    int find_free_slot_locked() const;
    int choose_slot_locked(const PendingRequest& req) const;
    int active_slots_locked() const;

    moengine::platform::PipedChild proc_;
    std::thread reader_thread_;
    std::thread dispatch_thread_;

    std::atomic<bool> stopping_{false};
    std::atomic<bool> alive_{false};
    std::atomic<bool> ready_{false};
    std::atomic<bool> asleep_{false};
    std::atomic<bool> cuda_checkpointed_{false};
    std::atomic<bool> unloaded_by_control_{false};
    std::atomic<uint64_t> next_req_id_{1};
    std::string startup_error_;
    EngineStartOptions last_start_opts_;
    int last_startup_timeout_ms_ = 300000;

    mutable std::mutex info_mu_;
    mutable std::mutex state_mu_;
    std::mutex join_mu_;
    std::mutex lifecycle_mu_;
    std::condition_variable state_cv_;

    std::mutex write_mu_;

    // Serialized idle control command channel (CACHE/VRAM/SLEEP/WAKE) and independent TRACE channel.
    std::mutex ctrl_op_mu_;
    std::mutex ctrl_mu_;
    std::condition_variable ctrl_cv_;
    bool ctrl_pending_ = false;
    bool ctrl_done_ = false;
    std::string ctrl_expect_prefix_;
    std::string ctrl_reply_line_;
    std::string ctrl_error_;

    std::mutex trace_op_mu_;
    std::mutex trace_mu_;
    std::condition_variable trace_cv_;
    bool trace_pending_ = false;
    bool trace_done_ = false;
    std::string trace_reply_line_;

    // Serialized in-engine vision encoding channel (`ENC <in> <out>` -> `ENC OK <rows> <nx> <ny> <ms>` / `ENC ERR ...`)
    // and bounded RAM-only content-hash dedup cache (cleared on `stop()`).
    std::mutex enc_op_mu_;
    mutable std::mutex enc_mu_;
    std::condition_variable enc_cv_;
    bool enc_pending_ = false;
    bool enc_done_ = false;
    std::string enc_reply_line_;

    struct CachedVisionEmb {
        int n_rows = 0;
        std::string record_bytes;
        uint64_t seq = 0;
    };
    std::mutex vision_cache_mu_;
    std::map<uint64_t, CachedVisionEmb> vision_cache_;
    size_t vision_cache_bytes_ = 0;
    uint64_t vision_cache_clock_ = 0;
    std::atomic<uint64_t> vision_tmp_seq_{1};

    // Protects queue_, bwait_queue_, active_ (solo), admitting_, admitting_slot_, slots_, slot_ends_.
    mutable std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<std::shared_ptr<PendingRequest>> queue_;
    std::deque<BWaitEntry> bwait_queue_;
    int max_queued_ = 64;

    std::shared_ptr<PendingRequest> active_;     // solo mode (batch_slots <= 1)
    std::shared_ptr<PendingRequest> admitting_;  // batch mode: single in-flight BGENT/BGEN admission
    int admitting_slot_ = -1;
    bool admitting_was_backfill_ = false;
    bool admitting_was_bwait_head_ = false;
    std::vector<std::shared_ptr<PendingRequest>> slots_;  // batch mode: slots_[0..batch_slots-1]
    std::vector<SlotAffinity> slot_affinity_;             // per-slot prefix/modifier/LRU affinity state
    uint64_t slot_use_clock_ = 0;
    uint64_t slot_ends_ = 0;
    int64_t bwait_free_kv_headroom_ = -1;
    int backfills_since_head_ = 0;
    uint64_t backfills_total_ = 0;
    bool drain_mode_ = false;

    std::string model_name_;
    EngineInfo info_;

    // Live prefill rate + TTL latches for 1 Hz oscilloscope parity with legacy Python Telemetry.
    double live_pp_tok_s_ = 0.0;
    mutable double prefill_latch_ = 0.0;
    mutable double prefill_latch_at_ = 0.0;
    double decode_latch_ = 0.0;
    double decode_latch_at_ = 0.0;

    // Optional loaded BPE tokenizer for decoding/encoding token IDs into exact UTF-8 bytes.
    mutable std::mutex tok_mu_;
    mutable moengine::program::Tokenizer tokenizer_;
    bool inst_template_ = false;
    DialectKind dialect_ = DialectKind::ChatML;
    TemplateContext template_ctx_;
};

}  // namespace moengine::program::serve_cpp
