// moengine/models/qwen4exp/load/direct_ple.hpp - the n-gram table read from a checkpoint's own shards.
//
// The pack holds the per-layer token table as one tensor (`per_layer_token_embd.weight`); a checkpoint splits it into
// `pple_embedding.ngram_embedding.shard_<i>.weight`, one tensor a `split_ngram_parts`-th of the rows.  The table is tens
// of billions of values, so it is never materialized: a token's sixteen rows are decoded on demand out of the shard that
// holds each one, through the same sharded `PleReader` (io_uring/direct reads with a bounded row cache) the pack's table
// uses, and served through the same `PleSource` the kernels already read.
#pragma once

#include "moengine/models/qwen4exp/load/direct_meta.hpp"
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"
#include "moengine/models/qwen4exp/kernels/ngram.hpp"
#include "moengine/ngram/ple_reader.hpp"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace moengine::models::qwen4exp::load {

struct DirectPleOptions {
    bool ram = false;                    ///< --ple-io ram: stage the table into RAM instead of reading rows from the SSD
    uint32_t max_inflight = 256;         ///< --ple-inflight: outstanding SSD reads
    uint64_t cache_rows = 1u << 20;      ///< rows kept in PleReader's bounded cache (0: none)
    double keepalive_ms = 0.0;           ///< direct mode: keep the SSD awake (see PleReader::set_keepalive)
    double keepalive_window_s = 60.0;
    double delay_us = 0.0;               ///< fault injection: every read completes no earlier than this
};

class DirectPle : public moengine::kernels::PleSource {
public:
    DirectPle();
    ~DirectPle() override;
    DirectPle(const DirectPle&) = delete;
    DirectPle& operator=(const DirectPle&) = delete;

    /// Finds the table's shards for the model's PLE layer and decodes one row to prove the form.
    bool open(const SafetensorsSource& src, const DirectMeta& meta, const DirectPleOptions& opts, std::string& err);

    // ---- PleSource
    bool issue(const uint32_t* rows16) override;
    bool collect(float* out2560, std::string& err) override;
    void prefetch_rows(const uint32_t* rows16) override;
    void wait_prefetches() override;
    bool gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) override;
    bool gather_rows(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) override;
    bool warm_rows(const uint32_t* rows, size_t n_tokens, std::string& err) override;
    uint64_t cache_rows() const override { return weight_reader_.cache_capacity(); }
    void gather(const uint32_t* rows16, float* out2560) const override;
    void read_row(uint32_t row, float* out) const override;
    bool is_open() const override { return weight_reader_.is_open(); }
    void close() override;
    uint64_t rows() const override { return rows_; }
    int head_dim() const override { return (int) head_dim_; }
    const char* format() const override;
    uint64_t bytes_read() const override;
    uint64_t rows_served() const;
    uint64_t cache_hits() const;
    std::string io_report() const override;
    void set_injected_delay_us(double us) override;
    void rearm_keepalive() override;

private:
    struct Shard {
        float global_scale = 0.0f;               // an FP8 per-tensor scale, or NVFP4 canonical global scale
        std::vector<float> row_scale;            // an FP8 per-row scale, when the shard has one
    };
    enum class Form { BF16, F16, F32, Fp8, Nvfp4 };

    static constexpr size_t kMaxPrefetch = 8;

    void decode_raw_row(uint32_t row, const uint8_t* raw_w, const uint8_t* raw_s, float* out) const;
    bool fetch_raw(const uint32_t* rows, size_t n_rows, std::vector<uint8_t>& raw_w, std::vector<uint8_t>& raw_s,
                   std::string& err) const;

    std::vector<Shard> shards_;
    int64_t rows_per_shard_ = 0, head_dim_ = 0;
    uint64_t rows_ = 0;
    uint32_t weight_row_bytes_ = 0, scale_row_bytes_ = 0;
    uint64_t open_scale_bytes_ = 0;
    Form form_ = Form::BF16;

    // The sharded io_uring/direct readers (weight codes/floats, and NVFP4 per-16 scales when present).
    mutable moengine::ngram::PleReader weight_reader_;
    mutable moengine::ngram::PleReader scale_reader_;

    // One single-token ticket (issue/collect) and a bounded ring of prefetch tickets.  `ring_mu_` guards only these
    // fields and their buffers, never across a reader wait or an SSD read; the prompt path (gather_rows/warm_rows)
    // uses its own tickets so it never touches the decode path's ring or slot.
    mutable std::mutex ring_mu_;
    std::condition_variable ring_cv_;
    bool pending_ = false;
    moengine::ngram::PleReader::Ticket pending_ticket_{};
    moengine::ngram::PleReader::Ticket pending_scale_ticket_{};
    uint32_t pending_rows_[moengine::kernels::PLE_N_HEADS] = {};
    std::vector<uint8_t> pending_raw_;
    std::vector<uint8_t> pending_scale_raw_;

    bool prefetch_queued_[kMaxPrefetch] = {};
    bool prefetch_busy_[kMaxPrefetch] = {};
    uint64_t prefetch_seq_[kMaxPrefetch] = {};
    uint64_t prefetch_next_seq_ = 0;
    moengine::ngram::PleReader::Ticket prefetch_tickets_[kMaxPrefetch] = {};
    moengine::ngram::PleReader::Ticket prefetch_scale_tickets_[kMaxPrefetch] = {};
    uint32_t prefetch_keys_[kMaxPrefetch][moengine::kernels::PLE_N_HEADS] = {};
    std::vector<uint8_t> prefetch_raw_[kMaxPrefetch];
    std::vector<uint8_t> prefetch_scale_raw_[kMaxPrefetch];
};

}  // namespace moengine::models::qwen4exp::load
