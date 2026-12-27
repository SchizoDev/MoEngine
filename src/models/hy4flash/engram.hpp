// src/models/hy4flash/engram.hpp - 4-layer SSD-backed native BF16 Engram n-gram hash & async PleReader prefetch.
#pragma once

#include "moengine/models/hy4flash/direct_checkpoint.hpp"
#include "moengine/models/hy4flash/meta.hpp"
#include "moengine/ngram/ple_reader.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace moengine::models::hy4flash {

struct EngramLayerTable {
    int layer_id_1based = 0;
    int layer_idx_0based = 0;
    std::vector<int32_t> lookup_table;         // raw token id -> compressed id
    int32_t compressed_pad_id = 0;
    std::vector<int64_t> multipliers;          // [max_ngram_size] exact NumPy PCG64 odd multipliers
    std::vector<int64_t> head_vocab_sizes;     // [16] prime sizes (order 2: 0..7, order 3: 8..15)
    std::vector<int64_t> head_offsets;         // [16] prefix sums
    int64_t total_rows = 0;
    ngram::PleReader reader;
};

/// Holds the 4 Engram lookup tables + native BF16 PleReaders shared across sessions.
class EngramTables {
public:
    bool open(const DirectCheckpoint& ckpt, const ngram::PleOpenOptions& ple_opts, std::string& err);
    void close();

    int num_layers() const { return static_cast<int>(layers_.size()); }
    int head_dim() const { return head_dim_; }
    int total_heads() const { return total_heads_; }
    int max_ngram_size() const { return max_ngram_size_; }
    int pad_id() const { return pad_id_; }
    bool is_masked_token(int32_t tok) const;

    const EngramLayerTable& layer(int ei) const { return layers_[static_cast<size_t>(ei)]; }
    EngramLayerTable& layer(int ei) { return layers_[static_cast<size_t>(ei)]; }

    /// Computes `[T, total_heads]` row indices into Engram table `ei` plus `[T]` valid mask (0 for pad/visual tokens).
    /// `prev_tokens`: `max_ngram_size - 1` tokens immediately before `tokens[0]` (newest first: `prev[0]` = pos-1, `prev[1]` = pos-2).
    /// `pos0`: sequence position of `tokens[0]`; positions `< offset` use `pad_id`.
    void compute_rows(int ei, const int32_t* tokens, int T, int64_t pos0, const int32_t* prev_tokens,
                      std::vector<uint32_t>& out_rows, std::vector<uint8_t>& out_mask) const;

    uint64_t host_bytes() const;

private:
    int max_ngram_size_ = 3;
    int heads_per_order_ = 8;
    int total_heads_ = 16;
    int head_dim_ = 96;
    int pad_id_ = 120002;
    int image_tok_id_ = 120120;
    int video_tok_id_ = 120124;
    std::deque<EngramLayerTable> layers_;
};

/// Per-session 2-token history (`n - 1` newest-first previous tokens) + async prefetch ticket state.
struct EngramSessionState {
    std::array<int32_t, 2> prev_tokens = {120002, 120002};  // prev_tokens[0] = t-1, prev_tokens[1] = t-2
    int64_t pos = 0;

    void reset(int32_t pad_id) {
        prev_tokens = {pad_id, pad_id};
        pos = 0;
    }

    void advance(const int32_t* tokens, int T, int64_t new_pos_after, int32_t pad_id) {
        if (T <= 0) return;
        if (T >= 2) {
            prev_tokens[0] = tokens[T - 1];
            prev_tokens[1] = tokens[T - 2];
        } else {
            prev_tokens[1] = (pos >= 1) ? prev_tokens[0] : pad_id;
            prev_tokens[0] = tokens[0];
        }
        pos = new_pos_after;
    }
};

}  // namespace moengine::models::hy4flash
