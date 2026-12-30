// src/models/hy4flash/engram.cpp - Hy4.1-flash Engram multi-head hash & native BF16 SSD PleReader manager.
#include "models/hy4flash/engram.hpp"

#include "moengine/log.hpp"

#include <algorithm>
#include <cstring>

namespace moengine::models::hy4flash {
namespace {

namespace st = moengine::safetensors;

bool load_lookup_table_i32(const st::ShardIndex& index, int layer_idx, std::vector<int32_t>& out, std::string& err) {
    const std::string tname = "model.layers." + std::to_string(layer_idx) + ".engram_layer.lookup_table";
    std::string shard_path;
    const st::TensorEntry* te = index.find(tname, &shard_path);
    if (!te) {
        err = "hy4flash: missing Engram lookup_table '" + tname + "'";
        return false;
    }
    const int64_t n = te->numel();
    if (n <= 0) {
        err = "hy4flash: empty Engram lookup_table '" + tname + "'";
        return false;
    }
    out.resize(static_cast<size_t>(n));
    if (te->dtype == st::Dtype::I32) {
        return st::stream_tensor_dontneed(shard_path, te->file_offset, te->nbytes(), out.data(), err);
    }
    if (te->dtype == st::Dtype::I64) {
        std::vector<int64_t> tmp(static_cast<size_t>(n));
        if (!st::stream_tensor_dontneed(shard_path, te->file_offset, te->nbytes(), tmp.data(), err)) return false;
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = static_cast<int32_t>(tmp[i]);
        return true;
    }
    err = "hy4flash: unexpected dtype " + std::string(st::dtype_name(te->dtype)) + " for '" + tname + "'";
    return false;
}

}  // namespace

bool EngramTables::open(const DirectCheckpoint& ckpt, const ngram::PleOpenOptions& ple_opts, std::string& err) {
    close();
    const Hy4Meta& m = ckpt.meta();
    max_ngram_size_ = m.engram_max_ngram_size;
    heads_per_order_ = m.engram_n_head_per_ngram;
    total_heads_ = (max_ngram_size_ - 1) * heads_per_order_;
    head_dim_ = m.engram_head_dim;
    pad_id_ = m.engram_pad_id;
    image_tok_id_ = m.vision.image_token_id;
    video_tok_id_ = m.vision.video_token_id;

    const uint32_t row_bytes = static_cast<uint32_t>(head_dim_ * 2);  // Native BF16: 96 * 2 = 192 B/row (~0 KLD)
    layers_.resize(m.engram_layers.size());

    for (size_t ei = 0; ei < m.engram_layers.size(); ++ei) {
        const Hy4EngramLayerConfig& ec = m.engram_layers[ei];
        EngramLayerTable& lt = layers_[ei];
        lt.layer_id_1based = ec.layer_id_1based;
        lt.layer_idx_0based = ec.layer_idx_0based;
        lt.head_vocab_sizes = ec.head_vocab_sizes;
        lt.head_offsets = ec.head_offsets;
        lt.total_rows = ec.total_rows;

        if (!load_lookup_table_i32(ckpt.index(), ec.layer_idx_0based, lt.lookup_table, err)) {
            close();
            return false;
        }
        int32_t max_cid = 0;
        for (int32_t v : lt.lookup_table) {
            if (v > max_cid) max_cid = v;
        }
        const int64_t compressed_vocab = static_cast<int64_t>(max_cid) + 1;
        lt.compressed_pad_id = (pad_id_ >= 0 && static_cast<size_t>(pad_id_) < lt.lookup_table.size())
                                   ? lt.lookup_table[static_cast<size_t>(pad_id_)]
                                   : 0;
        lt.multipliers = draw_engram_multipliers(m.engram_seed, ec.layer_id_1based, max_ngram_size_, compressed_vocab);

        std::vector<ngram::PleShardExtent> exts;
        if (!ckpt.engram_extents(static_cast<int>(ei), exts, err)) {
            close();
            return false;
        }
        if (!ngram::open_sharded_table(lt.reader, exts, row_bytes, ple_opts, err)) {
            close();
            return false;
        }
        if (!ple_opts.ram) {
            // Keep NVMe drive awake during active generation windows so random 4 KiB reads don't stall.
            lt.reader.set_keepalive(500.0, 60.0);
        }
    }
    moengine::log::info("moengine hy4flash",
                        "Engram opened: %zu layers (native BF16 %u B/row, mode=%s, host_cache=%.1f MiB)",
                        layers_.size(), row_bytes, ple_opts.ram ? "ram" : "direct-ssd",
                        static_cast<double>(host_bytes()) / static_cast<double>(1ull << 20));
    return true;
}

void EngramTables::close() {
    for (auto& lt : layers_) lt.reader.close();
    layers_.clear();
}

bool EngramTables::is_masked_token(int32_t tok) const {
    return tok == pad_id_ || tok == image_tok_id_ || tok == video_tok_id_;
}

void EngramTables::compute_rows(int ei, const int32_t* tokens, int T, int64_t pos0, const int32_t* prev_tokens,
                                std::vector<uint32_t>& out_rows, std::vector<uint8_t>& out_mask) const {
    const EngramLayerTable& lt = layers_[static_cast<size_t>(ei)];
    out_rows.resize(static_cast<size_t>(T) * static_cast<size_t>(total_heads_));
    out_mask.resize(static_cast<size_t>(T));

    const size_t tbl_sz = lt.lookup_table.size();
    auto map_tok = [&](int32_t tok) -> int64_t {
        if (tok >= 0 && static_cast<size_t>(tok) < tbl_sz) {
            return static_cast<int64_t>(lt.lookup_table[static_cast<size_t>(tok)]);
        }
        return static_cast<int64_t>(lt.compressed_pad_id);
    };

    for (int t = 0; t < T; ++t) {
        const int32_t cur = tokens[t];
        const bool masked = is_masked_token(cur);
        out_mask[static_cast<size_t>(t)] = masked ? 0u : 1u;
        uint32_t* dst = out_rows.data() + static_cast<size_t>(t) * static_cast<size_t>(total_heads_);
        if (masked) {
            // Point masked rows at row 0 (safe valid row, output will be zeroed by engram_mask).
            std::memset(dst, 0, static_cast<size_t>(total_heads_) * sizeof(uint32_t));
            continue;
        }
        const int64_t pos = pos0 + t;
        int64_t mixed[4] = {};
        for (int off = 0; off < max_ngram_size_; ++off) {
            int64_t cid = lt.compressed_pad_id;
            if (pos >= off) {
                int32_t raw_id = pad_id_;
                if (t >= off) raw_id = tokens[t - off];
                else if (prev_tokens != nullptr) raw_id = prev_tokens[off - 1 - t];
                cid = map_tok(raw_id);
            }
            mixed[off] = static_cast<int64_t>(static_cast<uint64_t>(cid) *
                                              static_cast<uint64_t>(lt.multipliers[static_cast<size_t>(off)]));
        }
        int64_t rolling = mixed[0];
        for (int order = 2; order <= max_ngram_size_; ++order) {
            rolling ^= mixed[order - 1];
            const int h_start = (order - 2) * heads_per_order_;
            for (int h = 0; h < heads_per_order_; ++h) {
                const size_t idx = static_cast<size_t>(h_start + h);
                const int64_t p = lt.head_vocab_sizes[idx];
                // Python/PyTorch `%` on non-negative int64 (mixed is non-negative because cid >= 0 and mult > 0,
                // XOR of non-negative signed int64 stays non-negative!).
                const uint64_t mod = static_cast<uint64_t>(rolling) % static_cast<uint64_t>(p);
                dst[idx] = static_cast<uint32_t>(mod + static_cast<uint64_t>(lt.head_offsets[idx]));
            }
        }
    }
}

uint64_t EngramTables::host_bytes() const {
    uint64_t sum = 0;
    for (const auto& lt : layers_) {
        sum += lt.reader.host_bytes() + lt.lookup_table.size() * sizeof(int32_t);
    }
    return sum;
}

}  // namespace moengine::models::hy4flash
