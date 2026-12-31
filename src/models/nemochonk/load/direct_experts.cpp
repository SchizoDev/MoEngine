#include "moengine/models/nemochonk/load/direct_experts.hpp"

#include "moengine/core/model_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <thread>

namespace moengine::models::nemochonk::load {

void repack_mxfp4_matrix(const uint8_t* weight_u8, const uint8_t* scale_u8, uint8_t* dst_blocks, int rows, int cols) {
    const int n_blocks = cols / 32;
    const size_t in_row_bytes = static_cast<size_t>(cols / 2);
    const size_t out_row_bytes = static_cast<size_t>(n_blocks) * 17;

    for (int r = 0; r < rows; ++r) {
        const uint8_t* w_row = weight_u8 + static_cast<size_t>(r) * in_row_bytes;
        const uint8_t* s_row = scale_u8 + static_cast<size_t>(r) * n_blocks;
        uint8_t* out_row = dst_blocks + static_cast<size_t>(r) * out_row_bytes;
        for (int b = 0; b < n_blocks; ++b) {
            uint8_t* blk = out_row + static_cast<size_t>(b) * 17;
            blk[0] = s_row[b];
            const uint8_t* src = w_row + static_cast<size_t>(b) * 16;
            // Input src[0..7] holds elements 0..15 in (even=lo, odd=hi); src[8..15] holds elements 16..31.
            // Output blk[1 + j] holds element j in low nibble and element j+16 in high nibble.
            for (int k = 0; k < 8; ++k) {
                uint8_t lo_pair = src[k];
                uint8_t hi_pair = src[k + 8];
                blk[1 + 2 * k] = static_cast<uint8_t>((lo_pair & 0x0fu) | ((hi_pair & 0x0fu) << 4));
                blk[1 + 2 * k + 1] = static_cast<uint8_t>((lo_pair >> 4) | (hi_pair & 0xf0u));
            }
        }
    }
}

// Bit-exact col-major tiled repack of MXFP4 W2 [rows=n_in, cols=n_ff]:
// `n_tiles = cols / 32` tiles of `rows * 17` bytes each (exact same byte count as row-major):
//   [0 .. rows-1]:             UE8M0 scales[r] = scale_u8[r * n_tiles + b]
//   [rows + c*(rows/2) ..]:    column c (j = 32*b + c), packed in 32-row chunks (lo=r+i, hi=r+16+i) for AVX2/CUDA.
void repack_mxfp4_w2_colmajor(const uint8_t* weight_u8, const uint8_t* scale_u8, uint8_t* dst_blocks, int rows,
                              int cols) {
    const int n_tiles = cols / 32;
    const size_t in_row_bytes = static_cast<size_t>(cols / 2);
    const size_t col_bytes = static_cast<size_t>(rows / 2);
    const size_t tile_bytes = static_cast<size_t>(rows) * 17;

    for (int b = 0; b < n_tiles; ++b) {
        uint8_t* tile_scales = dst_blocks + static_cast<size_t>(b) * tile_bytes;
        uint8_t* tile_cols = tile_scales + static_cast<size_t>(rows);
        for (int r = 0; r < rows; ++r) {
            tile_scales[r] = scale_u8[static_cast<size_t>(r) * n_tiles + b];
        }
        const size_t tile_in_off = static_cast<size_t>(b) * 16;
        for (int r_blk = 0; r_blk < rows; r_blk += 32) {
            const size_t out_blk_off = static_cast<size_t>(r_blk >> 1);
            for (int i = 0; i < 16; ++i) {
                const uint8_t* src_lo = weight_u8 + static_cast<size_t>(r_blk + i) * in_row_bytes + tile_in_off;
                const uint8_t* src_hi = weight_u8 + static_cast<size_t>(r_blk + 16 + i) * in_row_bytes + tile_in_off;
                for (int k = 0; k < 16; ++k) {
                    const uint8_t b_lo = src_lo[k];
                    const uint8_t b_hi = src_hi[k];
                    tile_cols[static_cast<size_t>(2 * k + 0) * col_bytes + out_blk_off + i] =
                        static_cast<uint8_t>((b_lo & 0x0Fu) | ((b_hi & 0x0Fu) << 4));
                    tile_cols[static_cast<size_t>(2 * k + 1) * col_bytes + out_blk_off + i] =
                        static_cast<uint8_t>((b_lo >> 4) | (b_hi & 0xF0u));
                }
            }
        }
    }
}

uint64_t direct_expert_layer_bytes(const DirectMeta& meta) {
    return static_cast<uint64_t>(meta.num_experts) * meta.expert_blob_bytes();
}

uint64_t direct_expert_arena_bytes(const DirectMeta& meta, bool include_mtp) {
    const int layers = meta.n_moe + ((include_mtp && meta.has_mtp && meta.mtp_is_moe) ? 1 : 0);
    return static_cast<uint64_t>(layers) * direct_expert_layer_bytes(meta);
}

std::vector<uint64_t> direct_expert_layer_bounds(const DirectMeta& meta, bool include_mtp) {
    std::vector<uint64_t> bounds;
    int total = meta.n_moe + ((include_mtp && meta.has_mtp && meta.mtp_is_moe) ? 1 : 0);
    bounds.reserve(static_cast<size_t>(total) + 1);
    const uint64_t lb = direct_expert_layer_bytes(meta);
    for (int i = 0; i <= total; ++i) {
        bounds.push_back(static_cast<uint64_t>(i) * lb);
    }
    return bounds;
}

bool build_direct_experts(const safetensors::ShardIndex& index, const DirectMeta& meta, uint8_t* arena,
                          uint64_t arena_bytes, int threads, DirectExpertsReport& report, std::string& err,
                          bool skip_mtp, const std::vector<uint8_t>* layer_mask,
                          std::vector<uint8_t>* completed_layers) {
    const uint64_t needed = direct_expert_arena_bytes(meta, !skip_mtp);
    if (arena_bytes < needed) {
        err = "nemochonk: expert arena too small";
        return false;
    }
    const int total_layers = meta.n_moe + ((!skip_mtp && meta.has_mtp && meta.mtp_is_moe) ? 1 : 0);
    if (completed_layers) completed_layers->assign(static_cast<size_t>(total_layers), 0);
    if (total_layers == 0) return true;

    auto want_layer = [&](int moe_idx) -> bool {
        if (!layer_mask) return true;
        return moe_idx >= 0 && static_cast<size_t>(moe_idx) < layer_mask->size() &&
               (*layer_mask)[static_cast<size_t>(moe_idx)] != 0;
    };

    struct Task {
        int moe_idx;
        std::string prefix;
        int expert;
    };
    std::vector<Task> tasks;
    tasks.reserve(static_cast<size_t>(total_layers) * meta.num_experts);
    for (const auto& b : meta.blocks) {
        if (b.ffn != FfnKind::Moe) continue;
        if (!want_layer(b.moe_idx)) continue;
        std::string lp = "layers." + std::to_string(b.ffn_sublayer) + ".experts.";
        for (int e = 0; e < meta.num_experts; ++e) {
            tasks.push_back({b.moe_idx, lp, e});
        }
    }
    if (meta.has_mtp && meta.mtp_is_moe && !skip_mtp && want_layer(meta.n_moe)) {
        std::string lp = "mtp_layers.0.experts.";
        for (int e = 0; e < meta.num_experts; ++e) {
            tasks.push_back({meta.n_moe, lp, e});
        }
    }
    if (tasks.empty()) {
        report = {};
        return true;
    }

    const uint64_t w1_bytes = meta.expert_w1_bytes();
    const uint64_t blob_bytes = meta.expert_blob_bytes();
    const uint64_t layer_bytes = direct_expert_layer_bytes(meta);
    const int n_threads = std::max(1, std::min(threads, static_cast<int>(tasks.size())));

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::unique_ptr<std::atomic<int>[]> layer_done;
    if (completed_layers) {
        layer_done = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(total_layers));
        for (int l = 0; l < total_layers; ++l) layer_done[static_cast<size_t>(l)].store(0, std::memory_order_relaxed);
    }

    auto read_tensor = [&](const std::string& name, std::vector<uint8_t>& buf, std::string& lerr) -> bool {
        std::string shard_path;
        const safetensors::TensorEntry* te = index.find(name, &shard_path);
        if (!te) {
            lerr = "nemochonk: missing expert tensor " + name;
            return false;
        }
        buf.resize(static_cast<size_t>(te->nbytes()));
        return core::read_range_at(core::FileRange(shard_path, te->file_offset, te->nbytes()), 0, buf.data(),
                                   te->nbytes(), lerr);
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int ti = 0; ti < n_threads; ++ti) {
        workers.emplace_back([&]() {
            std::vector<uint8_t> w1_u8, s1_u8, w2_u8, s2_u8;
            std::string lerr;
            while (!failed.load(std::memory_order_relaxed)) {
                size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= tasks.size()) break;
                const Task& tk = tasks[idx];
                std::string prefix = tk.prefix + std::to_string(tk.expert) + ".";
                if (!read_tensor(prefix + "w1.weight", w1_u8, lerr) ||
                    !read_tensor(prefix + "w1.weight_scale", s1_u8, lerr) ||
                    !read_tensor(prefix + "w2.weight", w2_u8, lerr) ||
                    !read_tensor(prefix + "w2.weight_scale", s2_u8, lerr)) {
                    if (!failed.exchange(true)) {
                        std::lock_guard<std::mutex> g(err_mu);
                        err = lerr;
                    }
                    break;
                }
                uint8_t* dst = arena + static_cast<uint64_t>(tk.moe_idx) * layer_bytes +
                               static_cast<uint64_t>(tk.expert) * blob_bytes;
                repack_mxfp4_matrix(w1_u8.data(), s1_u8.data(), dst, meta.expert_hidden_dim, meta.expert_latent_dim);
                repack_mxfp4_w2_colmajor(w2_u8.data(), s2_u8.data(), dst + w1_bytes, meta.expert_latent_dim,
                                         meta.expert_hidden_dim);
                if (layer_done && tk.moe_idx >= 0 && tk.moe_idx < total_layers) {
                    layer_done[static_cast<size_t>(tk.moe_idx)].fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (completed_layers && layer_done) {
        for (int l = 0; l < total_layers; ++l) {
            if (layer_done[static_cast<size_t>(l)].load(std::memory_order_relaxed) == meta.num_experts) {
                (*completed_layers)[static_cast<size_t>(l)] = 1;
            }
        }
    }
    if (failed.load()) return false;

    auto t1 = std::chrono::steady_clock::now();
    report.experts = static_cast<int64_t>(tasks.size());
    report.bytes = layer_mask ? static_cast<uint64_t>(tasks.size()) * blob_bytes : needed;
    report.seconds = std::chrono::duration<double>(t1 - t0).count();
    return true;
}

}  // namespace moengine::models::nemochonk::load
