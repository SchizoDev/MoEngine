// src/program/serve/image_blocks.hpp - parse and validate embeddings records against prompt pad tokens (header-only, CPU).
#pragma once

#include "moengine/core/conversation_store.hpp"
#include "moengine/model/adapter.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace moengine::program::serve {

inline constexpr int32_t kEmbeddingsMagic = 0x31455653;

/// A picture's (or a video group's) embedding rows, placed at prompt position `at`, and its grid.
struct ImageBlock {
    int64_t at = 0;
    std::vector<float> rows;
    int n_rows = 0;
    moengine::model::ImageGrid grid;
};

/// Reads the embeddings records from `ef` matching every pad run in `ids[0..n)`. Wrapperless dialects emit
/// adjacent images back-to-back with no separator token, so each record consumes `hdr[1]` matching pad tokens and
/// the next iteration consumes the following record immediately at `i + run`. Both extra pad tokens
/// and unread trailing records fail with `"the prompt and its images do not match"`. Returns empty on success.
template <class HashFn>
inline std::string parse_image_blocks(const int64_t* ids, int64_t n, int64_t image_pad_id, int64_t video_pad_id,
                                      int64_t expected_embd, std::FILE* ef, std::vector<ImageBlock>& blocks,
                                      std::vector<moengine::core::ConversationImageKey>& req_imgs,
                                      HashFn&& hash_fn) {
    if (n <= 0) return "empty prompt";
    if (ef == nullptr) return "cannot open embeddings file";
    const auto is_pad = [&](int64_t id) { return id == image_pad_id || (video_pad_id >= 0 && id == video_pad_id); };
    for (int64_t i = 0; i < n;) {
        if (!is_pad(ids[(size_t) i])) {
            ++i;
            continue;
        }
        int32_t hdr[5];
        const size_t got_hdr = std::fread(hdr, sizeof(int32_t), 5, ef);
        if (got_hdr == 0 && std::feof(ef)) return "the prompt and its images do not match";
        if (got_hdr != 5 || hdr[0] != kEmbeddingsMagic || hdr[1] < 1 || hdr[4] < 1 ||
            (expected_embd > 0 && (int64_t) hdr[4] != expected_embd)) {
            return "bad embeddings file";
        }
        // a run is one record's rows: a picture, or one two-frame group of a video.
        int64_t run = 0;
        while (i + run < n && run < hdr[1] && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (hdr[1] != run) return "the prompt and its images do not match";
        if ((uint64_t) hdr[1] > (std::numeric_limits<size_t>::max)() / sizeof(float) / (uint64_t) hdr[4]) {
            return "bad embeddings file";
        }
        ImageBlock b;
        b.at = i;
        b.n_rows = hdr[1];
        if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
        b.rows.resize((size_t) hdr[1] * (size_t) hdr[4]);
        if (std::fread(b.rows.data(), sizeof(float), b.rows.size(), ef) != b.rows.size()) {
            return "short embeddings file";
        }
        const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
        uint64_t h = hash_fn(grid, sizeof grid, 1469598103934665603ull);
        h = hash_fn(b.rows.data(), b.rows.size() * sizeof(float), h);
        req_imgs.push_back({i, h});
        blocks.push_back(std::move(b));
        i += run;
    }
    if (std::fgetc(ef) != EOF) return "the prompt and its images do not match";
    if (is_pad(ids[(size_t) (n - 1)])) return "the prompt must end with text";
    return {};
}

}  // namespace moengine::program::serve
