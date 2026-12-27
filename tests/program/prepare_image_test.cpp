// tests/program/prepare_image_test.cpp - image-record parsing against adjacent and separated pad runs (CPU).
#include "program/serve/image_blocks.hpp"

#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

uint64_t test_fnv1a(const void* data, size_t n, uint64_t h) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::FILE* make_embeddings_file(const std::vector<int>& row_counts, int embd, bool truncate_last = false) {
    std::FILE* f = std::tmpfile();
    if (!f) return nullptr;
    for (size_t r = 0; r < row_counts.size(); ++r) {
        const int n_rows = row_counts[r];
        const int32_t hdr[5] = {moengine::program::serve::kEmbeddingsMagic, n_rows, n_rows, 1, embd};
        std::fwrite(hdr, sizeof(int32_t), 5, f);
        std::vector<float> data((size_t) n_rows * (size_t) embd, (float) (r + 1));
        const size_t write_n = (truncate_last && r + 1 == row_counts.size()) ? data.size() - 1 : data.size();
        std::fwrite(data.data(), sizeof(float), write_n, f);
    }
    std::rewind(f);
    return f;
}

std::string run_parse(const std::vector<int64_t>& ids, const std::vector<int>& counts,
                      std::vector<moengine::program::serve::ImageBlock>& blocks,
                      std::vector<moengine::core::ConversationImageKey>& keys, int embd = 4,
                      bool truncate_last = false) {
    blocks.clear();
    keys.clear();
    std::FILE* f = make_embeddings_file(counts, embd, truncate_last);
    if (!f) return "tmpfile failed";
    const std::string err = moengine::program::serve::parse_image_blocks(
        ids.data(), (int64_t) ids.size(), /*image_pad_id=*/10, /*video_pad_id=*/-1, embd, f, blocks, keys, test_fnv1a);
    std::fclose(f);
    return err;
}

}  // namespace

int run_prepare_image_test() {
    using moengine::core::ConversationImageKey;
    using moengine::program::serve::ImageBlock;
    std::vector<ImageBlock> blocks;
    std::vector<ConversationImageKey> keys;

    {   // Two adjacent images on wrapperless dialect (e.g. NemoChonk): [text, 4x pad, 6x pad, text]
        std::vector<int64_t> ids = {1, 2};
        ids.insert(ids.end(), 10, 10);
        ids.push_back(3);
        const std::string err = run_parse(ids, {4, 6}, blocks, keys);
        check(err.empty() && blocks.size() == 2 && keys.size() == 2 &&
                  blocks[0].at == 2 && blocks[0].n_rows == 4 && blocks[0].rows[0] == 1.0f &&
                  blocks[1].at == 6 && blocks[1].n_rows == 6 && blocks[1].rows[0] == 2.0f &&
                  keys[0].start == 2 && keys[1].start == 6 && keys[0].hash != keys[1].hash,
              "two adjacent images slice cleanly into two distinct ImageBlocks");

        // Verify read_to()-style stepping across contiguous blocks hits every block without off-by-one.
        size_t next_block = 0;
        int64_t at = 0;
        const int64_t to = (int64_t) ids.size() - 1;
        std::vector<int64_t> fed_imgs;
        while (at < to) {
            if (next_block < blocks.size() && blocks[next_block].at == at) {
                fed_imgs.push_back(at);
                at += blocks[next_block++].n_rows;
            } else {
                const int64_t text_end = next_block < blocks.size() ? std::min(to, blocks[next_block].at) : to;
                at = text_end;
            }
        }
        check(next_block == 2 && at == to && fed_imgs == std::vector<int64_t>({2, 6}),
              "read_to stepping feeds both contiguous image blocks in order");
    }

    {   // Three back-to-back images followed by text
        std::vector<int64_t> ids = {1};
        ids.insert(ids.end(), 2 + 3 + 5, 10);
        ids.push_back(99);
        const std::string err = run_parse(ids, {2, 3, 5}, blocks, keys);
        check(err.empty() && blocks.size() == 3 && blocks[0].at == 1 && blocks[1].at == 3 && blocks[2].at == 6,
              "three back-to-back images followed by text succeed");
    }

    {   // Wrapped / separated images still succeed
        std::vector<int64_t> ids = {1, 10, 10, 10, 10, 5, 6, 10, 10, 10, 7};
        const std::string err = run_parse(ids, {4, 3}, blocks, keys);
        check(err.empty() && blocks.size() == 2 && blocks[0].at == 1 && blocks[1].at == 7,
              "separated image pad runs still succeed");
    }

    {   // Mismatch: fewer pads than sum of hdr[1] (9 pads for [4, 6])
        std::vector<int64_t> ids = {1};
        ids.insert(ids.end(), 9, 10);
        ids.push_back(2);
        const std::string err = run_parse(ids, {4, 6}, blocks, keys);
        check(err == "the prompt and its images do not match", "fewer pads than sum of record rows rejected");
    }

    {   // Mismatch: extra trailing pads (11 pads for [4, 6])
        std::vector<int64_t> ids = {1};
        ids.insert(ids.end(), 11, 10);
        ids.push_back(2);
        const std::string err = run_parse(ids, {4, 6}, blocks, keys);
        check(err == "the prompt and its images do not match", "extra trailing pads past final record rejected");
    }

    {   // Mismatch: extra unread image record in embeddings file (4 pads for [4, 6])
        std::vector<int64_t> ids = {1};
        ids.insert(ids.end(), 4, 10);
        ids.push_back(2);
        const std::string err = run_parse(ids, {4, 6}, blocks, keys);
        check(err == "the prompt and its images do not match", "extra unread image record in embeddings file rejected");
    }

    {   // Prompt ending in pad token still rejected
        std::vector<int64_t> ids = {1};
        ids.insert(ids.end(), 4, 10);
        const std::string err = run_parse(ids, {4}, blocks, keys);
        check(err == "the prompt must end with text", "prompt ending in pad token still rejected");
    }

    {   // Truncated embeddings payload still rejected as short embeddings file
        std::vector<int64_t> ids = {1, 10, 10, 2};
        const std::string err = run_parse(ids, {2}, blocks, keys, 4, /*truncate_last=*/true);
        check(err == "short embeddings file", "truncated embeddings payload rejected as short embeddings file");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
