#pragma once

#include "models/nemochonk/cache_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace moengine::models::nemochonk {

/// Outer session KV arrays grow in whole steps of this many tokens.
inline constexpr int64_t kElasticKvStepTokens = 4096;
/// Tail slots an ExpertVramCache keeps when it lends VRAM to an elastic KV grow.
inline constexpr int kExpertVramMinSlots = 128;

/// The token count an elastic KV backs for `need_tokens`, rounded up to a step and clamped to `max_ctx`.
inline int64_t elastic_kv_target_tokens(int64_t need_tokens, int64_t max_ctx) {
    if (need_tokens <= 0 || max_ctx <= 0) return 0;
    if (need_tokens >= max_ctx) return max_ctx;
    const int64_t step = kElasticKvStepTokens;
    const int64_t rounded = (need_tokens / step + (need_tokens % step != 0 ? 1 : 0)) * step;
    return std::min(rounded, max_ctx);
}

inline uint64_t elastic_kv_layer_bytes(int64_t tokens, int head_dim, bool bf16_kv) {
    if (tokens <= 0 || head_dim <= 0) return 0;
    return static_cast<uint64_t>(tokens) * static_cast<uint64_t>(dsa_kv_row_bytes(head_dim, bf16_kv));
}

inline uint64_t elastic_kv_idx_bytes(int64_t tokens, int idx_dim, bool bf16_idx = false) {
    if (tokens <= 0 || idx_dim <= 0) return 0;
    return static_cast<uint64_t>(tokens) * static_cast<uint64_t>(dsa_idx_row_bytes(idx_dim, bf16_idx));
}

/// Bytes one session's DSA caches plus its optional MTP caches hold at `tokens` positions.
inline uint64_t elastic_kv_total_bytes(int64_t tokens, int n_dsa, int head_dim, int dsa_head_dim, bool mtp,
                                       bool main_bf16_kv = false, bool mtp_bf16_kv = false,
                                       bool main_bf16_idx = false, bool mtp_bf16_idx = false) {
    const uint64_t main_cell = static_cast<uint64_t>(dsa_kv_row_bytes(head_dim, main_bf16_kv)) +
                               static_cast<uint64_t>(dsa_idx_row_bytes(dsa_head_dim, main_bf16_idx));
    const uint64_t mtp_cell = static_cast<uint64_t>(dsa_kv_row_bytes(head_dim, mtp_bf16_kv)) +
                              static_cast<uint64_t>(dsa_idx_row_bytes(dsa_head_dim, mtp_bf16_idx));
    uint64_t total = static_cast<uint64_t>(std::max(0, n_dsa)) * main_cell;
    if (mtp) total += mtp_cell;
    return static_cast<uint64_t>(std::max<int64_t>(0, tokens)) * total;
}

inline int expert_cache_min_slots(int max_slots) {
    return std::min(std::max(0, max_slots), kExpertVramMinSlots);
}

/// Tail slots [active - result, active) shed to free `need_bytes`, never passing `min(max_slots, 128)`.
inline int expert_cache_shrink_slots(uint64_t need_bytes, uint64_t blob_bytes, int active_slots, int max_slots) {
    if (active_slots <= 0 || blob_bytes == 0 || need_bytes == 0) return 0;
    const int min_slots = expert_cache_min_slots(max_slots);
    const int max_shed = std::max(0, active_slots - min_slots);
    if (max_shed == 0) return 0;
    const uint64_t want = need_bytes / blob_bytes + (need_bytes % blob_bytes != 0 ? 1 : 0);
    return static_cast<int>(std::min<uint64_t>(want, static_cast<uint64_t>(max_shed)));
}

/// Active slots after growing back into free memory above `keep_free`.
inline int expert_cache_regrow_slots(int active_slots, int max_slots, uint64_t free_bytes, uint64_t keep_free,
                                     uint64_t blob_bytes) {
    if (active_slots < 0) active_slots = 0;
    if (blob_bytes == 0 || active_slots >= max_slots) return active_slots;
    const uint64_t avail = free_bytes > keep_free ? free_bytes - keep_free : 0;
    const uint64_t can = avail / blob_bytes;
    const uint64_t room = static_cast<uint64_t>(max_slots - active_slots);
    return active_slots + static_cast<int>(std::min(can, room));
}

/// Bytes a KV grow still needs free above `keep_free`.
inline uint64_t expert_cache_vram_shortfall(uint64_t need_bytes, uint64_t free_bytes, uint64_t keep_free) {
    const uint64_t avail = free_bytes > keep_free ? free_bytes - keep_free : 0;
    return need_bytes > avail ? need_bytes - avail : 0;
}

/// Whole `extent_step`-aligned bytes the expert cache can physically release above its `min_slots` floor.
inline uint64_t expert_cache_releasable_bytes(uint64_t backed_bytes, int max_slots, uint64_t blob_bytes,
                                              uint64_t extent_step) {
    if (backed_bytes == 0 || max_slots <= 0 || blob_bytes == 0) return 0;
    const uint64_t min_bytes = static_cast<uint64_t>(expert_cache_min_slots(max_slots)) * blob_bytes;
    const uint64_t keep_aligned =
        extent_step > 0 ? ((min_bytes + extent_step - 1ull) / extent_step) * extent_step : min_bytes;
    if (backed_bytes <= keep_aligned) return 0;
    const uint64_t diff = backed_bytes - keep_aligned;
    return extent_step > 0 ? (diff / extent_step) * extent_step : diff;
}

/// Token ceiling one elastic-KV session can reach given its currently backed tokens and `spare_bytes` of
/// free + releasable VRAM, clamped to `[backed_tokens, max_ctx]`.
inline int64_t elastic_kv_ceiling_tokens(int64_t backed_tokens, int64_t max_ctx, uint64_t spare_bytes, int n_dsa,
                                         int head_dim, int dsa_head_dim, bool mtp,
                                         bool main_bf16_kv = false, bool mtp_bf16_kv = false,
                                         bool main_bf16_idx = false, bool mtp_bf16_idx = false) {
    if (max_ctx <= 0) return 0;
    const int64_t backed = std::clamp<int64_t>(backed_tokens, 0, max_ctx);
    const uint64_t per_tok = elastic_kv_total_bytes(1, n_dsa, head_dim, dsa_head_dim, mtp,
                                                    main_bf16_kv, mtp_bf16_kv, main_bf16_idx, mtp_bf16_idx);
    if (per_tok == 0) return max_ctx;
    const uint64_t add_tok = spare_bytes / per_tok;
    const uint64_t rem = static_cast<uint64_t>(max_ctx - backed);
    return backed + static_cast<int64_t>(std::min(add_tok, rem));
}

/// Power-of-two context buckets for graphed decode and MTP DSA indexer launches:
/// 0: <=2K (causal), 1..9: 4K..1M (and the top bucket always spans up to `max_ctx`).
inline constexpr int kDecodeCtxBuckets = 10;

/// Bucket index for a graphed decode or MTP step ending at `end_pos` (exclusive).
inline int decode_ctx_bucket(int64_t end_pos, int topk, int n_buckets = kDecodeCtxBuckets) {
    if (end_pos <= topk || n_buckets <= 1) return 0;
    int b = 1;
    int64_t cap = static_cast<int64_t>(topk) * 2;
    while (b < n_buckets - 1 && cap < end_pos) {
        cap <<= 1;
        ++b;
    }
    return b;
}

/// Upper bound on key count passed to `dsa_indexer_append_and_topk_dpos` for `bucket`.
/// The top bucket always covers `max_ctx` so positions up to `max_ctx` never truncate or overrun selector chunks.
inline int decode_ctx_bucket_max_keys(int bucket, int topk, int64_t max_ctx, int n_buckets = kDecodeCtxBuckets) {
    if (bucket <= 0) return topk;
    if (bucket >= n_buckets - 1) return static_cast<int>(max_ctx);
    return static_cast<int>(std::min<int64_t>(max_ctx, static_cast<int64_t>(topk) << bucket));
}

/// Half-open row range `[from, from + count)` guaranteed to lie within both `[0, max_ctx)` and an
/// `ElasticArray`'s currently backed VMM bytes.
struct RowRange {
    int64_t from = 0;
    int64_t count = 0;
};

/// Clamps `[from, to)` to `[0, min(max_ctx, backed_bytes / row_bytes))` so `cudaMemsetAsync` on an
/// `ElasticArray` never touches unmapped CUDA VMM extents past `backed_bytes`.
inline RowRange elastic_kv_backed_row_range(int64_t from, int64_t to, int64_t max_ctx, uint64_t backed_bytes,
                                            size_t row_bytes) {
    if (max_ctx <= 0 || row_bytes == 0 || backed_bytes == 0) return {};
    const int64_t backed_rows = static_cast<int64_t>(backed_bytes / static_cast<uint64_t>(row_bytes));
    const int64_t limit = std::min(max_ctx, backed_rows);
    const int64_t clamped_from = std::clamp<int64_t>(from, 0, limit);
    const int64_t clamped_to = std::clamp<int64_t>(to, 0, limit);
    if (clamped_to <= clamped_from) return {};
    return {clamped_from, clamped_to - clamped_from};
}

}  // namespace moengine::models::nemochonk
