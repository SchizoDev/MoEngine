#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::models::nemochonk::kernels {

static constexpr int kDsaScoreBatch = 16;
static constexpr int kDsaSparseMqaSplitMaxT = 16;

/// Cache KV format: pow2-scaled E4M3 rows (528 B for head_dim 256) or BF16 rows (1024 B for head_dim 256).
enum class KvFmt : int { Fp8 = 0, Bf16 = 1 };

/// Indexer K/Q format: pow2-scaled E4M3 rows (132 B for idx_dim 128) or BF16 rows (256 B for idx_dim 128).
enum class IdxFmt : int { Fp8 = 0, Bf16 = 1 };

/// Append normed indexer keys (`[T, idx_dim]`, FP32 -> per-128 pow2-scaled E4M3 or BF16 rows per `idx_fmt`) to
/// `idx_k_cache` at `pos0..pos0+T-1`, score all causal positions `0..pos0+t` in the matching Q/K format, and
/// select up to `topk` (2048) indices per token deterministically (lowest position wins a tie).
/// `score_scratch` must hold at least `kDsaScoreBatch * max_ctx` floats when `pos0 + T > topk` (unused when `<= topk`).
/// `sel_scratch` must hold at least `dsa_select_scratch_words()` uint32 words for the long-context multi-block selector.
void dsa_indexer_append_and_topk(const float* idx_q, const float* idx_k_normed, const float* idx_w,
                                 uint8_t* idx_k_cache, float* score_scratch, uint32_t* sel_scratch,
                                 int32_t* topk_indices, int* topk_counts, int T, int pos0, int max_ctx,
                                 int n_idx_heads, int idx_dim, int topk, void* stream,
                                 IdxFmt idx_fmt = IdxFmt::Fp8, float q_amax_floor = 0.0f,
                                 float k_amax_floor = 0.0f);

/// Scratch words required by `dsa_indexer_append_and_topk` for multi-block top-k selection: conservative default
/// sizing for `kDsaScoreBatch` rows, top-k up to 2048 and contexts up to 1M keys.
size_t dsa_select_scratch_words();

/// Scratch words required for `max_rows` scored rows with `topk` and `max_keys` context keys.
size_t dsa_select_scratch_words(int max_rows, int topk, int64_t max_keys);

/// Optional VRAM staging scratch for host-spilled pinned-UVA DSA KV caches (`kv_on_host_ == true`).
/// Deduplicates `topk_indices` across a prefill subchunk or decode batch and coalesces unique KV rows into contiguous
/// GDDR7 VRAM via warp-wide `uint4` loads (`Bit-exact repack`, zero host sync, overflow-safe UVA fallback).
struct DsaHostKvStage {
    uint8_t* kv = nullptr;        ///< [cap * kv_row_bytes] contiguous VRAM staged rows
    uint32_t* stamp = nullptr;    ///< [max_ctx] generation stamp per KV position (zero-initialized once)
    int32_t* remap = nullptr;     ///< [max_ctx] key -> staged slot [0..cap-1] or -1 on overflow
    int32_t* keys = nullptr;      ///< [cap] unique host key positions to gather
    int32_t* key_seg = nullptr;   ///< [cap] segment index per staged key (used by multi-segment batched decode)
    uint32_t* meta = nullptr;     ///< [2]: meta[0] = monotonic generation counter, meta[1] = unique key count
    int32_t* topk_out = nullptr;  ///< [max_rows * topk] remapped indices (>=0 -> kv[idx], <0 -> uva[~idx])
    int cap = 0;                  ///< maximum staged KV rows (e.g. 16384)
    int max_ctx = 0;              ///< session max_ctx (length of stamp/remap)
    int max_rows = 0;             ///< maximum rows in topk_out (e.g. kSubChunk = 512)
};

/// Asynchronous GPU zero-fill usable on both device memory and pinned UVA host memory (avoids hot-path sync).
void dsa_zero_bytes(void* ptr, size_t bytes, void* stream);

/// Append K, V (`[T, head_dim]`, FP32 -> scaled FP8 or BF16 according to `kv_fmt`) to the unified `kv_cache` at
/// `pos0..pos0+T-1`, then run NoPE sparse MQA (`n_q_heads` Q heads, 1 KV head, `head_dim`, `scale = 1/sqrt(head_dim)`)
/// over `topk_indices`. `mqa_scratch` must hold `dsa_sparse_mqa_workspace_floats(T, n_q_heads, topk_stride, head_dim)`
/// floats for the split-K path (`head_dim == 256`, `T <= kDsaSparseMqaSplitMaxT`); unused otherwise.
void dsa_sparse_mqa(const float* q, const float* k, const float* v, uint8_t* kv_cache, KvFmt kv_fmt,
                    const int32_t* topk_indices, const int* topk_counts, float* out, float* mqa_scratch, int T,
                    int pos0, int max_ctx, int n_q_heads, int head_dim, int topk_stride, void* stream,
                    float kv_scale_floor = 0.0f, const DsaHostKvStage* host_stage = nullptr);

/// Float words required by the split-K sparse MQA workspace for `n_tokens` tokens.
size_t dsa_sparse_mqa_workspace_floats(int n_tokens, int n_q_heads, int max_n_sel, int head_dim);

/// Append normed indexer keys (`[T, idx_dim]`, FP32 -> scaled E4M3 or BF16 per `idx_fmt`) to `idx_k_cache` at
/// `pos0..pos0+T-1` without scoring or top-k selection.
void dsa_indexer_append_only(const float* idx_k_normed, uint8_t* idx_k_cache, int T, int pos0, int idx_dim,
                             void* stream, IdxFmt idx_fmt = IdxFmt::Fp8, float k_amax_floor = 0.0f);

/// Append K, V (`[T, head_dim]`, FP32 -> scaled FP8 or BF16 per `kv_fmt`) to the unified `kv_cache` at
/// `pos0..pos0+T-1` without attention.
void dsa_kv_append_only(const float* k, const float* v, uint8_t* kv_cache, KvFmt kv_fmt, int T, int pos0,
                        int head_dim, void* stream, float kv_scale_floor = 0.0f);

/// Graph-capturable variants reading `pos0` from device pointer `d_pos` (valid when `*d_pos + T <= max_keys`).
void dsa_indexer_append_causal_dpos(const float* idx_k_normed, uint8_t* idx_k_cache, int32_t* topk_indices,
                                    int* topk_counts, int T, const int32_t* d_pos, int idx_dim, int topk,
                                    void* stream, IdxFmt idx_fmt = IdxFmt::Fp8, float k_amax_floor = 0.0f);

void dsa_indexer_append_and_topk_dpos(const float* idx_q, const float* idx_k_normed, const float* idx_w,
                                      uint8_t* idx_k_cache, float* score_scratch, uint32_t* sel_scratch,
                                      int32_t* topk_indices, int* topk_counts, int T, const int32_t* d_pos,
                                      int max_keys, int max_ctx, int n_idx_heads, int idx_dim, int topk, void* stream,
                                      IdxFmt idx_fmt = IdxFmt::Fp8, float q_amax_floor = 0.0f,
                                      float k_amax_floor = 0.0f);

void dsa_sparse_mqa_dpos(const float* q, const float* k, const float* v, uint8_t* kv_cache, KvFmt kv_fmt,
                         const int32_t* topk_indices, const int* topk_counts, float* out, float* mqa_scratch, int T,
                         const int32_t* d_pos, int n_q_heads, int head_dim, int topk_stride, void* stream,
                         float kv_scale_floor = 0.0f, const DsaHostKvStage* host_stage = nullptr);

/// Device-pointer-indirected dpos variants for graph-captured batches: `idx_k_cache_slot` / `kv_cache_slot` are device
/// addresses of pointer-table entries holding the cache base pointer, refreshed before every launch.
void dsa_indexer_append_causal_dpos_ptrs(const float* idx_k_normed, uint8_t** idx_k_cache_slot,
                                         int32_t* topk_indices, int* topk_counts, int T, const int32_t* d_pos,
                                         int idx_dim, int topk, void* stream, IdxFmt idx_fmt = IdxFmt::Fp8,
                                         float k_amax_floor = 0.0f);

void dsa_indexer_append_and_topk_dpos_ptrs(const float* idx_q, const float* idx_k_normed, const float* idx_w,
                                           uint8_t** idx_k_cache_slot, float* score_scratch,
                                           uint32_t* sel_scratch, int32_t* topk_indices, int* topk_counts, int T,
                                           const int32_t* d_pos, int max_keys, int max_ctx, int n_idx_heads,
                                           int idx_dim, int topk, void* stream, IdxFmt idx_fmt = IdxFmt::Fp8,
                                           float q_amax_floor = 0.0f, float k_amax_floor = 0.0f);

void dsa_sparse_mqa_dpos_ptrs(const float* q, const float* k, const float* v, uint8_t** kv_cache_slot,
                              KvFmt kv_fmt, const int32_t* topk_indices, const int* topk_counts, float* out,
                              float* mqa_scratch, int T, const int32_t* d_pos, int n_q_heads, int head_dim,
                              int topk_stride, void* stream, float kv_scale_floor = 0.0f);

/// Multi-segment device pointer table for graph-captured batched DSA decode across `n` concurrent sessions.
/// `row0` holds `n + 1` cumulative row offsets (`row0[0] == 0`, `row0[n] == total_rows`), `pos` holds `n` device
/// base positions, and `caches` holds `n` per-segment cache base pointers (refreshed before graph replay).
struct DsaSegTable {
    int n = 0;
    const int32_t* row0 = nullptr;
    const int32_t* pos = nullptr;
    uint8_t* const* caches = nullptr;
};

/// Batched multi-segment indexer key append + causal index/count fill across all `total_rows` in 2 launches.
void dsa_indexer_append_causal_segs(const float* idx_k_normed, const DsaSegTable& segs, int total_rows,
                                    int32_t* topk_indices, int* topk_counts, int idx_dim, int topk, void* stream,
                                    IdxFmt idx_fmt = IdxFmt::Fp8, float k_amax_floor = 0.0f);

/// Score + top-k selection for one segment whose indexer keys and causal counts were already written by
/// `dsa_indexer_append_causal_segs` (called only when `max_keys > topk`).
void dsa_indexer_topk_only_dpos_ptrs(const float* idx_q, const float* idx_w, uint8_t** idx_k_cache_slot,
                                     float* score_scratch, uint32_t* sel_scratch, int32_t* topk_indices, int T,
                                     const int32_t* d_pos, int max_keys, int max_ctx, int n_idx_heads, int idx_dim,
                                     int topk, void* stream, IdxFmt idx_fmt = IdxFmt::Fp8, float q_amax_floor = 0.0f);

/// Batched multi-segment KV append + sparse MQA across all `total_rows` of `segs` (3 launches for head_dim == 256).
/// When `host_stage != nullptr` and `host_seg_mask != 0`, host-backed segments (bit `s` set) stage unique KV rows into
/// contiguous VRAM via coalesced `uint4` loads before attention.
void dsa_sparse_mqa_segs(const float* q, const float* k, const float* v, const DsaSegTable& segs, int total_rows,
                         KvFmt kv_fmt, const int32_t* topk_indices, const int* topk_counts, float* out,
                         float* mqa_scratch, int n_q_heads, int head_dim, int topk_stride, void* stream,
                         float kv_scale_floor = 0.0f, const DsaHostKvStage* host_stage = nullptr,
                         uint32_t host_seg_mask = 0);

}  // namespace moengine::models::nemochonk::kernels
