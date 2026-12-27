// src/models/hy4flash/kernels/hy4_kernels.hpp - Blackwell CUDA kernels for Hy4.1-flash (MLA, SWA, IndexPool, Engram, LatentMoE).
#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::models::hy4flash::kernels {

/// Reference HYV4FlashRMSNorm: normalize x in FP32, round to BF16, multiply BF16 weight -> FP32 output.
/// x: [T, dim] FP32, w: [dim] BF16, out: [T, dim] FP32.
void hy4_rms_norm_bf16w(const float* x, const uint16_t* w, float* out, int T, int dim, float eps, void* stream);

/// Same as above when weight is stored as FP32 (e.g. compressed_indexer.key_norm).
void hy4_rms_norm_f32w(const float* x, const float* w, float* out, int T, int dim, float eps, void* stream);

/// Replicate BF16 embeddings of `tokens[0..T)` (or pre-gathered BF16 rows) into [T, 4, dim] FP32 iHC streams.
/// `d_embed_table`: [vocab, dim] BF16 on device; `d_tokens`: [T] int32 on device.
void hy4_embed_replicate(const uint16_t* d_embed_table, const int32_t* d_tokens, float* d_streams,
                         int T, int dim, int vocab_size, void* stream);

/// Replicate pre-computed FP32 embedding rows [T, dim] (e.g. vision embeddings) into [T, 4, dim] FP32 iHC streams.
void hy4_embed_rows_replicate(const float* d_rows, float* d_streams, int T, int dim, void* stream);

/// Convert FP32 [n] -> BF16 [n] (round-to-nearest-even).
void hy4_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream);

/// Add bias [dim] BF16 to each row of x [T, dim] FP32 in-place.
void hy4_add_bias_bf16(float* x, const uint16_t* bias, int T, int dim, void* stream);

/// Layer 0 dense / shared expert SwiGLU (unclamped): out[t, i] = silu(gate[t, i]) * up[t, i].
void hy4_swiglu_unclamped(const float* gate, const float* up, float* out, int T, int ff, void* stream);

/// Elementwise residual sum: out[i] = a[i] + b[i].
void hy4_add_f32(const float* a, const float* b, float* out, int64_t n, void* stream);

/// Weighted sum over top-k routed expert outputs: out[t, d] = sum_k w[t, k] * experts_out[(t*K + k)*dim + d].
void hy4_moe_combine_f32(const float* experts_out, const float* weights, float* out, int T, int K, int dim, void* stream);

/// Scatter `n_rows` contiguous FP32 rows from `src_packed[n_rows, dim]` into `d_experts_out[dst_pair_idx[r], 0..dim)`.
void hy4_moe_scatter_rows_f32(const float* src_packed, const int32_t* dst_pair_idx, float* d_experts_out,
                              int n_rows, int dim, void* stream);

/// ---- Mapped pinned-memory doorbell for zero-sync CUDA Graph decode with overlapped CPU miss offload ----
static constexpr int kHy4DoorbellMaxLayers = 41;
static constexpr int kHy4DoorbellMaxT = 8;
static constexpr int kHy4DoorbellMaxPairs = 128;  // kHy4DoorbellMaxT * 16
static constexpr int kHy4DoorbellLatent = 1536;

struct alignas(64) Hy4DoorbellLayer {
    uint32_t seq;         // (win_id << 8) | (miss_ng & 0xff); system-scope release by GPU, acquire by host
    uint32_t pad0[15];
    uint32_t done;        // win_id; system-scope release by host, acquire by GPU
    uint32_t pad1[15];
    uint32_t hit_ng;
    uint32_t miss_mask[kHy4DoorbellMaxT];           // bit k set when pair (t, k) is computed on CPU
    int32_t hit_eids[kHy4DoorbellMaxPairs];         // unique VRAM-hit expert IDs
    int32_t hit_counts[kHy4DoorbellMaxPairs];       // number of routed pairs for each hit expert
    int32_t miss_eids[kHy4DoorbellMaxPairs];        // unique RAM-miss expert IDs (ascending ID order)
    int32_t miss_offsets[kHy4DoorbellMaxPairs + 1]; // prefix sums into miss_tokens / miss_slots / miss_weights
    int32_t miss_tokens[kHy4DoorbellMaxPairs];      // token index t for each miss pair
    int32_t miss_slots[kHy4DoorbellMaxPairs];       // flat pair index (t * K + k) for each miss pair
    float miss_weights[kHy4DoorbellMaxPairs];       // router weight for each miss pair
    alignas(16) float latent_in[kHy4DoorbellMaxT * kHy4DoorbellLatent];
    alignas(16) float latent_cpu[kHy4DoorbellMaxT * kHy4DoorbellLatent];  // CPU-summed miss contribution per token
};
static_assert(offsetof(Hy4DoorbellLayer, latent_in) % 16 == 0, "latent_in must be 16-byte aligned");
static_assert(offsetof(Hy4DoorbellLayer, latent_cpu) % 16 == 0, "latent_cpu must be 16-byte aligned");

struct alignas(64) Hy4Doorbell {
    Hy4DoorbellLayer layers[kHy4DoorbellMaxLayers];
    uint32_t abort_flag;
    uint32_t pad[15];
};

/// Device-side routing partition + doorbell ring (1 block, 256 threads, CUDA Graph capturable):
/// Partitions `T * topk` routed pairs using `d_expert_table[moe_idx * n_experts + eid]` into VRAM hits
/// (`hit_blobs`/`hit_bounds`/`hit_ids`/`hit_dst_ids`, padded with empty trailing segments up to `max_slots = T * topk`)
/// and RAM misses (`d_doorbell->layers[moe_idx]`). Copies `latent_in` into mapped host memory only when `miss_ng > 0`.
void hy4_doorbell_plan_and_ring(const int32_t* router_ids, const float* router_w, const float* latent_in,
                                const uint8_t* const* d_expert_table, int moe_idx, int n_experts, int T, int topk,
                                int latent_dim, const uint32_t* d_win_id, unsigned long long* hit_blobs,
                                int32_t* hit_bounds, int32_t* hit_ids, int32_t* hit_dst_ids,
                                Hy4Doorbell* d_doorbell, void* stream);

/// Weighted sum of VRAM-hit expert outputs into `out_latent` (skips CPU-miss pairs; overlaps with CPU execution!).
void hy4_doorbell_combine_hits_f32(const Hy4Doorbell* d_doorbell, int moe_idx, const float* gpu_experts_out,
                                   const float* weights, float* out_latent, int T, int K, int dim, void* stream);

/// Waits for host CPU pool completion on `d_doorbell->layers[moe_idx]` (when `miss_ng > 0`) and adds the pre-summed
/// CPU contribution `lay->latent_cpu[t, d]` into `out_latent[t, d]` via vectorized cache-bypassing float4 loads.
void hy4_doorbell_wait_add_f32(Hy4Doorbell* d_doorbell, int moe_idx, float* out_latent, int T, int dim,
                               const uint32_t* d_win_id, void* stream);

/// Non-blocking L2 cache read-ahead: touches up to `max_bytes` of `ptr` into L2 via cache-global loads while the GPU
/// awaits CPU experts (zero side effects; bit-exact).
void hy4_l2_readahead(const void* ptr, size_t bytes, void* stream);

/// ---- MLA + Interleaved MRoPE + KV Write ----
/// Extracts q_nope [T, H, 192] and applies interleaved MRoPE to q_rot [T, H, 64] from q_b_out [T, H, 256],
/// normalizes kv_a_out[:, 0..512) with kv_a_layernorm (BF16 weight), applies interleaved MRoPE to kv_a_out[:, 512..576),
/// and writes [latent(512), k_rot(64)] as 576 BF16 elements to `kv_cache`.
/// For Sparse layers (`ring_size == 0`), writes at row `pos0 + t`.
/// For SWA layers (`ring_size == 512`), writes at row `(pos0 + t) % ring_size`.
/// `d_mrope_pos`: optional [T, 3] int32 (t, h, w); if null, uses scalar text position `pos0 + t` on all 3 axes.
void hy4_mla_prep_and_kv_write(const float* q_b_out, const float* kv_a_out, const uint16_t* kv_norm_w,
                               float* q_nope_out, float* q_rot_out, uint16_t* kv_cache,
                               const int32_t* d_mrope_pos, int T, int pos0, int ring_size,
                               int n_heads, int kv_lora_rank, int nope_dim, int rope_dim,
                               float rms_eps, float rope_theta,
                               int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream,
                               int out_total_T = 0, int out_row_off = 0);

/// CUDA Graph-capturable variant reading KV position from `*d_pos` and scalar text RoPE position from `*d_rope_pos`.
void hy4_mla_prep_and_kv_write_dpos(const float* q_b_out, const float* kv_a_out, const uint16_t* kv_norm_w,
                                    float* q_nope_out, float* q_rot_out, uint16_t* kv_cache,
                                    int T, const int32_t* d_pos, const int32_t* d_rope_pos, int ring_size,
                                    int n_heads, int kv_lora_rank, int nope_dim, int rope_dim,
                                    float rms_eps, float rope_theta,
                                    int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream);

/// Assemble absorbed query: query[t, h, 0..512) = q_abs[h, t, 0..512), query[t, h, 512..576) = q_rot[t, h, 0..64).
void hy4_mla_pack_query(const float* q_abs_htc, const float* q_rot_thr, float* query_thk,
                        int T, int n_heads, int kv_lora_rank, int rope_dim, void* stream);

/// ---- Compressed Indexer (12 Sparse Layers) ----
/// 1. Normalizes raw token_key_proj [T, 128] with token_key_norm (BF16 weight) -> stores into `raw_k_buf` at
///    `(pos0 + t) % 4` (for small T) or contiguous `chunk_raw_k` + `tail_raw_k[4, 128]`.
/// 2. Whenever a 4-token group g finishes (i.e. all 4 tokens 4g..4g+3 exist), pools the 4 BF16 token keys using FP32
///    `w_val[128,128]`, `w_gate[128,128]`, `intra_group_ape[4,128]`, `key_norm[128]`, rotates tail 64 dims with
///    interleaved MRoPE at position `4g`, and writes pooled key [128] BF16 to `pooled_idx_k_cache[g]`.
void hy4_indexpool_update(const float* token_key_proj, const uint16_t* token_key_norm_w,
                          const float* w_key_val, const float* w_key_gate,
                          const float* intra_group_ape, const float* key_norm_w,
                          uint16_t* tail_raw_k, int32_t* tail_pos3,
                          uint16_t* pooled_idx_k_cache,
                          const int32_t* d_mrope_pos, int T, int pos0,
                          float rms_eps, float rope_theta,
                          int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream);

void hy4_indexpool_update_dpos(const float* token_key_proj, const uint16_t* token_key_norm_w,
                               const float* w_key_val, const float* w_key_gate,
                               const float* intra_group_ape, const float* key_norm_w,
                               uint16_t* tail_raw_k, int32_t* tail_pos3,
                               uint16_t* pooled_idx_k_cache,
                               int T, const int32_t* d_pos, const int32_t* d_rope_pos,
                               float rms_eps, float rope_theta,
                               int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream);

/// Rotate indexer queries `idx_q[T, 16, 128]` (tail 64 dims interleaved MRoPE) and scale `head_weights[T, 16]` by
/// `1 / sqrt(16 * 128)`.
void hy4_indexpool_prep_query(float* idx_q, float* head_weights, const int32_t* d_mrope_pos,
                              int T, int pos0, int n_idx_heads, int idx_dim, int rope_dim,
                              float rope_theta, int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream);

void hy4_indexpool_prep_query_dpos(float* idx_q, float* head_weights, int T, const int32_t* d_rope_pos,
                                   int n_idx_heads, int idx_dim, int rope_dim,
                                   float rope_theta, int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream);

/// Select up to `index_topk` (2048) token indices per query `t in [0, T)`:
/// - If `pos0 + t < index_topk`: dense causal `0..pos0+t`.
/// - Else: scores `ReLU(idx_q[t] @ pooled_idx_k[0..own_group-1]^T)` weighted by `head_weights[t]`, picks deterministic
///   top `group_topk - 1` (511) closed groups (lowest group index breaks ties), expands to `4` tokens/group + own group
///   tokens `own_group*4 .. pos0+t`.
/// `score_scratch`: `[T, max_groups]` FP32 workspace (only used when `pos0 + T > index_topk`).
void hy4_indexpool_select(const float* idx_q, const float* head_weights, const uint16_t* pooled_idx_k_cache,
                          float* score_scratch, int32_t* topk_indices, int32_t* topk_counts,
                          int T, int pos0, int max_groups, int n_idx_heads, int idx_dim,
                          int group_topk, int index_topk, void* stream);

/// CUDA Graph-capturable variant: when `dense_only` is true launches only dense causal; otherwise scores up to
/// `bucket_groups` pooled groups (capped by `max_groups`) reading `*d_pos` on device.
void hy4_indexpool_select_dpos(const float* idx_q, const float* head_weights, const uint16_t* pooled_idx_k_cache,
                               float* score_scratch, int32_t* topk_indices, int32_t* topk_counts,
                               int T, const int32_t* d_pos, int max_groups, int bucket_groups, bool dense_only,
                               int n_idx_heads, int idx_dim, int group_topk, int index_topk, void* stream);

/// ---- Absorbed MLA Attention with Learnable Sinks ----
/// Sparse MLA (when `topk_indices != nullptr`): attends over `topk_indices[t, 0..topk_counts[t])` in linear `kv_cache`.
/// SWA MLA (when `topk_indices == nullptr`): attends over causal window `max(0, pos0+t-(window-1)) .. pos0+t` in
/// `window`-slot ring buffer `kv_cache` (`slot = pos % window`).
/// Output: `out_latent_htc` laid out `[H, T, 512]` FP32 (ready for strided-batched GEMM with `W_v[H, 256, 512]`).
void hy4_mla_attend(const float* query_thk, const uint16_t* kv_cache, const float* sinks_f32,
                    const int32_t* topk_indices, const int32_t* topk_counts,
                    float* out_latent_htc, float* splitk_scratch,
                    int T, int pos0, int window_size, int ring_size, int n_heads, int kv_lora_rank, int rope_dim,
                    int topk_stride, float scale, void* stream,
                    int out_total_T = 0, int out_row_off = 0);

/// CUDA Graph-capturable decode attention (`use_splitk == false` for `pos + T <= 31`, `true` for `pos >= 31`).
void hy4_mla_attend_dpos(const float* query_thk, const uint16_t* kv_cache, const float* sinks_f32,
                         const int32_t* topk_indices, const int32_t* topk_counts,
                         float* out_latent_htc, float* splitk_scratch,
                         int T, const int32_t* d_pos, bool use_splitk, int window_size, int ring_size, int n_heads,
                         int kv_lora_rank, int rope_dim, int topk_stride, float scale, void* stream);

/// Elementwise MLA gate & layout transpose: `out_v[t, h, d] = v_htd[h, t, d] * sigmoid(gate[t, h, d])`.
void hy4_mla_gate_mul(const float* v_htd, const float* gate_thd, float* out_thd,
                      int T, int n_heads, int v_dim, void* stream);

/// ---- Engram Kernels ----
/// Normalize `[T, 16, 96]` BF16 raw Engram rows with per-head `lookup_norms[16, 96]` (BF16 weights, FP32 eps) and
/// flatten to `[T, 1536]` FP32; zeros rows where `engram_mask[t] == 0`.
void hy4_engram_lookup_norm(const uint16_t* raw_bf16, const uint16_t* lookup_norms_bf16,
                            const uint8_t* engram_mask, float* out_f32,
                            int T, int n_heads, int head_dim, void* stream);

/// Exact SGLang/NeMo Engram combine & add into 4-stream `streams[T, 4, hidden]`:
/// `kv_f32`: `[T, 5, hidden]` FP32 (channels 0..3 = key_projs[0..3] + bias, channel 4 = value_proj + bias).
void hy4_engram_combine_add(const float* kv_f32, float* streams,
                            const uint16_t* norm_key_bf16, const uint16_t* norm_query_bf16,
                            const uint16_t* unified_pre_gamma_bf16, const uint16_t* unified_per_hc_scales_bf16,
                            const uint8_t* engram_mask, int T, int hc_mult, int hidden, void* stream);

/// Gather BF16 embeddings of `d_tokens[0..T)` into FP32 rows [T, dim] (used by DFly2.1 block embed & logit_correction).
void hy4_embed_gather_f32(const uint16_t* d_embed_table, const int32_t* d_tokens, float* out_f32,
                          int T, int dim, int vocab_size, void* stream);

/// ---- DFly2.1 Speculative Drafting Kernels ----
/// Apply fuse012 MTP fusion in-place on `blocks[W, H]`:
///   blocks[0] += gate * fused; blocks[1] += gate1 * fused (if gate1 && W>1); blocks[2] += gate2 * fused (if gate2 && W>2).
void hy4_dfly_fuse012(float* blocks, const float* fused, const uint16_t* gate, const uint16_t* gate1,
                      const uint16_t* gate2, int W, int H, void* stream);

/// Build `[W, max_k]` int32 causal sparse indices for a DFly draft block at `pos..pos+W-1` reusing target anchor top-k.
/// For each row `s in [0, W)`: copies valid entries `< pos` from `anchor_topk[0..anchor_cnt)`, then appends `pos..pos+s`.
void hy4_dfly_build_sparse_indices(const int32_t* anchor_topk, const int32_t* anchor_cnt,
                                   int32_t* out_topk, int32_t* out_cnt,
                                   int W, int pos, int max_k, void* stream);

/// Scale `[dim]` FP32 vector in-place by scalar `d_scale[slot]`.
void hy4_dfly_scale_f32(float* vec, const float* d_scale, int slot, int dim, void* stream);

/// Compute DFly2.1 acceptance confidence `sigmoid(dot(h[H], w[0..H)) + dot(low[R], w[H..H+R)) + bias[0])` -> `out[slot]`.
void hy4_dfly_confidence(const float* h, const float* low, const float* w, const float* bias,
                         float* out_conf, int slot, int H, int R, void* stream);

/// Restore IndexPool incomplete-group tail `[4, 128]` and `tail_pos3[4, 3]` to exact state after partial acceptance `keep`
/// from saved `pre_tail[4, 128]`, `pre_pos3[4, 3]`, `win_norm_k[T, 128]` and `win_pos3[T, 3]` (recorded during
/// `decode_window`; `win_pos3` null falls back to text positions p,p,p).
void hy4_indexpool_restore_tail(const uint16_t* pre_tail, const int32_t* pre_pos3,
                                const uint16_t* win_norm_k, const int32_t* win_pos3,
                                uint16_t* tail_raw_k, int32_t* tail_pos3,
                                int pos0, int keep, void* stream);

/// Deterministic argmax (lowest index breaks ties) of `logits[V]` -> `out[0]`.
void hy4_dfly_argmax_f32(const float* logits, int V, int32_t* out, void* stream);

/// Pad [batch, n_tok, k_in] FP32 activations to [batch, npad, k_in] BF16 (zero padded rows) for fixed-width cuBLAS GEMM.
void hy4_pad_f32_to_bf16(const float* src, uint16_t* dst, int batch, int n_tok, int k_in, int npad, void* stream);
/// Copy the first n_tok columns of [batch, npad, m_out] FP32 GEMM output back to [batch, n_tok, m_out].
void hy4_unpad_gemm_rows(const float* src_pad, float* dst, int batch, int n_tok, int m_out, int npad, void* stream);

/// Helper: float workspace count needed by `hy4_mla_attend` split-K reduction.
size_t hy4_mla_splitk_workspace_floats(int max_T, int max_heads, int kv_lora_rank);

}  // namespace moengine::models::hy4flash::kernels
