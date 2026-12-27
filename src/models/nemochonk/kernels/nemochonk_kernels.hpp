#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::models::nemochonk::kernels {

/// Replicate BF16 embedding rows `[T, dim]` into FP32 wide residual streams `[T, n_streams, dim]`.
void wide_residual_init(const uint16_t* emb_bf16, float* streams, int T, int dim, int n_streams, void* stream);

/// Replicate FP32 embedding rows `[T, dim]` (a picture's encoder output) into FP32 wide residual streams.
void wide_residual_init_f32(const float* emb_f32, float* streams, int T, int dim, int n_streams, void* stream);

/// Gather BF16 embedding rows `tok_ids[0..T-1]` from `emb_bf16` (device-resident or pinned host-mapped) and
/// replicate them into FP32 wide residual streams `[T, n_streams, dim]`.
void wide_residual_init_gather(const uint16_t* emb_bf16, const int32_t* tok_ids, float* streams, int T, int dim,
                               int vocab_size, int n_streams, void* stream);

/// Gather one BF16 embedding row `emb_mapped[*d_tok]` (device pointer to mapped pinned host rows) into `out_bf16[dim]`.
void emb_gather_bf16(const uint16_t* emb_mapped, const int32_t* d_tok, uint16_t* out_bf16, int dim, void* stream);

/// Weighted sum across `n_streams` using `sigmoid(read_logit[s])` and BF16 rounding (or FP32 when `residual_in_fp32`).
void wide_residual_read(const float* streams, const float* read_logit, float* out, int T, int dim, int n_streams,
                        void* stream, bool residual_in_fp32 = false);

/// Weighted sum across `n_streams` using `sigmoid(read_logit[s])` followed by RMSNorm with `norm_w[dim]`.
/// Normalized output is rounded to BF16 to match upstream `wide_residual.py::_rms_norm_store`.
void wide_residual_read_rmsnorm(const float* streams, const float* read_logit, const float* norm_w, float* out,
                                int T, int dim, int n_streams, float eps, void* stream,
                                bool residual_in_fp32 = false);

/// Update `streams[t, s, c] = streams[t, s, c] * ret_s + (update + extra_update) * w_s` in place, where
/// `w_s = 2 * sigmoid(write_logit[s])` and `ret_s = 1 - max_forget * sigmoid(-retention_logit[s])`.
void wide_residual_write(float* streams, const float* update, const float* extra_update, const float* write_logit,
                         const float* retention_logit, float max_forget, int T, int dim, int n_streams, void* stream);

/// Register-fused latent combine + RMSNorm (#3066): out[r] = rms(base[r] + extra[r]) * norm over [rows, width].
void latent_combine_norm(const float* base, const float* extra, const float* norm, int rows, int width, float eps,
                         float* out, void* stream);

/// Deterministic fixed-order routed-expert combine + RMSNorm for the staged decode path:
/// experts holds [rows * k] rows of width floats ordered by (token, slot) (row r * k + slot, zero for an expert handled
/// off the card); weights [rows * k] are the router weights in the same order; slot j's value is summed in fixed order
/// j = 0..k-1, then optional extra [rows, width] is added and RMSNorm applies norm[width].
void latent_combine_slots_norm(const float* experts, const float* weights, const float* extra, const float* norm,
                               int rows, int width, int k, float eps, float* out, void* stream);

/// Per-slot runtime steering of one residual update `y` [T, dim] against `basis` [rank, dim]:
///   project-out: y' = y - alpha * sum_k (y . v_k) v_k
///   additive:    y' = y + alpha * sum_k v_k
/// `basis` is `rank` consecutive vectors of `dim` floats.  `rank` must be in [1, 16].
void steer_apply_rows(float* y, const float* basis, int T, int dim, int rank, float alpha, bool additive, void* stream);

/// In-place `relu(clamp_scale * tanh(x / clamp_scale))^2`.
void clamped_relu2_inplace(float* x, int64_t n, float clamp_scale, void* stream);

/// Fused clamped ReLU^2 + Q8_1 quantization of `x` `[n]` (n a multiple of 32) into `n / 32` 36-byte Q8_1 blocks,
/// bit-identical to `clamped_relu2_inplace(x, n, ...)` followed by `native_quantize_q8_1(x, q8_1_out, n, 1, ...)`:
/// the same `relu(clamp_scale * tanh(x / clamp_scale))^2` transform quantized with `native_quantize_q8_1`'s exact
/// fast-math instructions (`moengine/kernels/q8_1_fm.cuh`), so a dense MXFP8 w2 can be multiplied from it directly.
void clamped_relu2_to_q8_1(const float* x, void* q8_1_out, int64_t n, float clamp_scale, void* stream);

/// Sigmoid routing with load-balancing bias in score space (`keys = sigmoid(logits) + bias`), selecting `topk`
/// experts per token and renormalizing `sigmoid(logits[topk])` to sum to `routed_scale`.
void sigmoid_bias_topk_router(const float* logits, const float* bias, int32_t* topk_ids, float* topk_weights,
                              int T, int n_experts, int topk, float routed_scale, void* stream);

/// Quantize FP32 rows `[rows, cols]` (cols a multiple of 32) to `q8_1` blocks (36 bytes per 32 floats: half2 ds + int8 qs[32]).
void quantize_f32_to_q8_1(const float* x, void* q8_1_out, int rows, int cols, void* stream);

/// Grouped hardware-`dp4a` MXFP4 W1 + clamped ReLU^2 + fused Q8_1 quantization:
/// Each group `g in 0..n_groups-1` shares one unique expert blob `group_blobs[g]` across pairs
/// `p in [group_offsets[g], group_offsets[g+1])`, where token index is `group_tokens[p]`.
/// Writes `h_q8_1[p, n_ff / 32]` directly (eliminating the FP32 intermediate buffer and quantize launch).
/// When `d_n_groups` is non-null, `n_groups` is the static max grid bound and blocks with `g >= *d_n_groups` exit early.
void mxfp4_expert_w1_grouped_dp4a(const void* x_q8_1, const void* const* group_blobs, const int32_t* group_offsets,
                                  const int32_t* group_tokens, void* h_q8_1, int n_groups, int n_in, int n_ff,
                                  float clamp_scale, void* stream, const int32_t* d_n_groups = nullptr);

/// Grouped hardware-`dp4a` MXFP4 W2 + weighted atomic accumulation into `out_latent[T, n_in]` (caller zeroes `out_latent` first):
/// `h_q8_1` holds `n_pairs` quantized rows of length `n_ff`; each group `g` reads `w2` at `group_blobs[g] + w1_bytes` ONCE
/// across all pairs `p in [group_offsets[g], group_offsets[g+1])` and accumulates `group_weights[p] * dot` into
/// `out_latent[group_tokens[p], r]`.
/// When `d_n_groups` is non-null, `n_groups` is the static max grid bound and blocks with `g >= *d_n_groups` exit early.
void mxfp4_expert_w2_grouped_dp4a(const void* h_q8_1, const void* const* group_blobs, const int32_t* group_offsets,
                                  const int32_t* group_tokens, const float* group_weights, float* out_latent,
                                  int n_groups, int n_in, int n_ff, size_t w1_bytes, void* stream,
                                  const int32_t* d_n_groups = nullptr);

/// Grouped MXFP4 W1 x MXFP8 dynamic activations (`block_mxfp8`: 4 UE8M0 + 128 E4M3 per 128 elements) + IEEE
/// clamped ReLU^2 + fused `block_mxfp8` quantization of `h_mxfp8` (`[n_pairs, n_ff / 128]` superblocks).
void mxfp4_expert_w1_grouped_mxfp8(const void* x_mxfp8, const void* const* group_blobs, const int32_t* group_offsets,
                                   const int32_t* group_tokens, void* h_mxfp8, int n_groups, int n_in, int n_ff,
                                   float clamp_scale, void* stream, const int32_t* d_n_groups = nullptr);

/// Grouped MXFP4 W2 x MXFP8 dynamic activations (`block_mxfp8`).
/// Default: weighted atomic accumulation into `out_latent[T, n_in]` (caller zeroes `out_latent` first).
/// When `out_slots` is non-null, each pair's unweighted dot is stored once at `out_slots[group_slots[p], r]`
/// (pair index = token * topk + slot; caller zeroes `out_slots` and combines slots in fixed order afterwards).
void mxfp4_expert_w2_grouped_mxfp8(const void* h_mxfp8, const void* const* group_blobs, const int32_t* group_offsets,
                                   const int32_t* group_tokens, const float* group_weights, float* out_latent,
                                   int n_groups, int n_in, int n_ff, size_t w1_bytes, void* stream,
                                   const int32_t* d_n_groups = nullptr, const int32_t* group_slots = nullptr,
                                   float* out_slots = nullptr);

/// Deterministic scatter for MMQ prefill W2 outputs:
/// `out_slots[dst_slots[p], c] = src_rows[p, c]` for `p in [0, n_pairs)`; every routed (token, slot) pair has a
/// unique dst slot, so plain stores replace the order-dependent atomic accumulation.
void scatter_rows_to_slots(const float* src_rows, const int32_t* dst_slots, float* out_slots, int n_pairs,
                           int latent_dim, void* stream);

/// Mapped pinned-memory doorbell for zero-sync CUDA Graph decode with overlapped CPU miss offload.
static constexpr int kDoorbellMaxLayers = 32;
static constexpr int kDoorbellMaxPairs = 160;
static constexpr int kDoorbellMaxT = 16;
static constexpr int kDoorbellMaxLatentDim = 768;
static constexpr int kDoorbellMaxLatent = kDoorbellMaxT * kDoorbellMaxLatentDim;
static constexpr int kDoorbellMaxSlotLatent = kDoorbellMaxPairs * kDoorbellMaxLatentDim;

struct alignas(64) NemochonkDoorbellLayer {
    uint32_t seq;  // (win_id << 8) | miss_n_groups; system-scope atomic release/acquire with the host
    uint32_t pad0[15];
    uint32_t done;  // win_id written by host once latent_cpu_slots is ready; system-scope atomic release/acquire
    uint32_t pad1[15];
    uint32_t hit_ng;
    uint32_t miss_mask[kDoorbellMaxT];  // bit j set when slot j of token t is served on CPU
    int32_t hit_eids[kDoorbellMaxPairs];
    int32_t miss_eids[kDoorbellMaxPairs];
    int32_t miss_offsets[kDoorbellMaxPairs + 1];
    int32_t miss_tokens[kDoorbellMaxPairs];
    int32_t miss_slots[kDoorbellMaxPairs];
    float miss_weights[kDoorbellMaxPairs];
    alignas(16) float latent_in[kDoorbellMaxLatent];
    alignas(16) float latent_cpu[kDoorbellMaxLatent];
    alignas(16) float latent_cpu_slots[kDoorbellMaxSlotLatent];
};
static_assert(offsetof(NemochonkDoorbellLayer, latent_cpu) % 16 == 0,
              "latent_cpu must be 16-byte aligned for float4 loads");
static_assert(offsetof(NemochonkDoorbellLayer, latent_cpu_slots) % 16 == 0,
              "latent_cpu_slots must be 16-byte aligned for float4 loads in doorbell_wait_combine_slots_norm");

struct alignas(64) NemochonkDoorbell {
    NemochonkDoorbellLayer layers[kDoorbellMaxLayers];
    volatile uint32_t abort_flag;
    uint32_t pad[15];
};

/// Device-side routing partition + doorbell ring (1 block, 256 threads, CUDA Graph capturable):
/// Partitions `T * topk` routed pairs using `d_expert_table[moe_idx * n_experts + eid]` into VRAM hits
/// (`hit_blobs`/`hit_offsets`/`hit_tokens`/`hit_weights`/`d_hit_ng`) and RAM misses (`d_doorbell->layers[db_slot]`).
/// When `db_slot < 0`, `db_slot` defaults to `moe_idx`.
void doorbell_plan_and_ring(const int32_t* router_ids, const float* router_w, const float* latent_in,
                            const void* const* d_expert_table, int moe_idx, int n_experts, int T, int topk,
                            int latent_dim, const uint32_t* d_win_id, const void** hit_blobs, int32_t* hit_offsets,
                            int32_t* hit_tokens, int32_t* hit_slots, float* hit_weights, int32_t* d_hit_ng,
                            NemochonkDoorbell* d_doorbell, void* stream, int db_slot = -1);

/// Wait for host CPU pool completion on `d_doorbell->layers[db_slot]` (if any misses) and accumulate `latent_cpu` into `out_latent`.
void doorbell_wait_and_add(NemochonkDoorbell* d_doorbell, int db_slot, int T, int latent_dim, const uint32_t* d_win_id,
                           float* out_latent, void* stream);

/// As latent_combine_slots_norm, after waiting on the doorbell for `db_slot` and adding the mapped CPU misses'
/// `latent_cpu` partial for each row when the layer had any misses.
void doorbell_wait_combine_slots_norm(NemochonkDoorbell* d_doorbell, int db_slot, const float* experts,
                                      const float* weights, const float* norm, int rows, int width, int k,
                                      const uint32_t* d_win_id, float eps, float* out, void* stream);

}  // namespace moengine::models::nemochonk::kernels
