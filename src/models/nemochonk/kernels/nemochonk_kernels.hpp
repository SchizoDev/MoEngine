#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::core {
struct SlotModifier;
}

namespace moengine::models::nemochonk::kernels {

/// Device-side descriptor for one uploaded steering set (`[n_layers, rank, dim]` FP32 basis).
struct SteerBasisDev {
    const float* d_basis = nullptr;
    int32_t n_layers = 0;
    int32_t rank = 0;
    int32_t dim = 0;
    uint32_t default_mode = 0;
};

constexpr int kMaxSteerSets = 64;
constexpr int kMaxSteerSlots = 64;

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

/// Per-row runtime steering of one residual update `y` [T, dim] using fixed-address device tables
/// (`d_mods[max_slots]` and `d_bases[max_sets]`) for CUDA-graph-compatible batched and solo decode:
///   project-out: y' = y - alpha * sum_k (y . v_k) v_k
///   additive:    y' = y + alpha * sum_k v_k
/// When `slot_of_row != nullptr`, row `t` reads `slot_of_row[t]`; otherwise every row uses `uniform_slot`.
/// Inactive rows (`slot < 0`, `steer_id < 0`, `steer_alpha == 0`) exit immediately with PDL launch.
void steer_apply_rows(float* y, int T, int dim, int layer, const int32_t* slot_of_row, int32_t uniform_slot,
                      const moengine::core::SlotModifier* d_mods, int max_slots, const SteerBasisDev* d_bases,
                      int max_sets, void* stream);

/// In-place `relu(clamp_scale * tanh(x / clamp_scale))^2`.
void clamped_relu2_inplace(float* x, int64_t n, float clamp_scale, void* stream);

/// Sigmoid routing with load-balancing bias in score space (`keys = sigmoid(logits) + bias`), selecting `topk`
/// experts per token and renormalizing `sigmoid(logits[topk])` to sum to `routed_scale`.
void sigmoid_bias_topk_router(const float* logits, const float* bias, int32_t* topk_ids, float* topk_weights,
                              int T, int n_experts, int topk, float routed_scale, void* stream);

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
