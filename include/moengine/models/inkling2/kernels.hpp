// include/moengine/models/inkling2/kernels.hpp - Blackwell CUDA kernels for Inkling 2 Mini.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2 ops.
#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::models::inkling2::kernels {

inline constexpr int kMaxAttnResStack = 8;
inline constexpr int kConvWidth = 4;
inline constexpr int kConvRingCap = 32;  ///< per-slot conv ring capacity (>= max batch window + 4)
inline constexpr int kMaxSegs = 16;      ///< matches InklingSession::kMaxBatchRows

/// Per-segment cache & ring pointers for batched multi-slot execution (width-invariant across slots).
struct SegPointers {
    int n_segs = 1;
    int row0[kMaxSegs] = {};
    int row_end[kMaxSegs] = {};
    void* k_cache[kMaxSegs] = {};
    void* v_cache[kMaxSegs] = {};
    uint16_t* k_ring[kMaxSegs] = {};
    uint16_t* v_ring[kMaxSegs] = {};
    uint16_t* a_ring[kMaxSegs] = {};
    uint16_t* m_ring[kMaxSegs] = {};
};

/// Embed lookup from BF16 table (mapped pinned host RAM or device) + RMSNorm(eps) -> BF16 & FP32.
void embed_norm_bf16(const uint16_t* table, const int32_t* tokens, const float* norm_w,
                     int T, int D, int vocab_size, float eps,
                     uint16_t* out_bf16, float* out_f32, void* stream);

/// RMSNorm of BF16 rows -> BF16 (and optional FP32 matching BF16-rounded values).
void rms_norm_bf16(const uint16_t* x_bf16, const float* w_f32, int T, int D, float eps,
                   uint16_t* out_bf16, float* out_f32, void* stream);

/// Block attention residual mix (exact vLLM `ops/attn_res.py`):
///   sources = [stack[0..n_stack-1], last (+ addend)] (BF16 -> FP32)
///   inv_rms[s] = rsqrt(mean(x_s^2) + eps)
///   probs = softmax_s(dot(q_scaled, x_s) * inv_rms[s])
///   mix = sum_s (probs[s] * inv_rms[s]) * x_s   (normalize_values = true)
/// If `norm_w != nullptr`: apply RMSNorm(norm_w[q], norm_eps), write BF16 to `out_bf16` and BF16-rounded FP32 to `out_f32`.
/// If `norm_w == nullptr`: write raw FP32 mix to `out_f32` (`[n_q, T, D]`).
void attn_res_mix(const uint16_t* const* stack_ptrs, int n_stack,
                  const uint16_t* last_bf16, const uint16_t* addend_bf16,
                  const float* queries_scaled, int n_q,
                  const float* norm_w, int T, int D, float eps, float norm_eps,
                  uint16_t* out_bf16, float* out_f32, void* stream);

/// Loop controller pair norm (exact vLLM `ops/loop.py::pair_rms_norm`):
///   out[s, t, 0:D]   = bf16(dest * rsqrt(mean(dest^2) + 1e-6))
///   out[s, t, D:2D]  = bf16(msg  * rsqrt(mean(msg^2)  + 1e-6))
/// Writes BF16-rounded values to `out_f32` (`[S, T, 2D]`) and/or `out_bf16` (`[S, T, 2D]`).
void ctrl_pair_rms_norm(const float* dest, bool broadcast_dest, const float* msg,
                        int S, int T, int D, float eps,
                        uint16_t* out_bf16, float* out_f32, void* stream);

/// Loop controller blend + RMSNorm (exact vLLM `ops/loop.py::blend_rms_norm`):
///   blended = (1 - tanh(forget)) * dest + tanh(gain) * msg   (FP32, unfused)
///   out = bf16(rms_norm(blended, norm_w, norm_eps))
void ctrl_blend_rms_norm(const float* dest, bool broadcast_dest, const float* msg,
                         const float* gain_forget, const float* norm_w, bool broadcast_norm,
                         int S, int T, int D, float norm_eps,
                         uint16_t* out_bf16, float* out_f32, void* stream);

/// Post-sublayer static causal short conv (W=4, scale = 1/sqrt(5)) + optional residual add (exact vLLM `ops/sconv.py`):
///   y = bf16((sum_{k=0..3} w[c, k] * x[t - (3 - k)] + cur) * rsqrt(5))
/// If `addend_bf16 != nullptr`: out_bf16 = bf16((residual_bf16 ? residual : 0) + addend_bf16 + y).
/// Updates each segment's conv ring in a safe second pass (works for any chunk size T).
void post_sconv_residual(const float* x_f32, const float* w_f32, const int32_t* pos,
                         const SegPointers& segs, bool use_mlp_ring,
                         const uint16_t* addend_bf16, const uint16_t* residual_bf16,
                         int T, int D, uint16_t* out_bf16, void* stream);

/// MoE top-k weighted combine: out_f32[t, c] = sum_{k=0..K-1} weights[t, k] * expert_y[(t*K + k), c] (FP32).
void moe_combine_f32(const float* expert_y, const float* weights, int T, int K, int D,
                     float* out_f32, void* stream);

/// MoE top-k weighted combine from grouped sorted layout (`dst_ids[i] = t * K + k` -> `expert_y[i]`):
/// Scatters weighted outputs into `out_f32 [T, D]` using deterministic pair order.
void moe_scatter_combine_f32(const float* expert_y, const int32_t* dst_ids, const float* weights,
                             int T, int K, int D, float* out_f32, void* stream);

/// Final logit softcap: y = cap * tanh(x / cap) in FP32 (in-place).
void logit_softcap_f32(float* logits, int64_t count, float cap, void* stream);

/// Type conversions (round-to-nearest-even).
void f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream);
void bf16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream);
void round_bf16_inplace_f32(float* data, int64_t n, void* stream);

/// Width-invariant 128-bit vectorized BF16-weight x FP32-activation GEMV for decode / small batches (T = 1..16).
/// Every output y[t, o] is bit-identical across T = 1..16. Requires (n_in & 7) == 0 and 16-byte aligned x, w.
void bf16_f32_gemv_batch(const float* x, const uint16_t* w, float* y,
                         int n_in, int n_out, int T, void* stream);

/// Attention prologue (exact vLLM `ops/sconv.py::attention_prologue` + `ops/norm.py`):
/// 1. K/V causal short conv (static scale 1/sqrt(5) on local; dynamic scale 1/sqrt(9) on full), rounded to BF16.
/// 2. K per-head L2 clip (`qk_clip`, eps=1e-6) -> write KV cache (BF16 or unit-scale FP8 E4M3).
/// 3. V per-head unweighted RMSNorm (`rms_eps`) -> write KV cache (BF16 or unit-scale FP8 E4M3).
/// 4. Update K/V conv rings safely after all reads.
/// 5. Q = l2_clip(q_raw * q_scale, qk_clip) [* tau(pos) on full]; R = l2_clip(r_raw * r_scale, rel_clip) [* tau(pos) on full].
struct AttnPrepareArgs {
    const float* yq = nullptr;          ///< [T, ldq]: q[0..H*D), r[H*D..H*(D+D_rel)), gate[..], sink[..]
    int ldq = 0;
    const float* yk = nullptr;          ///< [T, ldk] (ldk == 0 -> H_kv * D)
    int ldk = 0;
    const float* yv = nullptr;          ///< [T, ldv] (ldv == 0 -> H_kv * D)
    int ldv = 0;
    const float* k_dyn = nullptr;       ///< full only: [T, H_kv * 4]
    const float* v_dyn = nullptr;       ///< full only: [T, H_kv * 4]
    const float* k_conv = nullptr;      ///< local: [kv_dim, 4] (oldest first); full: [4, kv_dim] (newest first)
    const float* v_conv = nullptr;
    const float* q_scale = nullptr;     ///< [H, D] FP32
    const float* r_scale = nullptr;     ///< [H, D_rel] FP32
    const int32_t* pos = nullptr;       ///< [T] absolute positions
    SegPointers segs;
    int64_t kv_cap = 0;                 ///< ring_size (local) or max_ctx (full)
    bool is_local = false;
    int kv_format = 0;                  ///< 0 BF16, 1 FP8 E4M3, 2 NVFP4 (E2M1+E4M3/16)
    int H = 24;
    int H_kv = 8;
    int D = 128;
    int D_rel = 16;
    float qk_clip = 22.627416997969522f;
    float rel_clip = 8.0f;
    float rms_eps = 1e-6f;
    int log_n_floor = 8192;
    float log_alpha = 0.1f;
    float* q_out = nullptr;             ///< [T, H, D] FP32 (BF16-rounded values)
    uint16_t* q_out_bf16 = nullptr;     ///< optional [T, H, D] BF16 (for Tensor Core prefill)
    float* r_out = nullptr;             ///< [T, H, D_rel] FP32
};

/// Copy `count` KV rows for logical positions `[j_start, j_start + count)` between two modulo-indexed SWA rings.
void copy_swa_ring(const void* src, int64_t src_cap, void* dst, int64_t dst_cap,
                   int64_t j_start, int count, int kv_dim, int kv_format, void* stream);

void attn_prepare(const AttnPrepareArgs& a, int T, void* stream);

/// Compute relative bias table `rel_bias [T, H, rel_extent]` FP32 from `r [T, H, D_rel]` and `rel_proj [D_rel, rel_extent]` FP32.
void compute_rel_bias(const float* r_f32, const float* rel_proj_t_f32, int T, int H, int D_rel, int rel_extent,
                      float* rel_bias_out, void* stream);

/// Scratch bytes needed by `attn_decode` for `max_T` rows, `H` heads, `D` head_dim, up to `max_splits` (64).
size_t attn_decode_scratch_bytes(int max_T, int H, int D);

struct AttnRunArgs {
    const float* q_f32 = nullptr;       ///< [T, H, D]
    const uint16_t* q_bf16 = nullptr;   ///< [T, H, D] (prefill TC)
    const float* rel_bias = nullptr;    ///< [T, H, rel_extent] FP32
    const float* yq = nullptr;          ///< [T, ldq] (gate at gate_off, sink at sink_off)
    int ldq = 0;
    int gate_off = 0;
    int sink_off = 0;
    const int32_t* pos = nullptr;       ///< [T]
    SegPointers segs;
    int64_t kv_cap = 0;                 ///< ring_size (local) or max_ctx (full)
    int window_size = 0;                ///< 1024 for local, 0 for full
    int rel_extent = 1024;
    int kv_format = 0;                  ///< 0 BF16, 1 FP8 E4M3, 2 NVFP4 (E2M1+E4M3/16)
    int H = 24;
    int H_kv = 8;
    int D = 128;
    int max_splits_launch = 0;          ///< 0 = auto (64 full / 8 local); 1 = single-launch fast decode; 2..64 = split grid
    float scale = 0.08838834764831845f; ///< 1 / sqrt(128)
    void* scratch = nullptr;            ///< device scratch (attn_decode_scratch_bytes)
    float* out_f32 = nullptr;           ///< [T, H * D] FP32 (BF16-rounded values, ready for wo_ud)
    uint16_t* out_bf16 = nullptr;       ///< optional [T, H * D] BF16
};

/// Width-invariant decode attention (warp-per-head, per-row split-K for full layers, fused gate + sink).
void attn_decode(const AttnRunArgs& a, int T, void* stream);

/// Blackwell `sm_120` BF16->FP32 Tensor Core FlashAttention prefill (causal, SWA ring, relative bias, fused gate + sink).
void attn_prefill_tc(const AttnRunArgs& a, int T, void* stream);

/// Scratch bytes required by `mxfp8_expert_grouped` for up to `max_T` tokens and `max_pairs` routed expert pairs.
size_t mxfp8_expert_grouped_scratch_bytes(int max_T, int max_pairs, int H, int F);

/// Native Blackwell MXFP8 x MXFP8 grouped MoE decode kernel for Inkling-2-Mini L20-23 (T <= 16).
/// Quantizes FP32 inputs `x_f32 [T, H]` and SiTU hidden activations to dynamic MXFP8 (E4M3 + UE8M0 per 32 elements,
/// matching Inkling-2-Mini hf_quant_config.json), applies softcapped SiTU
///   h = (gate_softcap * tanh(g / gate_softcap)) * sigmoid(g) * (up_softcap * tanh(u / up_softcap)),
/// and writes `y_out [ent_dst[e], H]` in a width-invariant order (bitwise identical across T = 1..16).
/// Skips null `grp_ptr[g]` entries (CPU-spilled experts).
void mxfp8_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                          const int32_t* ent_dst, const int32_t* ent_tok, int T, int cap_groups, int cap_entries,
                          int H, int F, float gate_softcap, float up_softcap, const float* x_f32, void* scratch,
                          float* y_out, void* stream);

/// ---- Graph-capturable CPU expert hand-off ----
struct alignas(64) CpuBell {
    alignas(64) uint32_t ring = 0;       ///< 1 | layer << 8 | rows << 16 (device release -> host acquire)
    uint32_t ticket = 0;                 ///< visit ticket the host matches in done
    uint32_t pad0[14] = {};
    alignas(64) uint32_t done = 0;       ///< host release -> device acquire
    uint32_t abort = 0;
    uint32_t pad1[14] = {};
};

/// Publish one visit's ids, input rows and miss mask to mapped host memory and ring the CPU coordinator.
void cpu_ring(const int32_t* ids, const float* x, int rows, int layer, int k, int H,
              const unsigned long long* blobs, float* x_m, int32_t* ids_m, uint8_t* miss_m,
              CpuBell* bell, uint32_t* seq, void* stream);
/// Wait for the CPU's completion ticket of the visit last published on this stream.
void cpu_wait(CpuBell* bell, void* stream);
/// Overwrite the missed pairs' rows of `out` with the CPU-computed mapped rows.
void cpu_merge(const uint8_t* miss_m, const float* cpu_dev, float* out, int pairs, int H, void* stream);

}  // namespace moengine::models::inkling2::kernels
