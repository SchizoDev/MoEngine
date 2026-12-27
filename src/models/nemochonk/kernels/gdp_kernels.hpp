#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::models::nemochonk::kernels {

static constexpr int kGdpMaxSegs = 16;

/// Per-segment state descriptors for batched multi-conversation GDP launches.
/// Segment `s` covers rows `[row0[s], row0[s + 1])`.
struct GdpSegTable {
    int n = 0;
    int32_t row0[kGdpMaxSegs + 1] = {};
    float* conv_state[kGdpMaxSegs] = {};
    float* ssm_state[kGdpMaxSegs] = {};
    float* ssm_out[kGdpMaxSegs] = {};   // non-null -> write final SSM here (leave ssm_state unmodified)
    float* rec_in[kGdpMaxSegs] = {};    // non-null -> record raw conv inputs here (leave conv_state unmodified)
    uint8_t keep_ssm[kGdpMaxSegs] = {}; // 1 -> leave ssm_state untouched even when ssm_out is null (decode_kept replays)
};

/// Device-pointer-indirected per-segment descriptors for graph-captured batches. All fields are device pointers:
/// `row0`/`keep_ssm` point to the staged per-batch tables, and the pointer arrays reference this layer's slice of the
/// fixed device pointer tables (the contents are refreshed before every launch, so captured graphs bake no session
/// addresses). `ssm_out` is not used by the batch path.
struct GdpSegPtrTable {
    int n = 0;
    const int32_t* row0 = nullptr;
    const uint8_t* keep_ssm = nullptr;
    float** conv_state = nullptr;
    float** ssm_state = nullptr;
    float** rec_in = nullptr;
};

/// Decode-window conv1d: reads `conv_state` without mutating it, writes SiLU outputs to `qkv_out` and the raw
/// (pre-conv) inputs of every token to `in_copy` ([T, channels]) for kept-row replay/commit.
void gdp_conv1d_silu_record(const float* conv_state, const float* qkv_in, const float* conv_w, float* qkv_out,
                            float* in_copy, int T, int channels, int kernel_size, void* stream,
                            bool bf16_conv_state = false);

/// Replays the convolution over `rows` raw inputs in `in_copy` from `conv_state` (read/write), updating the state in
/// place; when `write_out` also writes the SiLU convolution outputs for those rows.
void gdp_conv1d_silu_replay(float* conv_state, const float* in_copy, const float* conv_w, float* qkv_out, int rows,
                            int channels, int kernel_size, bool write_out, void* stream,
                            bool bf16_conv_state = false);

/// Updates `conv_state` from the first `rows` raw inputs in `in_copy` (no convolution output).
void gdp_conv1d_state_from_inputs(float* conv_state, const float* in_copy, int rows, int channels, int kernel_size,
                                  void* stream, bool bf16_conv_state = false);

/// Depthwise causal conv1d + SiLU over `[T, channels]` with kernel width `kernel_size` (4).
/// `conv_state` is `[channels, kernel_size - 1]` (updated in place with the last `kernel_size - 1` raw inputs).
/// `conv_w` is `[channels, kernel_size]` (tap `kernel_size - 1` multiplies the current token).
/// If `conv_snap` is non-null, writes post-token state for each `t < T - 1` at `conv_snap + t * conv_snap_stride`.
void gdp_conv1d_silu(float* conv_state, const float* qkv_in, const float* conv_w, float* qkv_out, int T,
                     int channels, int kernel_size, void* stream, float* conv_snap = nullptr,
                     size_t conv_snap_stride = 0, bool bf16_conv_state = false);

/// Floats required by `gdp_prep` for `[T, n_heads]` with `qk_dim` and `num_householder`.
/// Per-(t, h) record layout: `{alpha, q_inv, beta[num_householder], q_raw[qk_dim],
/// k_norm[num_householder * qk_dim]}`.
size_t gdp_prep_scratch_floats(int T, int n_heads, int qk_dim, int num_householder);

/// Precompute the per-head/per-token work shared by every `vi` row for `qk_dim == 128`:
/// `alpha = exp(-exp(a_log[h]) * softplus(decay + dt_bias))`, `beta = sigmoid(beta_logits)`,
/// `q_inv = rsqrt(||q||^2 + 1e-6) * rsqrt(qk_dim)`, raw `q`, and L2-normalized `k` per householder.
/// Uses the same warp reduction order as the recurrence so precomputed values match the inline path.
void gdp_prep(const float* qkv, const float* decay_logits, const float* beta_logits, const float* a_log,
              const float* dt_bias, float* prep, int T, int n_heads, int qk_dim, int v_dim, int num_householder,
              void* stream);

/// Gated Delta Product recurrence with `num_householder` (=3) sequential delta-rule updates per token.
/// - `ssm_state`: FP32 `[n_heads, v_dim, qk_dim]` (updated in place)
/// - `qkv`: `[T, q_dim + k_dim + v_dim]` after conv1d+SiLU
/// - `decay_logits`: `[T, n_heads]`, `beta_logits`: `[T, n_heads * num_householder]`
/// - `a_log`, `dt_bias`: `[n_heads]`
/// - `out`: `[T, n_heads * v_dim]`
/// - `prep`: optional scratch from `gdp_prep` for `qk_dim == 128` (prefill); when null computes per warp inline.
/// If `ssm_snap` is non-null, writes post-token state for each `t < T - 1` at `ssm_snap + t * ssm_snap_stride`.
void gdp_recurrence(float* ssm_state, const float* qkv, const float* decay_logits, const float* beta_logits,
                    const float* a_log, const float* dt_bias, float* out, int T, int n_heads, int qk_dim, int v_dim,
                    int num_householder, void* stream, float* ssm_snap = nullptr, size_t ssm_snap_stride = 0,
                    const float* prep = nullptr, float* ssm_out = nullptr, bool keep_ssm = false);

/// Mamba2-style gated RMSNorm (`norm_before_gate = false`):
/// `out[t, h, i] = rms_norm_per_head(y[t, h, :] * silu(gate[t, h, :]), eps)[i] * weight[h * v_dim + i]`.
void gdp_gated_rmsnorm(const float* y, const float* gate, const float* weight, float* out, int T, int n_heads,
                       int v_dim, float eps, void* stream);

/// Fused gated RMSNorm (`v_dim == 64`) + Q8_1 quantization into `q8_1_out` (`[T][n_heads * 2]` 36-byte blocks),
/// bit-identical to `gdp_gated_rmsnorm(y, gate, weight, tmp, ...)` followed by
/// `native_quantize_q8_1(tmp, q8_1_out, n_heads * v_dim, T, ...)`: the same warp norm as `gdp_gated_rmsnorm`'s
/// 64-wide path, quantized with `native_quantize_q8_1`'s exact fast-math instructions (`q8_1_fm.cuh`).
void gdp_gated_rmsnorm_to_q8_1(const float* y, const float* gate, const float* weight, void* q8_1_out, int T,
                               int n_heads, int v_dim, float eps, void* stream);

/// Floats per row of `gdp_conv_prep`/`gdp_gram`/`gdp_scan_prompt` record scratch: the prepared decays and betas
/// (`n_heads * (1 + num_householder)`) plus one 16-float record per head for the prompt scan's inner products.
int gdp_prompt_ab_stride(int n_heads, int num_householder);

/// Total scratch floats required by `gdp_conv_prep`, `gdp_gram` and `gdp_scan_prompt` for `T` rows.
size_t gdp_prompt_ab_scratch_floats(int T, int n_heads, int num_householder);

/// Fused prompt-chunk prep for `qk_dim == 128`, `v_dim == 64`, `1 <= num_householder <= 4` and
/// `2 <= kernel_size <= 9`: computes the depthwise causal conv1d + SiLU of `proj` `[T, channels]`
/// (`q | k | v`), L2-normalizes each head's `q` vector and each Householder step's `k` vector, and writes the
/// per-row decay (`alpha`) and `beta` records into `ab` (`ab_stride >= n_heads * (1 + num_householder)`).
/// `conv_state` (`[channels, kernel_size - 1]`) is updated in place to the last raw inputs after the call.
void gdp_conv_prep(const float* proj, const float* conv_w, float* conv_state, const float* decay_logits,
                   const float* beta_logits, const float* a_log, const float* dt_bias, float* conv_out, float* ab,
                   int ab_stride, int T, int n_heads, int qk_dim, int v_dim, int num_householder, int kernel_size,
                   void* stream, bool bf16_conv_state = false);

/// Appends each row's `k_i . k_j` (i < j) and `k_j . q` inner products to the 16-float per-head records at
/// `ab[r * ab_stride + n_heads * (1 + num_householder) + h * 16]`.
void gdp_gram(const float* conv_out, float* ab, int ab_stride, int T, int n_heads, int v_dim, int num_householder,
              void* stream);

/// Pipelined prompt-chunk DeltaProduct scan over already prepared (normalized) `conv_out` and inner-product records
/// `ab`: updates `state` `[n_heads, v_dim, qk_dim]` in place and writes `out` `[T, n_heads * v_dim]`. Uses shared
/// memory tiled row staging and 8 lanes per state row (4 value rows per warp).
void gdp_scan_prompt(const float* conv_out, const float* ab, int ab_stride, float* state, float* out, int T,
                     int n_heads, int v_dim, int num_householder, void* stream);

/// Multi-segment causal conv1d + SiLU across `segs.n` conversations in one launch (bitwise identical to solo per segment).
/// When `segs.rec_in[s]` is non-null, records raw inputs into `segs.rec_in[s]` without mutating `segs.conv_state[s]`;
/// otherwise updates `segs.conv_state[s]` in place.
void gdp_conv1d_silu_segs(const GdpSegTable& segs, const float* qkv_in, const float* conv_w, float* qkv_out,
                          int channels, int kernel_size, void* stream, bool bf16_conv_state = false);

/// Device-pointer-indirected overload of `gdp_conv1d_silu_segs` for graph-captured batches.
void gdp_conv1d_silu_segs_ptrs(const GdpSegPtrTable& segs, const float* qkv_in, const float* conv_w, float* qkv_out,
                               int channels, int kernel_size, void* stream, bool bf16_conv_state = false);

/// Multi-segment GDP recurrence across `segs.n` conversations in one launch (bitwise identical to solo per segment).
/// For each segment `s`, writes final SSM state to `segs.ssm_out[s]` when non-null, leaves `segs.ssm_state[s]` untouched
/// when `segs.keep_ssm[s] != 0`, and otherwise updates `segs.ssm_state[s]` in place.
void gdp_recurrence_segs(const GdpSegTable& segs, const float* qkv, const float* decay_logits, const float* beta_logits,
                         const float* a_log, const float* dt_bias, float* out, int n_heads, int qk_dim, int v_dim,
                         int num_householder, void* stream, const float* prep = nullptr);

/// Device-pointer-indirected overload of `gdp_recurrence_segs` for graph-captured batches.
void gdp_recurrence_segs_ptrs(const GdpSegPtrTable& segs, const float* qkv, const float* decay_logits,
                              const float* beta_logits, const float* a_log, const float* dt_bias, float* out,
                              int n_heads, int qk_dim, int v_dim, int num_householder, void* stream,
                              const float* prep = nullptr);

/// Copies each segment's slice of `decay` / `beta` into that segment's staged `rec_decay` / `rec_beta` buffer when the
/// pointer table entry is non-null. Reads segment row bounds from device table `row0` (`[n + 1]`).
void gdp_record_decay_beta_segs(const float* decay, const float* beta, float** rec_decay_ptrs,
                                float** rec_beta_ptrs, const int32_t* row0, int n, int n_heads,
                                int num_householder, void* stream);

}  // namespace moengine::models::nemochonk::kernels
