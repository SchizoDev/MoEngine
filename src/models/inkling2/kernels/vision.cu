// src/models/inkling2/kernels/vision.cu - Blackwell CUDA kernels for Inkling 2 vision tower (inkling2v).
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2VisionEncoder / ops/vision.py.
#include "moengine/models/inkling2/vision_kernels.hpp"
#include "moengine/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace moengine::models::inkling2::kernels {
namespace {

__device__ __forceinline__ float bf16_to_f32_d(uint16_t u) {
    return __bfloat162float(__ushort_as_bfloat16(u));
}

__device__ __forceinline__ uint16_t f32_to_bf16_d(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float round_bf16_f32_d(float x) {
    return bf16_to_f32_d(f32_to_bf16_d(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < (kThreads >> 5)) ? smem[lane] : 0.0f;
        out = warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float lerp_exact(float a, float b, float wa, float wb) {
    return (wa >= wb) ? fmaf(a, wa, b * wb) : fmaf(b, wb, a * wa);
}

__device__ __forceinline__ void source_coords(float index, float target, int source,
                                              int& s0, int& s1, float& w0, float& w1) {
    float coord = __fdiv_rn(static_cast<float>(source) * (index + 0.5f), target) - 0.5f;
    coord = fmaxf(0.0f, fminf(coord, static_cast<float>(source - 1)));
    const float fl = floorf(coord);
    s0 = static_cast<int>(fl);
    s1 = (s0 + 1 < source) ? (s0 + 1) : (source - 1);
    w1 = coord - fl;
    w0 = 1.0f - w1;
}

__global__ void vision_gather_patches_kernel(const uint16_t* __restrict__ pixels,
                                             int rows, int cols, int patch_size, int merge_size,
                                             float m0, float m1, float m2,
                                             float ps0, float ps1, float ps2,
                                             float cs0, float cs1, float cs2,
                                             uint16_t* __restrict__ out) {
    // 1 block per native patch (ny * nx where ny = rows*merge, nx = cols*merge).
    const int grid_w = cols * merge_size;
    const int grid_h = rows * merge_size;
    const int row_idx = blockIdx.x;
    if (row_idx >= grid_h * grid_w) return;

    const int y = row_idx / grid_w;
    const int x = row_idx % grid_w;
    const int cell_idx = (y / merge_size) * cols + (x / merge_size);
    const int side = patch_size * merge_size;
    const int64_t frame = static_cast<int64_t>(side) * side * 3;
    const int64_t base_off = static_cast<int64_t>(cell_idx) * frame +
                             static_cast<int64_t>((y % merge_size) * patch_size) * (side * 3) +
                             static_cast<int64_t>((x % merge_size) * patch_size) * 3;

    const int features = patch_size * patch_size * 3;
    uint16_t* dst = out + static_cast<int64_t>(row_idx) * features;
    for (int f = threadIdx.x; f < features; f += blockDim.x) {
        const int py = f / (patch_size * 3);
        const int rem = f % (patch_size * 3);
        const int ch = rem % 3;
        const int64_t src = base_off + static_cast<int64_t>(py) * (side * 3) + rem;
        const float mean = (ch == 0) ? m0 : ((ch == 1) ? m1 : m2);
        const float pstd = (ch == 0) ? ps0 : ((ch == 1) ? ps1 : ps2);
        const float cstd = (ch == 0) ? cs0 : ((ch == 1) ? cs1 : cs2);
        // Exact vLLM ops/vision.py::_gather_patches_kernel (IEEE divisions, no FMA).
        float v = bf16_to_f32_d(pixels[src]);
        v = round_bf16_f32_d(__fdiv_rn(__fdiv_rn(v, 255.0f) - mean, pstd));
        v = 2.0f * (__fmul_rn(v, cstd) + mean) - 1.0f;
        dst[f] = f32_to_bf16_d(v);
    }
}

__global__ void vision_embed_tokens_kernel(const uint16_t* __restrict__ patch_embeds,
                                           const uint16_t* __restrict__ pos_grid,
                                           const uint16_t* __restrict__ class_emb,
                                           const uint16_t* __restrict__ cls_pos,
                                           const uint16_t* __restrict__ ln_pre_w,
                                           const uint16_t* __restrict__ ln_pre_b,
                                           const uint16_t* __restrict__ ln0_w,
                                           const uint16_t* __restrict__ ln0_b,
                                           int grid_h, int grid_w, int src_grid, int dim, float eps,
                                           uint16_t* __restrict__ hidden_out,
                                           uint16_t* __restrict__ normed_out) {
    // 1 block of 256 threads per token row (row 0 = CLS, rows 1..grid_h*grid_w = patches).
    // dim = 1024 -> 4 floats per thread in registers.
    constexpr int kThreads = 256;
    constexpr int kMaxRegs = 8;
    __shared__ float smem[kThreads / 32];
    const int row = blockIdx.x;
    const int total = 1 + grid_h * grid_w;
    if (row >= total) return;

    float reg[kMaxRegs];
    float sum = 0.0f;
    if (row == 0) {
        int ri = 0;
        for (int d = threadIdx.x; d < dim && ri < kMaxRegs; d += kThreads, ++ri) {
            const float h = round_bf16_f32_d(bf16_to_f32_d(class_emb[d]) + bf16_to_f32_d(cls_pos[d]));
            reg[ri] = h;
            sum += h;
        }
    } else {
        const int p_idx = row - 1;
        const int y = p_idx / grid_w;
        const int x = p_idx % grid_w;
        int y0, y1, x0, x1;
        float wy0, wy1, wx0, wx1;
        source_coords(static_cast<float>(y), static_cast<float>(grid_h), src_grid, y0, y1, wy0, wy1);
        source_coords(static_cast<float>(x), static_cast<float>(grid_w), src_grid, x0, x1, wx0, wx1);

        const uint16_t* g00 = pos_grid + static_cast<int64_t>(y0 * src_grid + x0) * dim;
        const uint16_t* g01 = pos_grid + static_cast<int64_t>(y0 * src_grid + x1) * dim;
        const uint16_t* g10 = pos_grid + static_cast<int64_t>(y1 * src_grid + x0) * dim;
        const uint16_t* g11 = pos_grid + static_cast<int64_t>(y1 * src_grid + x1) * dim;
        const uint16_t* pe = patch_embeds + static_cast<int64_t>(p_idx) * dim;

        int ri = 0;
        for (int d = threadIdx.x; d < dim; d += kThreads, ++ri) {
            const float top = lerp_exact(bf16_to_f32_d(g00[d]), bf16_to_f32_d(g01[d]), wx0, wx1);
            const float bot = lerp_exact(bf16_to_f32_d(g10[d]), bf16_to_f32_d(g11[d]), wx0, wx1);
            const float pos_v = round_bf16_f32_d(lerp_exact(top, bot, wy0, wy1));
            const float h = round_bf16_f32_d(bf16_to_f32_d(pe[d]) + pos_v);
            reg[ri] = h;
            sum += h;
        }
    }

    // ln_pre
    const float mean0 = block_sum<kThreads>(sum, smem) / static_cast<float>(dim);
    float var0 = 0.0f;
    int ri = 0;
    for (int d = threadIdx.x; d < dim; d += kThreads, ++ri) {
        const float df = reg[ri] - mean0;
        var0 += df * df;
    }
    const float rstd0 = rsqrtf(block_sum<kThreads>(var0, smem) / static_cast<float>(dim) + eps);
    uint16_t* hdst = hidden_out + static_cast<int64_t>(row) * dim;
    float sum1 = 0.0f;
    ri = 0;
    for (int d = threadIdx.x; d < dim; d += kThreads, ++ri) {
        const float y = fmaf(bf16_to_f32_d(ln_pre_w[d]), (reg[ri] - mean0) * rstd0, bf16_to_f32_d(ln_pre_b[d]));
        const uint16_t yb = f32_to_bf16_d(y);
        hdst[d] = yb;
        const float yf = bf16_to_f32_d(yb);
        reg[ri] = yf;
        sum1 += yf;
    }

    // Layer 0 ln_1
    const float mean1 = block_sum<kThreads>(sum1, smem) / static_cast<float>(dim);
    float var1 = 0.0f;
    ri = 0;
    for (int d = threadIdx.x; d < dim; d += kThreads, ++ri) {
        const float df = reg[ri] - mean1;
        var1 += df * df;
    }
    const float rstd1 = rsqrtf(block_sum<kThreads>(var1, smem) / static_cast<float>(dim) + eps);
    uint16_t* ndst = normed_out + static_cast<int64_t>(row) * dim;
    ri = 0;
    for (int d = threadIdx.x; d < dim; d += kThreads, ++ri) {
        const float y = fmaf(bf16_to_f32_d(ln0_w[d]), (reg[ri] - mean1) * rstd1, bf16_to_f32_d(ln0_b[d]));
        ndst[d] = f32_to_bf16_d(y);
    }
}

__global__ void vision_add_bias_bf16_kernel(uint16_t* __restrict__ data, const uint16_t* __restrict__ bias,
                                            int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols || r >= rows) return;
    const int64_t idx = static_cast<int64_t>(r) * cols + c;
    data[idx] = f32_to_bf16_d(bf16_to_f32_d(data[idx]) + bf16_to_f32_d(bias[c]));
}

__global__ void vision_bias_gelu_erf_bf16_kernel(uint16_t* __restrict__ data, const uint16_t* __restrict__ bias,
                                                 int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols || r >= rows) return;
    const int64_t idx = static_cast<int64_t>(r) * cols + c;
    float x = bf16_to_f32_d(data[idx]);
    if (bias) x = round_bf16_f32_d(x + bf16_to_f32_d(bias[c]));
    // Exact PyTorch F.gelu(approximate="none"): 0.5 * x * (1 + erf(x / sqrt(2)))
    const float y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    data[idx] = f32_to_bf16_d(y);
}

__global__ void vision_rotary_qk_2d_kernel(uint16_t* __restrict__ qkv,
                                           int grid_h, int grid_w,
                                           int num_heads, int head_dim, float theta) {
    // 1 block per token; threads cover (head, pair) where pair in 0..head_dim/2 - 1.
    const int token = blockIdx.x;
    const int total = 1 + grid_h * grid_w;
    if (token >= total) return;

    const int pairs = head_dim >> 1;
    const int quarter = head_dim >> 2;
    const int stride = 3 * num_heads * head_dim;
    const int q_width = num_heads * head_dim;

    int y = -1, x = -1;
    if (token > 0) {
        const int p = token - 1;
        y = p / grid_w;
        x = p % grid_w;
    }

    const int total_hp = num_heads * pairs;
    for (int idx = threadIdx.x; idx < total_hp; idx += blockDim.x) {
        const int h = idx / pairs;
        const int pair = idx % pairs;
        const int freq_idx = pair % quarter;
        // Rounded from float64 to float32, matching ops/vision.py::_rope_inv_freq.
        const float inv_freq = static_cast<float>(pow(static_cast<double>(theta),
                                                      -static_cast<double>(4 * freq_idx) / static_cast<double>(head_dim)));
        // First half of pairs rotate by x + 1, second half by y + 1 (CLS: -1 + 1 = 0).
        const int pos = (pair < quarter) ? (x + 1) : (y + 1);
        const float angle = static_cast<float>(pos) * inv_freq;
        float s_v = 0.0f, c_v = 0.0f;
        sincosf(angle, &s_v, &c_v);

        uint16_t* qp = qkv + static_cast<int64_t>(token) * stride + h * head_dim + 2 * pair;
        uint16_t* kp = qp + q_width;

        const float qe = bf16_to_f32_d(qp[0]);
        const float qo = bf16_to_f32_d(qp[1]);
        qp[0] = f32_to_bf16_d(fmaf(qe, c_v, -qo * s_v));
        qp[1] = f32_to_bf16_d(fmaf(qo, c_v, qe * s_v));

        const float ke = bf16_to_f32_d(kp[0]);
        const float ko = bf16_to_f32_d(kp[1]);
        kp[0] = f32_to_bf16_d(fmaf(ke, c_v, -ko * s_v));
        kp[1] = f32_to_bf16_d(fmaf(ko, c_v, ke * s_v));
    }
}

__global__ void __launch_bounds__(128) vision_full_attn_hd64_kernel(
    const uint16_t* __restrict__ qkv, int T_vit, int num_heads, float scale,
    uint16_t* __restrict__ out) {
    // 4 warps = 4 query rows per CTA, 1 head per blockIdx.y; head_dim = 64 -> 2 dims per lane.
    constexpr int kWarps = 4;
    constexpr int kD = 64;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.y;
    const int t = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (h >= num_heads || t >= T_vit) return;

    const int dim = num_heads * kD;
    const int stride = 3 * dim;
    const uint16_t* qp = qkv + static_cast<int64_t>(t) * stride + h * kD + lane * 2;
    const uint32_t q_u32 = *reinterpret_cast<const uint32_t*>(qp);
    const float q0 = bf16_to_f32_d(static_cast<uint16_t>(q_u32));
    const float q1 = bf16_to_f32_d(static_cast<uint16_t>(q_u32 >> 16));

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    const uint16_t* k_base = qkv + dim + h * kD + lane * 2;
    const uint16_t* v_base = qkv + 2 * dim + h * kD + lane * 2;

    for (int k = 0; k < T_vit; ++k) {
        const int64_t off = static_cast<int64_t>(k) * stride;
        const uint32_t k_u32 = __ldg(reinterpret_cast<const uint32_t*>(k_base + off));
        const uint32_t v_u32 = __ldg(reinterpret_cast<const uint32_t*>(v_base + off));
        const float k0 = bf16_to_f32_d(static_cast<uint16_t>(k_u32));
        const float k1 = bf16_to_f32_d(static_cast<uint16_t>(k_u32 >> 16));
        const float dot = warp_sum(q0 * k0 + q1 * k1) * scale;

        const float m_new = fmaxf(m_val, dot);
        const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        const float p_w = expf(dot - m_new);
        const float v0 = bf16_to_f32_d(static_cast<uint16_t>(v_u32));
        const float v1 = bf16_to_f32_d(static_cast<uint16_t>(v_u32 >> 16));

        o0 = o0 * alpha + p_w * v0;
        o1 = o1 * alpha + p_w * v1;
        l_val = l_val * alpha + p_w;
        m_val = m_new;
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    uint16_t* dst = out + static_cast<int64_t>(t) * dim + h * kD + lane * 2;
    dst[0] = f32_to_bf16_d(o0 * inv_l);
    dst[1] = f32_to_bf16_d(o1 * inv_l);
}

__global__ void vision_scaled_res_norm_kernel(uint16_t* __restrict__ hidden,
                                              const uint16_t* __restrict__ update,
                                              const uint16_t* __restrict__ gamma,
                                              const uint16_t* __restrict__ ln_w,
                                              const uint16_t* __restrict__ ln_b,
                                              int T_vit, int dim, float eps,
                                              uint16_t* __restrict__ normed_out) {
    constexpr int kThreads = 256;
    constexpr int kMaxRegs = 8;
    __shared__ float smem[kThreads / 32];
    const int row = blockIdx.x;
    if (row >= T_vit) return;

    const int64_t off = static_cast<int64_t>(row) * dim;
    uint16_t* hp = hidden + off;
    const uint16_t* up = update + off;

    float reg[kMaxRegs];
    float sum = 0.0f;
    int ri = 0;
    for (int d = threadIdx.x; d < dim && ri < kMaxRegs; d += kThreads, ++ri) {
        const float ug = round_bf16_f32_d(bf16_to_f32_d(up[d]) * bf16_to_f32_d(gamma[d]));
        const uint16_t hb = f32_to_bf16_d(bf16_to_f32_d(hp[d]) + ug);
        hp[d] = hb;
        const float hf = bf16_to_f32_d(hb);
        reg[ri] = hf;
        sum += hf;
    }
    if (!ln_w || !normed_out) return;

    const float mean = block_sum<kThreads>(sum, smem) / static_cast<float>(dim);
    float var = 0.0f;
    ri = 0;
    for (int d = threadIdx.x; d < dim; d += kThreads, ++ri) {
        const float df = reg[ri] - mean;
        var += df * df;
    }
    const float rstd = rsqrtf(block_sum<kThreads>(var, smem) / static_cast<float>(dim) + eps);
    uint16_t* ndst = normed_out + off;
    ri = 0;
    for (int d = threadIdx.x; d < dim; d += kThreads, ++ri) {
        const float y = fmaf(bf16_to_f32_d(ln_w[d]), (reg[ri] - mean) * rstd, bf16_to_f32_d(ln_b[d]));
        ndst[d] = f32_to_bf16_d(y);
    }
}

__global__ void vision_merge_2x2_kernel(const uint16_t* __restrict__ hidden,
                                        int rows, int cols, int merge_size, int dim,
                                        uint16_t* __restrict__ out) {
    // 1 block per merged cell (0..rows*cols - 1).
    const int cell = blockIdx.x;
    if (cell >= rows * cols) return;
    const int cr = cell / cols;
    const int cc = cell % cols;
    const int grid_w = cols * merge_size;
    const int m2 = merge_size * merge_size;
    uint16_t* dst = out + static_cast<int64_t>(cell) * (m2 * dim);

    for (int mi = 0; mi < m2; ++mi) {
        const int dy = mi / merge_size;
        const int dx = mi % merge_size;
        const int ny = cr * merge_size + dy;
        const int nx = cc * merge_size + dx;
        // Row 0 in hidden is CLS, so native patch (ny, nx) is at row 1 + ny * grid_w + nx.
        const uint16_t* src = hidden + static_cast<int64_t>(1 + ny * grid_w + nx) * dim;
        uint16_t* dp = dst + static_cast<int64_t>(mi) * dim;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            dp[d] = src[d];
        }
    }
}

__global__ void vision_bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32_d(src[i]);
}

}  // namespace

void vision_gather_patches(const uint16_t* pixels_bf16, int rows, int cols,
                           int patch_size, int merge_size,
                           const float mean[3], const float proc_clip_std[3], const float clip_std[3],
                           uint16_t* out_bf16, void* stream) {
    const int n_native = rows * cols * merge_size * merge_size;
    if (n_native <= 0) return;
    vision_gather_patches_kernel<<<n_native, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        pixels_bf16, rows, cols, patch_size, merge_size,
        mean[0], mean[1], mean[2],
        proc_clip_std[0], proc_clip_std[1], proc_clip_std[2],
        clip_std[0], clip_std[1], clip_std[2],
        out_bf16);
}

void vision_embed_tokens(const uint16_t* patch_embeds_bf16, const uint16_t* pos_grid_bf16,
                         const uint16_t* class_emb_bf16, const uint16_t* cls_pos_bf16,
                         const uint16_t* ln_pre_w, const uint16_t* ln_pre_b,
                         const uint16_t* ln0_w, const uint16_t* ln0_b,
                         int grid_h, int grid_w, int src_grid, int dim, float eps,
                         uint16_t* hidden_bf16, uint16_t* normed_bf16, void* stream) {
    const int total = 1 + grid_h * grid_w;
    if (total <= 1) return;
    vision_embed_tokens_kernel<<<total, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        patch_embeds_bf16, pos_grid_bf16, class_emb_bf16, cls_pos_bf16,
        ln_pre_w, ln_pre_b, ln0_w, ln0_b,
        grid_h, grid_w, src_grid, dim, eps, hidden_bf16, normed_bf16);
}

void vision_add_bias_bf16(uint16_t* data_bf16, const uint16_t* bias_bf16,
                          int rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0 || !bias_bf16) return;
    const int bx = (cols + 255) / 256;
    vision_add_bias_bf16_kernel<<<dim3(bx, rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        data_bf16, bias_bf16, rows, cols);
}

void vision_bias_gelu_erf_bf16(uint16_t* data_bf16, const uint16_t* bias_bf16,
                               int rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int bx = (cols + 255) / 256;
    vision_bias_gelu_erf_bf16_kernel<<<dim3(bx, rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        data_bf16, bias_bf16, rows, cols);
}

void vision_rotary_qk_2d(uint16_t* qkv_bf16, int grid_h, int grid_w,
                         int num_heads, int head_dim, float theta, void* stream) {
    const int total = 1 + grid_h * grid_w;
    if (total <= 1) return;
    const int threads = std::min(512, num_heads * (head_dim / 2));
    vision_rotary_qk_2d_kernel<<<total, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_bf16, grid_h, grid_w, num_heads, head_dim, theta);
}

void vision_full_attn(const uint16_t* qkv_bf16, int T_vit, int num_heads, int head_dim,
                      float scale, uint16_t* out_bf16, void* stream) {
    if (T_vit <= 0) return;
    if (head_dim != 64) {
        moengine::log::warn("inkling2 vision", "unsupported head_dim=%d (only 64 supported)", head_dim);
        return;
    }
    const int bx = (T_vit + 3) / 4;
    vision_full_attn_hd64_kernel<<<dim3(bx, num_heads), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_bf16, T_vit, num_heads, scale, out_bf16);
}

void vision_scaled_res_norm(uint16_t* hidden_bf16, const uint16_t* update_bf16,
                            const uint16_t* gamma_bf16,
                            const uint16_t* ln_w, const uint16_t* ln_b,
                            int T_vit, int dim, float eps,
                            uint16_t* normed_bf16, void* stream) {
    if (T_vit <= 0) return;
    vision_scaled_res_norm_kernel<<<T_vit, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        hidden_bf16, update_bf16, gamma_bf16, ln_w, ln_b, T_vit, dim, eps, normed_bf16);
}

void vision_merge_2x2(const uint16_t* hidden_bf16, int rows, int cols,
                      int merge_size, int dim, uint16_t* out_bf16, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    vision_merge_2x2_kernel<<<rows * cols, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        hidden_bf16, rows, cols, merge_size, dim, out_bf16);
}

void vision_bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = static_cast<int>((n + 255) / 256);
    vision_bf16_to_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src_bf16, dst_f32, n);
}

}  // namespace moengine::models::inkling2::kernels
