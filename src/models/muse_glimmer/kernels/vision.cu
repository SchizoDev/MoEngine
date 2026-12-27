// src/models/muse_glimmer/kernels/vision.cu - device kernels for the Muse Glimmer vision tower.
#include "models/muse_glimmer/kernels/vision_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace moengine::models::muse_glimmer {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse vision ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint16_t to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float e4m3_dev(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0f;
    float v;
    if (e == 0) {
        v = (float) m * (1.0f / 512.0f);
    } else {
        const uint32_t bits = ((uint32_t) (e + 120) << 23) | ((uint32_t) m << 20);
        v = __uint_as_float(bits);
    }
    return (b & 0x80) ? -v : v;
}

__device__ __forceinline__ float ue8m0_dev(uint8_t x) {
    if (x == 255) return 0.0f;
    const uint32_t bits = x == 0 ? 0x00400000u : ((uint32_t) x << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__device__ __forceinline__ float block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t = fmaxf(t, red[i]);
    __syncthreads();
    return t;
}

__global__ void patch_pos_ln_kernel(const uint16_t* patch, const uint16_t* pos_table, const int* indices,
                                    const float* weights, const uint16_t* ln_w, const uint16_t* ln_b, int rows,
                                    int cols, float eps, uint16_t* out) {
    extern __shared__ float srow[];
    __shared__ float red[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int* ix = indices + (size_t) r * 4;
    const float* wt = weights + (size_t) r * 4;
    const uint16_t* pr = patch + (size_t) r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = from_bf16(pr[c]);
        for (int t = 0; t < 4; ++t) v += wt[t] * from_bf16(pos_table[(size_t) ix[t] * cols + c]);
        srow[c] = v;
    }
    __syncthreads();
    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += srow[c];
    const float mean = block_sum(s, red) / (float) cols;
    float var = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float d = srow[c] - mean;
        var += d * d;
    }
    const float inv = rsqrtf(block_sum(var, red) / (float) cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float y = (srow[c] - mean) * inv;
        if (ln_w) y *= from_bf16(ln_w[c]);
        if (ln_b) y += from_bf16(ln_b[c]);
        out[(size_t) r * cols + c] = to_bf16(y);
    }
}

__global__ void layernorm_bf16_kernel(const uint16_t* x, const uint16_t* w, const uint16_t* b, int rows, int cols,
                                      float eps, uint16_t* out) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t* xr = x + (size_t) r * cols;
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += from_bf16(xr[i]);
    const float mean = block_sum(s, red) / (float) cols;
    float v = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float d = from_bf16(xr[i]) - mean;
        v += d * d;
    }
    const float inv = rsqrtf(block_sum(v, red) / (float) cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float y = (from_bf16(xr[i]) - mean) * inv;
        if (w) y *= from_bf16(w[i]);
        if (b) y += from_bf16(b[i]);
        out[(size_t) r * cols + i] = to_bf16(y);
    }
}

__global__ void rmsnorm_noscale_kernel(const float* x, int rows, int cols, float eps, float* out) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t) r * cols;
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(s, red) / (float) cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[(size_t) r * cols + i] = xr[i] * inv;
}

// One block per token row: shared axial cos/sin table (half head_dim), then all heads q/k and v.
__global__ void qkv_bias_rope_kernel(const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
                                     const uint16_t* q_bias, const uint16_t* k_bias, const uint16_t* v_bias,
                                     const int* rope_pos, int rows, int heads, int head_dim, float theta,
                                     uint16_t* q_out, uint16_t* k_out, uint16_t* v_out) {
    __shared__ float sc[128], ss[128];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int W = heads * head_dim;
    const int half = head_dim / 2;
    const int spatial = head_dim / 2;
    const int pairs = spatial / 2;
    const float pw = (float) rope_pos[(size_t) r * 2];
    const float ph = (float) rope_pos[(size_t) r * 2 + 1];
    for (int d = threadIdx.x; d < pairs; d += blockDim.x) {
        const float inv = powf(theta, -2.0f * (float) d / (float) spatial);
        float sw, cw, sh, ch;
        sincosf(pw * inv, &sw, &cw);
        sincosf(ph * inv, &sh, &ch);
        sc[d] = cw;
        ss[d] = sw;
        sc[pairs + d] = ch;
        ss[pairs + d] = sh;
    }
    __syncthreads();
    const size_t rowbase = (size_t) r * W;
    for (int idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
        const int h = idx / half;
        const int d = idx - h * half;
        const float c = sc[d], sn = ss[d];
        const size_t base = rowbase + (size_t) h * head_dim;
        const size_t bbase = (size_t) h * head_dim;
        {
            const float a = from_bf16(q_in[base + d]) + from_bf16(q_bias[bbase + d]);
            const float b = from_bf16(q_in[base + d + half]) + from_bf16(q_bias[bbase + d + half]);
            q_out[base + d] = to_bf16(a * c - b * sn);
            q_out[base + d + half] = to_bf16(b * c + a * sn);
        }
        {
            const float a = from_bf16(k_in[base + d]) + from_bf16(k_bias[bbase + d]);
            const float b = from_bf16(k_in[base + d + half]) + from_bf16(k_bias[bbase + d + half]);
            k_out[base + d] = to_bf16(a * c - b * sn);
            k_out[base + d + half] = to_bf16(b * c + a * sn);
        }
    }
    for (int idx = threadIdx.x; idx < W; idx += blockDim.x) {
        const float v = from_bf16(v_in[rowbase + idx]) + from_bf16(v_bias[idx]);
        v_out[rowbase + idx] = to_bf16(v);
    }
}

__global__ void softmax_kernel(const float* s, int n, uint16_t* p) {
    __shared__ float red[32];
    const float* row = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    m = block_max(m, red);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += expf(row[i] - m);
    const float inv = 1.f / block_sum(sum, red);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        p[(size_t) blockIdx.x * n + i] = to_bf16(expf(row[i] - m) * inv);
}

__global__ void dequant_mxfp8_kernel(const uint8_t* codes, const uint8_t* scales, int rows, int cols,
                                     uint16_t* out) {
    const int64_t total = (int64_t) rows * cols;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / cols, c = i - r * cols;
        const float v = e4m3_dev(codes[i]) * ue8m0_dev(scales[r * (cols / 32) + c / 32]);
        out[i] = to_bf16(v);
    }
}

__global__ void dequant_nvfp4_kernel(const uint8_t* codes, const uint8_t* scales, float global_scale, int rows,
                                     int cols, uint16_t* out) {
    const int kValues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int64_t total = (int64_t) rows * cols;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / cols, c = i - r * cols;
        const uint8_t byte = codes[r * (cols / 2) + c / 2];
        const int nib = (c & 1) ? (byte >> 4) : (byte & 15);
        const float sc = e4m3_dev((uint8_t) (scales[r * (cols / 16) + c / 16] & 0x7Fu));
        const float v = (float) kValues[nib] * 0.5f * sc * global_scale;
        out[i] = to_bf16(v);
    }
}

__global__ void add_bias_residual_bf16_kernel(const uint16_t* y, const uint16_t* bias, uint16_t* res, int rows,
                                              int cols) {
    const int64_t total = (int64_t) rows * cols;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i % cols);
        float v = from_bf16(res[i]) + from_bf16(y[i]);
        if (bias) v += from_bf16(bias[c]);
        res[i] = to_bf16(v);
    }
}

__global__ void bias_gelu_kernel(const uint16_t* x, const uint16_t* bias, int rows, int cols, uint16_t* out) {
    const int64_t total = (int64_t) rows * cols;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i % cols);
        float v = from_bf16(x[i]);
        if (bias) v += from_bf16(bias[c]);
        out[i] = to_bf16(0.5f * v * (1.0f + erff(v * 0.70710678118654752440f)));
    }
}

__global__ void pixel_shuffle_kernel(const uint16_t* x, int grid_h, int grid_w, int dim, int merge,
                                     const int* reverse, uint16_t* out) {
    const int mh = grid_h / merge, mw = grid_w / merge;
    const int k = merge * merge;
    const int out_cols = dim * k;
    const int64_t total = (int64_t) mh * mw * out_cols;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int m = (int) (i / out_cols);
        const int col = (int) (i - (int64_t) m * out_cols);
        const int d = col / k, kk = col % k;
        const int by = m / mw, bx = m % mw;
        const int dy = kk / merge, dx = kk % merge;
        const int src_raster = (by * merge + dy) * grid_w + (bx * merge + dx);
        const int src_win = reverse ? reverse[src_raster] : src_raster;
        out[i] = x[(size_t) src_win * dim + d];
    }
}

}  // namespace

void v_patch_pos_ln_bf16(const uint16_t* patch, const uint16_t* pos_table, const int* indices, const float* weights,
                         const uint16_t* ln_w, const uint16_t* ln_b, int rows, int cols, float eps, uint16_t* out,
                         void* stream) {
    const size_t shmem = (size_t) cols * sizeof(float);
    patch_pos_ln_kernel<<<rows, kThreads, shmem, (cudaStream_t) stream>>>(patch, pos_table, indices, weights, ln_w,
                                                                          ln_b, rows, cols, eps, out);
    check("v_patch_pos_ln_bf16");
}

void v_layernorm_bf16(const uint16_t* x, const uint16_t* w, const uint16_t* b, int rows, int cols, float eps,
                      uint16_t* out, void* stream) {
    layernorm_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, b, rows, cols, eps, out);
    check("v_layernorm_bf16");
}

void v_rmsnorm_noscale(const float* x, int rows, int cols, float eps, float* out, void* stream) {
    rmsnorm_noscale_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, rows, cols, eps, out);
    check("v_rmsnorm_noscale");
}

void v_qkv_bias_rope(const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in, const uint16_t* q_bias,
                     const uint16_t* k_bias, const uint16_t* v_bias, const int* rope_pos, int rows, int heads,
                     int head_dim, float theta, uint16_t* q_out, uint16_t* k_out, uint16_t* v_out, void* stream) {
    qkv_bias_rope_kernel<<<rows, 128, 0, (cudaStream_t) stream>>>(
        q_in, k_in, v_in, q_bias, k_bias, v_bias, rope_pos, rows, heads, head_dim, theta, q_out, k_out, v_out);
    check("v_qkv_bias_rope");
}

void v_softmax_bf16(const float* scores, int64_t rows, int n, uint16_t* probs, void* stream) {
    softmax_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(scores, n, probs);
    check("v_softmax_bf16");
}

void v_dequant_mxfp8(const uint8_t* codes, const uint8_t* scales, int rows, int cols, uint16_t* out, void* stream) {
    const int64_t total = (int64_t) rows * cols;
    const int blocks = (int) std::min<int64_t>((total + kThreads - 1) / kThreads, 4096);
    dequant_mxfp8_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(codes, scales, rows, cols, out);
    check("v_dequant_mxfp8");
}

void v_dequant_nvfp4(const uint8_t* codes, const uint8_t* scales, float global_scale, int rows, int cols,
                     uint16_t* out, void* stream) {
    const int64_t total = (int64_t) rows * cols;
    const int blocks = (int) std::min<int64_t>((total + kThreads - 1) / kThreads, 4096);
    dequant_nvfp4_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(codes, scales, global_scale, rows, cols, out);
    check("v_dequant_nvfp4");
}

void v_add_bias_residual_bf16(const uint16_t* y, const uint16_t* bias, uint16_t* res, int rows, int cols,
                              void* stream) {
    const int64_t total = (int64_t) rows * cols;
    const int blocks = (int) std::min<int64_t>((total + kThreads - 1) / kThreads, 4096);
    add_bias_residual_bf16_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(y, bias, res, rows, cols);
    check("v_add_bias_residual_bf16");
}

void v_bias_gelu_bf16(const uint16_t* x, const uint16_t* bias, int rows, int cols, uint16_t* out, void* stream) {
    const int64_t total = (int64_t) rows * cols;
    const int blocks = (int) std::min<int64_t>((total + kThreads - 1) / kThreads, 4096);
    bias_gelu_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(x, bias, rows, cols, out);
    check("v_bias_gelu_bf16");
}

void v_pixel_shuffle_bf16(const uint16_t* x, int grid_h, int grid_w, int dim, int merge, const int* reverse,
                          uint16_t* out, void* stream) {
    const int64_t total = (int64_t) (grid_h / merge) * (grid_w / merge) * dim * merge * merge;
    const int blocks = (int) std::min<int64_t>((total + kThreads - 1) / kThreads, 4096);
    pixel_shuffle_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(x, grid_h, grid_w, dim, merge, reverse, out);
    check("v_pixel_shuffle_bf16");
}

}  // namespace moengine::models::muse_glimmer
